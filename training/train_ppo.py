#!/usr/bin/env python3
"""
Hog Clanker / Wolfe_Alt6767 / Tactigon PPO Self-Play Trainer for Gen 3-8 LC.

Max-speed L4/T4/A100 GPU architecture:
  * Zero-allocation Rust keys + fused `step_and_observe_both_bytes` (single Rayon pass)
  * Preallocated contiguous BF16/int32 GPU rollout buffers + pinned host staging
  * Batched dual-side GPU forward pass + 2x training samples/game during self-play
  * Fast log_softmax + torch.multinomial + gather (no Categorical validate_args syncs)
  * Precomputed KL `anchor_probs` once per update (zero redundant anchor passes)
  * dropout=0 during PPO (exact ratio + fastest Flash/CuDNN SDPA) + fused AdamW
  * Optional `torch.compile` (`--compile`), saving clean `raw_model` state dicts
  * Atomic periodic auto-save + full `.train_state.pt` resume (disconnect-safe on Drive!)
  * Luck-adjusted GAE variance reduction + automatic plateau LR halving
"""

from __future__ import annotations

import argparse
import copy
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import lc_sim
from training.model import LCTransformerNet, atomic_torch_save, hl_gauss_targets, load_checkpoint, save_checkpoint
from training.teams import load_team_pool, mutate_team
from training.train_imitation import build_model


def _disable_dropout(model: nn.Module) -> None:
    """Disable dropout during PPO for exact rollout/update policy ratios and fastest SDPA kernels."""
    for m in model.modules():
        if isinstance(m, nn.Dropout):
            m.p = 0.0


def bytes_to_tensors(
    raw: tuple[bytes, bytes, bytes, bytes],
    n_envs: int,
    device: torch.device,
    tok_dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Convert contiguous Rust PyBytes buffers to GPU tensors with zero Python loops."""
    b_tok, b_id, b_gf, b_mask = raw
    t_tok = torch.from_numpy(
        np.frombuffer(b_tok, dtype=np.float32).reshape(n_envs, lc_sim.N_TOKENS, lc_sim.TOKEN_DIM).copy()
    )
    t_id = torch.from_numpy(
        np.frombuffer(b_id, dtype=np.int32).reshape(n_envs, lc_sim.N_TOKENS, lc_sim.N_IDS_PER_TOKEN).copy()
    )
    t_gf = torch.from_numpy(
        np.frombuffer(b_gf, dtype=np.float32).reshape(n_envs, lc_sim.GLOBAL_DIM).copy()
    )
    t_mask = torch.from_numpy(
        np.frombuffer(b_mask, dtype=np.bool_).reshape(n_envs, lc_sim.N_ACTIONS).copy()
    )
    if device.type == "cuda":
        t_tok = t_tok.pin_memory().to(device, dtype=tok_dtype, non_blocking=True)
        t_id = t_id.pin_memory().to(device, non_blocking=True)
        t_gf = t_gf.pin_memory().to(device, non_blocking=True)
        t_mask = t_mask.pin_memory().to(device, non_blocking=True)
    else:
        t_tok = t_tok.to(device, dtype=tok_dtype)
    return t_tok, t_id, t_gf, t_mask


def _sample_actions(logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Fast Categorical sampling without validate_args host/device syncs."""
    logp_all = F.log_softmax(logits.float(), dim=-1)
    probs = logp_all.exp()
    acts = torch.multinomial(probs, 1).squeeze(-1)
    chosen_logp = logp_all.gather(-1, acts.unsqueeze(-1)).squeeze(-1)
    return acts, chosen_logp


def evaluate_vs_heuristic(
    model: nn.Module,
    dex: lc_sim.Dex,
    val_teams: list[list[dict[str, Any]]],
    device: torch.device,
    n_games: int = 64,
    seed: int = 999,
    amp_enabled: bool = False,
    amp_dtype: torch.dtype = torch.float32,
) -> float:
    """Measure win rate of `model` (side 0) against Rust heuristic_actions (side 1) on held-out val teams."""
    n_envs = max(2, n_games)
    env = lc_sim.VecSelfPlayEnv(dex, val_teams, n_envs=n_envs, seed=seed)
    model.eval()
    wins = 0
    finished = 0
    with torch.inference_mode():
        for _ in range(90):
            t_tok, t_id, t_gf, t_mask = bytes_to_tensors(env.observe_bytes(side=0, hidden=True), n_envs, device)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                logits = model(t_tok, t_id, t_gf, t_mask)["policy_logits"]
            a0 = logits.argmax(dim=-1).cpu().tolist()
            a1 = env.heuristic_actions(1)
            _, _, dones, w = env.step_all(a0, a1, auto_reset=True)
            for di, wi in zip(dones, w):
                if di:
                    finished += 1
                    if wi == 0:
                        wins += 1
            if finished >= n_games:
                break
    return wins / max(finished, 1)


def _compute_gae(
    vals: torch.Tensor,
    rews: torch.Tensor,
    lucks: torch.Tensor,
    dones_t: torch.Tensor,
    last_v: torch.Tensor,
    gamma: float,
    gae_lambda: float,
    luck_coef: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute luck-adjusted GAE advantages and [0, 1] value targets for a single side [T, N]."""
    T, N = vals.shape
    adv = torch.zeros((T, N), dtype=torch.float32, device=vals.device)
    gae = torch.zeros(N, dtype=torch.float32, device=vals.device)
    for t in reversed(range(T)):
        next_v = last_v if t == T - 1 else vals[t + 1]
        not_done = 1.0 - dones_t[t]
        r_adj = rews[t] - luck_coef * lucks[t]
        delta = r_adj + gamma * (2.0 * next_v - 1.0) * not_done - (2.0 * vals[t] - 1.0)
        gae = delta + gamma * gae_lambda * not_done * gae
        adv[t] = gae
    ret_01 = ((vals * 2.0 - 1.0 + adv) * 0.5 + 0.5).clamp(0.0, 1.0)
    return adv, ret_01


def _cpu_state_dict(module: nn.Module) -> dict[str, torch.Tensor]:
    return {k: v.detach().cpu().clone() for k, v in module.state_dict().items()}


def _make_adamw(model: nn.Module, lr: float, device: torch.device) -> torch.optim.Optimizer:
    if device.type == "cuda":
        try:
            return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4, fused=True)
        except Exception:
            pass
    return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)


def _save_train_state(
    state_path: Path,
    model: LCTransformerNet,
    anchor_model: LCTransformerNet,
    opt: torch.optim.Optimizer,
    past_pool: list[LCTransformerNet],
    hof_pool: list[LCTransformerNet],
    upd: int,
    best_val_wr: float,
    plateau_strikes: int,
    total_games: int,
    history: list[dict[str, Any]],
) -> None:
    payload = {
        "cfg": model.cfg,
        "upd": upd,
        "best_val_wr": best_val_wr,
        "plateau_strikes": plateau_strikes,
        "total_games": total_games,
        "history": history,
        "model_state": _cpu_state_dict(model),
        "anchor_state": _cpu_state_dict(anchor_model),
        "opt_state": opt.state_dict(),
        "past_pool": [_cpu_state_dict(m) for m in past_pool[-4:]],
        "hof_pool": [_cpu_state_dict(m) for m in hof_pool[-4:]],
    }
    atomic_torch_save(payload, state_path)


def train_ppo(
    fmt: str = "gen4lc",
    n_envs: int = 32,
    rollout_steps: int = 16,
    updates: int = 100,
    ppo_epochs: int = 1,
    minibatch_size: int = 4096,
    lr: float = 1.5e-4,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
    clip_eps: float = 0.2,
    kl_coef: float = 0.04,
    luck_coef: float = 0.25,
    aux_coef: float = 0.30,
    save_every: int = 20,
    eval_every: int = 20,
    eval_games: int = 64,
    resume: bool = False,
    init_ckpt: Path | None = None,
    out_path: Path | None = None,
    team_pool: Path | None = None,
    device_str: str | None = None,
    use_amp: bool | None = None,
    use_compile: bool = False,
    compact: bool = False,
    seed: int = 42,
) -> Path:
    rng = random.Random(seed)
    gen = int(fmt[3])
    dex = lc_sim.Dex(str(ROOT / "data" / "dex" / f"gen{gen}.json"))
    train_teams, val_teams = load_team_pool(fmt, pool_path=team_pool)
    device = torch.device(device_str or ("cuda" if torch.cuda.is_available() else "cpu"))
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")

    amp_enabled = (device.type == "cuda") if use_amp is None else (use_amp and device.type == "cuda")
    amp_dtype = torch.bfloat16 if (amp_enabled and torch.cuda.is_bf16_supported()) else torch.float16
    tok_buf_dtype = torch.bfloat16 if (amp_enabled and amp_dtype == torch.bfloat16) else torch.float32
    use_scaler = amp_enabled and (amp_dtype == torch.float16)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    save_path = out_path or (ROOT / "checkpoints" / f"{fmt}.pt")
    best_path = save_path.with_name(f"{save_path.stem}_best{save_path.suffix}")
    state_path = save_path.with_name(f"{save_path.name}.train_state.pt")

    start_upd = 1
    best_val_wr = -1.0
    plateau_strikes = 0
    total_games = 0
    history: list[dict[str, Any]] = []

    if resume and state_path.exists():
        st = torch.load(state_path, map_location=device, weights_only=False)
        raw_model = LCTransformerNet(**st["cfg"]).to(device)
        raw_model.load_state_dict(st["model_state"])
        anchor_model = LCTransformerNet(**st["cfg"]).to(device)
        anchor_model.load_state_dict(st["anchor_state"])
        _disable_dropout(raw_model)
        _disable_dropout(anchor_model)
        anchor_model.eval()
        for p in anchor_model.parameters():
            p.requires_grad_(False)
        opt = _make_adamw(raw_model, lr=lr, device=device)
        try:
            opt.load_state_dict(st["opt_state"])
        except Exception:
            opt = torch.optim.AdamW(raw_model.parameters(), lr=lr, weight_decay=1e-4)
            opt.load_state_dict(st["opt_state"])
        past_pool = []
        for sd in st.get("past_pool", []):
            pm = LCTransformerNet(**st["cfg"]).to(device).eval()
            pm.load_state_dict(sd)
            _disable_dropout(pm)
            for p in pm.parameters():
                p.requires_grad_(False)
            past_pool.append(pm)
        if not past_pool:
            past_pool = [copy.deepcopy(raw_model).eval()]
        hof_pool = []
        for sd in st.get("hof_pool", []):
            hm = LCTransformerNet(**st["cfg"]).to(device).eval()
            hm.load_state_dict(sd)
            _disable_dropout(hm)
            for p in hm.parameters():
                p.requires_grad_(False)
            hof_pool.append(hm)
        if not hof_pool:
            hof_pool = [copy.deepcopy(raw_model).eval()]
        start_upd = int(st["upd"]) + 1
        best_val_wr = float(st.get("best_val_wr", -1.0))
        plateau_strikes = int(st.get("plateau_strikes", 0))
        total_games = int(st.get("total_games", 0))
        history = list(st.get("history", []))
        print(
            f"[ppo:{fmt}] resumed from {state_path} at upd={start_upd}/{updates} "
            f"(games={total_games}, best_val_wr={best_val_wr*100:.1f}%, n_envs={n_envs}, "
            f"ppo_epochs={ppo_epochs}, amp={amp_dtype if amp_enabled else 'off'})",
            flush=True,
        )
        if start_upd > updates:
            print(f"[ppo:{fmt}] already reached target updates ({updates}). Nothing to do.", flush=True)
            return save_path
    else:
        if init_ckpt and init_ckpt.exists():
            raw_model, _ = load_checkpoint(init_ckpt, device=device)
            print(f"[ppo:{fmt}] initialized from {init_ckpt} ({raw_model.num_parameters():,} params, n_envs={n_envs})", flush=True)
        else:
            raw_model = build_model(dex, compact=compact).to(device)
            print(f"[ppo:{fmt}] initialized fresh model ({raw_model.num_parameters():,} params, n_envs={n_envs})", flush=True)
        _disable_dropout(raw_model)
        anchor_model = copy.deepcopy(raw_model).eval()
        for p in anchor_model.parameters():
            p.requires_grad_(False)
        past_pool = [copy.deepcopy(raw_model).eval()]
        hof_pool = [copy.deepcopy(raw_model).eval()]
        opt = _make_adamw(raw_model, lr=lr, device=device)

    # Optionally compile forward/backward graph (ALWAYS save/EMA from raw_model!)
    exec_model: nn.Module = raw_model
    if use_compile and device.type == "cuda":
        try:
            exec_model = torch.compile(raw_model, mode="default")
            print(f"[ppo:{fmt}] torch.compile enabled (first update warms up kernels)", flush=True)
        except Exception as exc:
            print(f"[ppo:{fmt}] torch.compile unavailable ({exc}); running eager mode", flush=True)
            exec_model = raw_model

    # Mix original train teams with mutated variants to prevent memorization
    aug_teams = list(train_teams)
    for _ in range(min(32, len(train_teams))):
        aug_teams.append(mutate_team(rng.choice(train_teams), train_teams, rng))

    env = lc_sim.VecSelfPlayEnv(dex, aug_teams, n_envs=n_envs, seed=seed + start_upd)
    T = rollout_steps
    N = n_envs

    # Preallocated contiguous GPU rollout buffers (zero torch.cat reallocs!)
    buf_tok = torch.empty((2, T, N, lc_sim.N_TOKENS, lc_sim.TOKEN_DIM), dtype=tok_buf_dtype, device=device)
    buf_id = torch.empty((2, T, N, lc_sim.N_TOKENS, lc_sim.N_IDS_PER_TOKEN), dtype=torch.int32, device=device)
    buf_gf = torch.empty((2, T, N, lc_sim.GLOBAL_DIM), dtype=torch.float32, device=device)
    buf_mask = torch.empty((2, T, N, lc_sim.N_ACTIONS), dtype=torch.bool, device=device)
    buf_act = torch.empty((2, T, N), dtype=torch.long, device=device)
    buf_opp = torch.empty((2, T, N), dtype=torch.long, device=device)
    buf_logp = torch.empty((2, T, N), dtype=torch.float32, device=device)
    buf_val = torch.empty((2, T, N), dtype=torch.float32, device=device)
    buf_rew = torch.empty((T, N), dtype=torch.float32, device=device)
    buf_luck = torch.empty((T, N), dtype=torch.float32, device=device)
    buf_done = torch.empty((T, N), dtype=torch.float32, device=device)

    # Initial dual-side observation (subsequent steps come from fused step_and_observe_both_bytes!)
    raw0, raw1 = env.observe_both_bytes(hidden=True)
    cur_tok0, cur_id0, cur_gf0, cur_m0 = bytes_to_tensors(raw0, N, device, tok_dtype=tok_buf_dtype)
    cur_tok1, cur_id1, cur_gf1, cur_m1 = bytes_to_tensors(raw1, N, device, tok_dtype=tok_buf_dtype)

    session_start = time.perf_counter()
    session_games = 0

    for upd in range(start_upd, updates + 1):
        # Pick opponent policy from League (50% self, 30% past, 20% HoF)
        roll = rng.random()
        if roll < 0.50:
            opp_model: nn.Module = exec_model
            opp_tag = "self"
            is_self = True
        elif roll < 0.80 and past_pool:
            opp_model = rng.choice(past_pool)
            opp_tag = "past"
            is_self = False
        else:
            opp_model = rng.choice(hof_pool) if hof_pool else exec_model
            opp_tag = "hof"
            is_self = False

        exec_model.eval()
        with torch.inference_mode():
            for t in range(T):
                buf_tok[0, t].copy_(cur_tok0)
                buf_id[0, t].copy_(cur_id0)
                buf_gf[0, t].copy_(cur_gf0)
                buf_mask[0, t].copy_(cur_m0)

                if is_self:
                    buf_tok[1, t].copy_(cur_tok1)
                    buf_id[1, t].copy_(cur_id1)
                    buf_gf[1, t].copy_(cur_gf1)
                    buf_mask[1, t].copy_(cur_m1)

                    cat_tok = torch.cat([cur_tok0, cur_tok1], dim=0)
                    cat_id = torch.cat([cur_id0, cur_id1], dim=0)
                    cat_gf = torch.cat([cur_gf0, cur_gf1], dim=0)
                    cat_m = torch.cat([cur_m0, cur_m1], dim=0)
                    with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                        out_both = exec_model(cat_tok, cat_id, cat_gf, cat_m)
                    acts_both, logps_both = _sample_actions(out_both["policy_logits"])
                    vals_both = out_both["value"]
                    a0, a1 = acts_both[:N], acts_both[N:]
                    buf_logp[0, t].copy_(logps_both[:N])
                    buf_logp[1, t].copy_(logps_both[N:])
                    buf_val[0, t].copy_(vals_both[:N])
                    buf_val[1, t].copy_(vals_both[N:])
                    buf_act[1, t].copy_(a1)
                    buf_opp[1, t].copy_(a0)
                else:
                    with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                        out0 = exec_model(cur_tok0, cur_id0, cur_gf0, cur_m0)
                        out1 = opp_model(cur_tok1, cur_id1, cur_gf1, cur_m1)
                    a0, logp0 = _sample_actions(out0["policy_logits"])
                    a1, _ = _sample_actions(out1["policy_logits"])
                    buf_logp[0, t].copy_(logp0)
                    buf_val[0, t].copy_(out0["value"])

                buf_act[0, t].copy_(a0)
                buf_opp[0, t].copy_(a1)

                # Fused Rust step + dual-side encode in a single Rayon parallel pass!
                rewards, lucks, dones, fin_now, next_raw0, next_raw1 = env.step_and_observe_both_bytes(
                    a0.cpu().tolist(), a1.cpu().tolist(), auto_reset=True, hidden=True
                )
                total_games += fin_now
                session_games += fin_now

                buf_rew[t].copy_(torch.tensor(rewards, dtype=torch.float32))
                buf_luck[t].copy_(torch.tensor(lucks, dtype=torch.float32))
                buf_done[t].copy_(torch.tensor(dones, dtype=torch.float32))

                cur_tok0, cur_id0, cur_gf0, cur_m0 = bytes_to_tensors(next_raw0, N, device, tok_dtype=tok_buf_dtype)
                cur_tok1, cur_id1, cur_gf1, cur_m1 = bytes_to_tensors(next_raw1, N, device, tok_dtype=tok_buf_dtype)

            # Bootstrap value(s) using already-encoded cur_tok0 / cur_tok1!
            if is_self:
                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                    last_both = exec_model(
                        torch.cat([cur_tok0, cur_tok1], dim=0),
                        torch.cat([cur_id0, cur_id1], dim=0),
                        torch.cat([cur_gf0, cur_gf1], dim=0),
                        torch.cat([cur_m0, cur_m1], dim=0),
                    )["value"]
                last_v0, last_v1 = last_both[:N], last_both[N:]
            else:
                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                    last_v0 = exec_model(cur_tok0, cur_id0, cur_gf0, cur_m0)["value"]

        # Luck-adjusted GAE separately per side (zero time-series mixing!)
        adv0, ret0 = _compute_gae(buf_val[0], buf_rew, buf_luck, buf_done, last_v0, gamma, gae_lambda, luck_coef)
        if is_self:
            adv1, ret1 = _compute_gae(buf_val[1], -buf_rew, -buf_luck, buf_done, last_v1, gamma, gae_lambda, luck_coef)
            n_samples = 2 * T * N
            F_tok = buf_tok.reshape(n_samples, lc_sim.N_TOKENS, lc_sim.TOKEN_DIM)
            F_id = buf_id.reshape(n_samples, lc_sim.N_TOKENS, lc_sim.N_IDS_PER_TOKEN)
            F_gf = buf_gf.reshape(n_samples, lc_sim.GLOBAL_DIM)
            F_mask = buf_mask.reshape(n_samples, lc_sim.N_ACTIONS)
            F_act = buf_act.reshape(n_samples)
            F_opp = buf_opp.reshape(n_samples)
            F_old_logp = buf_logp.reshape(n_samples)
            F_ret = torch.cat([ret0.reshape(-1), ret1.reshape(-1)], dim=0)
            adv_flat = torch.cat([adv0.reshape(-1), adv1.reshape(-1)], dim=0)
        else:
            n_samples = T * N
            F_tok = buf_tok[0].reshape(n_samples, lc_sim.N_TOKENS, lc_sim.TOKEN_DIM)
            F_id = buf_id[0].reshape(n_samples, lc_sim.N_TOKENS, lc_sim.N_IDS_PER_TOKEN)
            F_gf = buf_gf[0].reshape(n_samples, lc_sim.GLOBAL_DIM)
            F_mask = buf_mask[0].reshape(n_samples, lc_sim.N_ACTIONS)
            F_act = buf_act[0].reshape(n_samples)
            F_opp = buf_opp[0].reshape(n_samples)
            F_old_logp = buf_logp[0].reshape(n_samples)
            F_ret = ret0.reshape(-1)
            adv_flat = adv0.reshape(-1)

        adv_flat = (adv_flat - adv_flat.mean()) / (adv_flat.std() + 1e-6)
        mb = min(max(1, minibatch_size), n_samples)

        # Precompute KL anchor_probs ONCE per update (eliminates redundant anchor passes across PPO epochs!)
        F_anchor_probs = torch.empty((n_samples, lc_sim.N_ACTIONS), dtype=torch.float32, device=device)
        with torch.inference_mode():
            for s in range(0, n_samples, mb):
                e = min(s + mb, n_samples)
                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                    a_logits = anchor_model(F_tok[s:e], F_id[s:e], F_gf[s:e], F_mask[s:e])["policy_logits"]
                F_anchor_probs[s:e].copy_(F.softmax(a_logits, dim=-1))

        exec_model.train()
        last_loss = 0.0
        last_kl = 0.0
        for _ep in range(max(1, ppo_epochs)):
            perm = torch.randperm(n_samples, device=device)
            for s in range(0, n_samples, mb):
                idx = perm[s:s + mb]
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                    out = exec_model(F_tok[idx], F_id[idx], F_gf[idx], F_mask[idx])
                    cur_log_probs = F.log_softmax(out["policy_logits"], dim=-1)
                    new_logp = cur_log_probs.gather(-1, F_act[idx].unsqueeze(-1)).squeeze(-1)
                    ratio = torch.exp((new_logp - F_old_logp[idx]).clamp(-10.0, 10.0))
                    surr1 = ratio * adv_flat[idx]
                    surr2 = ratio.clamp(1.0 - clip_eps, 1.0 + clip_eps) * adv_flat[idx]
                    loss_pi = -torch.min(surr1, surr2).mean()

                    # HL-Gauss value loss
                    v_tgt = hl_gauss_targets(F_ret[idx], n_bins=raw_model.n_bins)
                    loss_v = -(v_tgt * F.log_softmax(out["value_logits"], dim=-1)).sum(dim=-1).mean()

                    # Precomputed KL penalty anchor
                    loss_kl = F.kl_div(cur_log_probs, F_anchor_probs[idx], reduction="batchmean")

                    # Auxiliary losses (opp action, remaining turns)
                    loss_opp = F.cross_entropy(out["opp_policy_logits"], F_opp[idx])
                    loss_turns = F.mse_loss(out["aux_turns"].squeeze(-1), F_gf[idx, 1])
                    loss_aux = loss_opp + 0.5 * loss_turns

                    ent = -(cur_log_probs.exp() * cur_log_probs.clamp(min=-100.0)).sum(dim=-1).mean()
                    loss = loss_pi + 0.5 * loss_v + kl_coef * loss_kl + aux_coef * loss_aux - 0.01 * ent

                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()

                last_loss = float(loss.item())
                last_kl = float(loss_kl.item())

        # Slow EMA update on raw_model (clean uncompiled weights)
        with torch.no_grad():
            for pa, pm in zip(anchor_model.parameters(), raw_model.parameters()):
                pa.mul_(0.995).add_(pm, alpha=0.005)

        do_eval = (upd == start_upd) or (upd % max(1, eval_every) == 0) or (upd == updates)
        if do_eval:
            elapsed = max(time.perf_counter() - session_start, 1e-6)
            gps = session_games / elapsed
            wr = evaluate_vs_heuristic(
                raw_model, dex, val_teams, device,
                n_games=eval_games,
                amp_enabled=amp_enabled,
                amp_dtype=amp_dtype,
            )
            cur_lr = opt.param_groups[0]["lr"]
            history.append({
                "upd": upd,
                "games": total_games,
                "loss": round(last_loss, 4),
                "kl": round(last_kl, 4),
                "val_wr": round(wr, 4),
                "lr": cur_lr,
            })
            print(
                f"[ppo:{fmt}] upd={upd}/{updates} games={total_games} ({gps:.1f} g/s) "
                f"opp={opp_tag} lr={cur_lr:.2e} loss={last_loss:.3f} kl={last_kl:.4f} val_wr={wr*100:.1f}%",
                flush=True,
            )
            if wr > best_val_wr:
                best_val_wr = wr
                plateau_strikes = 0
                hof_pool.append(copy.deepcopy(raw_model).eval())
                if len(hof_pool) > 4:
                    hof_pool.pop(0)
                save_checkpoint(
                    raw_model,
                    best_path,
                    meta={"format": fmt, "stage": "ppo_best", "updates": upd, "games": total_games, "best_val_wr": round(best_val_wr, 4)},
                )
            else:
                plateau_strikes += 1
                if plateau_strikes >= 4:
                    for pg in opt.param_groups:
                        pg["lr"] *= 0.5
                    plateau_strikes = 0
                    print(f"[ppo:{fmt}] plateau detected -> halved LR to {opt.param_groups[0]['lr']:.2e}", flush=True)
            past_pool.append(copy.deepcopy(raw_model).eval())
            if len(past_pool) > 4:
                past_pool.pop(0)

        do_save = (upd % max(1, save_every) == 0) or (upd == updates)
        if do_save:
            save_checkpoint(
                raw_model,
                save_path,
                meta={"format": fmt, "stage": "ppo", "updates": upd, "games": total_games, "best_val_wr": round(best_val_wr, 4)},
            )
            _save_train_state(
                state_path, raw_model, anchor_model, opt, past_pool, hof_pool,
                upd, best_val_wr, plateau_strikes, total_games, history,
            )

    return save_path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--format", default="gen4lc")
    ap.add_argument("--n-envs", type=int, default=64)
    ap.add_argument("--rollout-steps", type=int, default=32)
    ap.add_argument("--updates", type=int, default=500)
    ap.add_argument("--ppo-epochs", type=int, default=1)
    ap.add_argument("--minibatch-size", type=int, default=4096)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--save-every", type=int, default=20)
    ap.add_argument("--eval-every", type=int, default=20)
    ap.add_argument("--eval-games", type=int, default=64)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--init-ckpt", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--team-pool", type=Path, default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--amp", action="store_true", default=None)
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--compact", action="store_true")
    ap.add_argument("--smoke-test", action="store_true")
    args = ap.parse_args()

    use_amp = False if args.no_amp else args.amp
    if args.smoke_test:
        p = train_ppo(
            fmt=args.format,
            n_envs=8,
            rollout_steps=4,
            updates=2,
            ppo_epochs=2,
            minibatch_size=16,
            save_every=1,
            eval_every=1,
            eval_games=8,
            compact=True,
            init_ckpt=args.init_ckpt,
            out_path=args.out,
            team_pool=args.team_pool,
            device_str="cpu",
            use_amp=False,
            use_compile=False,
        )
    else:
        p = train_ppo(
            fmt=args.format,
            n_envs=args.n_envs,
            rollout_steps=args.rollout_steps,
            updates=args.updates,
            ppo_epochs=args.ppo_epochs,
            minibatch_size=args.minibatch_size,
            lr=args.lr,
            save_every=args.save_every,
            eval_every=args.eval_every,
            eval_games=args.eval_games,
            resume=args.resume,
            init_ckpt=args.init_ckpt,
            out_path=args.out,
            team_pool=args.team_pool,
            device_str=args.device,
            use_amp=use_amp,
            use_compile=args.compile,
            compact=args.compact,
        )
    print(f"Saved PPO checkpoint: {p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
