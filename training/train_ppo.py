#!/usr/bin/env python3
"""
Hog Clanker / Wolfe_Alt6767 / Tactigon PPO Self-Play Trainer for Gen 3-8 LC.

Key ingredients:
  * Parallel Rust VecSelfPlayEnv with zero-copy PyBytes observations (no Python list overhead!)
  * League + Hall of Fame opponent pool (50% current self, 30% past checkpoints, 20% Hall of Fame)
  * Batched dual-side GPU forward pass + 2x training data per game during self-play
  * KL penalty anchor to imitation checkpoint / EMA target network
  * Luck-adjusted GAE advantage variance reduction using Rust `luck_delta` (Hog Clanker!)
  * 30% weighted auxiliary losses (remaining turns, opp action)
  * Minibatch PPO epochs + BF16/FP16 AMP + TF32 (optimized for Colab Pro L4/T4/A100 GPUs)
  * Atomic periodic auto-save + full `.train_state.pt` resume (disconnect-safe on Google Drive!)
  * Periodic held-out validation evaluation vs heuristic + automatic LR halving on plateau

Usage:
  python training/train_ppo.py --format gen4lc --device cuda --n-envs 1024 --minibatch-size 4096 --updates 3000 --resume
  python training/train_ppo.py --format gen4lc --smoke-test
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
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import lc_sim
from training.model import LCTransformerNet, atomic_torch_save, hl_gauss_targets, load_checkpoint, save_checkpoint
from training.teams import load_team_pool, mutate_team
from training.train_imitation import build_model


def bytes_to_tensors(
    raw: tuple[bytes, bytes, bytes, bytes],
    n_envs: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Convert contiguous Rust PyBytes observation buffers directly to GPU tensors with zero Python loops."""
    b_tok, b_id, b_gf, b_mask = raw
    t_tok = torch.from_numpy(
        np.frombuffer(b_tok, dtype=np.float32).reshape(n_envs, lc_sim.N_TOKENS, lc_sim.TOKEN_DIM).copy()
    ).to(device, non_blocking=True)
    t_id = torch.from_numpy(
        np.frombuffer(b_id, dtype=np.int32).reshape(n_envs, lc_sim.N_TOKENS, lc_sim.N_IDS_PER_TOKEN).copy()
    ).to(device, non_blocking=True, dtype=torch.long)
    t_gf = torch.from_numpy(
        np.frombuffer(b_gf, dtype=np.float32).reshape(n_envs, lc_sim.GLOBAL_DIM).copy()
    ).to(device, non_blocking=True)
    t_mask = torch.from_numpy(
        np.frombuffer(b_mask, dtype=np.bool_).reshape(n_envs, lc_sim.N_ACTIONS).copy()
    ).to(device, non_blocking=True)
    return t_tok, t_id, t_gf, t_mask


def evaluate_vs_heuristic(
    model: LCTransformerNet,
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
    with torch.no_grad():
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


def _cpu_state_dict(module: LCTransformerNet) -> dict[str, torch.Tensor]:
    return {k: v.detach().cpu().clone() for k, v in module.state_dict().items()}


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
    ppo_epochs: int = 3,
    minibatch_size: int = 512,
    lr: float = 1.5e-4,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
    clip_eps: float = 0.2,
    kl_coef: float = 0.04,
    luck_coef: float = 0.25,
    aux_coef: float = 0.30,
    save_every: int = 25,
    eval_every: int = 25,
    eval_games: int = 64,
    resume: bool = False,
    init_ckpt: Path | None = None,
    out_path: Path | None = None,
    team_pool: Path | None = None,
    device_str: str | None = None,
    use_amp: bool | None = None,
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
        model = LCTransformerNet(**st["cfg"]).to(device)
        model.load_state_dict(st["model_state"])
        anchor_model = LCTransformerNet(**st["cfg"]).to(device)
        anchor_model.load_state_dict(st["anchor_state"])
        anchor_model.eval()
        for p in anchor_model.parameters():
            p.requires_grad_(False)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        opt.load_state_dict(st["opt_state"])
        past_pool = []
        for sd in st.get("past_pool", []):
            pm = LCTransformerNet(**st["cfg"]).to(device).eval()
            pm.load_state_dict(sd)
            for p in pm.parameters():
                p.requires_grad_(False)
            past_pool.append(pm)
        if not past_pool:
            past_pool = [copy.deepcopy(model).eval()]
        hof_pool = []
        for sd in st.get("hof_pool", []):
            hm = LCTransformerNet(**st["cfg"]).to(device).eval()
            hm.load_state_dict(sd)
            for p in hm.parameters():
                p.requires_grad_(False)
            hof_pool.append(hm)
        if not hof_pool:
            hof_pool = [copy.deepcopy(model).eval()]
        start_upd = int(st["upd"]) + 1
        best_val_wr = float(st.get("best_val_wr", -1.0))
        plateau_strikes = int(st.get("plateau_strikes", 0))
        total_games = int(st.get("total_games", 0))
        history = list(st.get("history", []))
        print(
            f"[ppo:{fmt}] resumed from {state_path} at upd={start_upd}/{updates} "
            f"(games={total_games}, best_val_wr={best_val_wr*100:.1f}%, n_envs={n_envs}, "
            f"amp={amp_dtype if amp_enabled else 'off'})",
            flush=True,
        )
        if start_upd > updates:
            print(f"[ppo:{fmt}] already reached target updates ({updates}). Nothing to do.", flush=True)
            return save_path
    else:
        if init_ckpt and init_ckpt.exists():
            model, _ = load_checkpoint(init_ckpt, device=device)
            print(f"[ppo:{fmt}] initialized from {init_ckpt} ({model.num_parameters():,} params, n_envs={n_envs})", flush=True)
        else:
            model = build_model(dex, compact=compact).to(device)
            print(f"[ppo:{fmt}] initialized fresh model ({model.num_parameters():,} params, n_envs={n_envs})", flush=True)
        anchor_model = copy.deepcopy(model).eval()
        for p in anchor_model.parameters():
            p.requires_grad_(False)
        past_pool = [copy.deepcopy(model).eval()]
        hof_pool = [copy.deepcopy(model).eval()]
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    # Mix original train teams with mutated variants to prevent memorization
    aug_teams = list(train_teams)
    for _ in range(min(32, len(train_teams))):
        aug_teams.append(mutate_team(rng.choice(train_teams), train_teams, rng))

    env = lc_sim.VecSelfPlayEnv(dex, aug_teams, n_envs=n_envs, seed=seed + start_upd)
    session_start = time.perf_counter()
    session_games = 0

    for upd in range(start_upd, updates + 1):
        # Pick opponent policy from League (50% self, 30% past, 20% HoF)
        roll = rng.random()
        if roll < 0.50:
            opp_model = model
            opp_tag = "self"
            is_self = True
        elif roll < 0.80 and past_pool:
            opp_model = rng.choice(past_pool)
            opp_tag = "past"
            is_self = False
        else:
            opp_model = rng.choice(hof_pool) if hof_pool else model
            opp_tag = "hof"
            is_self = False

        # Side 0 buffers
        b_tok0, b_id0, b_gf0, b_mask0 = [], [], [], []
        b_act0, b_opp0, b_logp0, b_val0 = [], [], [], []
        # Side 1 buffers (used when is_self=True for 2x samples/game!)
        b_tok1, b_id1, b_gf1, b_mask1 = [], [], [], []
        b_act1, b_opp1, b_logp1, b_val1 = [], [], [], []
        # Shared step outcomes (from side 0 perspective)
        b_rew, b_luck, b_done = [], [], []

        model.eval()
        with torch.no_grad():
            for _ in range(rollout_steps):
                raw0, raw1 = env.observe_both_bytes(hidden=True)
                t_tok0, t_id0, t_gf0, t_m0 = bytes_to_tensors(raw0, n_envs, device)
                t_tok1, t_id1, t_gf1, t_m1 = bytes_to_tensors(raw1, n_envs, device)

                if is_self:
                    # Single batched [2*N] GPU forward pass for both sides!
                    cat_tok = torch.cat([t_tok0, t_tok1], dim=0)
                    cat_id = torch.cat([t_id0, t_id1], dim=0)
                    cat_gf = torch.cat([t_gf0, t_gf1], dim=0)
                    cat_m = torch.cat([t_m0, t_m1], dim=0)
                    with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                        out_both = model(cat_tok, cat_id, cat_gf, cat_m)
                    probs_both = F.softmax(out_both["policy_logits"], dim=-1)
                    dist_both = torch.distributions.Categorical(probs=probs_both)
                    acts_both = dist_both.sample()
                    logps_both = dist_both.log_prob(acts_both)
                    vals_both = out_both["value"]

                    a0, a1 = acts_both[:n_envs], acts_both[n_envs:]
                    logp0, logp1 = logps_both[:n_envs], logps_both[n_envs:]
                    val0, val1 = vals_both[:n_envs], vals_both[n_envs:]
                else:
                    with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                        out0 = model(t_tok0, t_id0, t_gf0, t_m0)
                        out1 = opp_model(t_tok1, t_id1, t_gf1, t_m1)
                    probs0 = F.softmax(out0["policy_logits"], dim=-1)
                    dist0 = torch.distributions.Categorical(probs=probs0)
                    a0 = dist0.sample()
                    logp0 = dist0.log_prob(a0)
                    val0 = out0["value"]

                    probs1 = F.softmax(out1["policy_logits"], dim=-1)
                    a1 = torch.distributions.Categorical(probs=probs1).sample()

                rewards, lucks, dones, _ = env.step_all(a0.cpu().tolist(), a1.cpu().tolist(), auto_reset=True)
                finished_now = sum(1 for d in dones if d)
                total_games += finished_now
                session_games += finished_now

                b_tok0.append(t_tok0)
                b_id0.append(t_id0)
                b_gf0.append(t_gf0)
                b_mask0.append(t_m0)
                b_act0.append(a0)
                b_opp0.append(a1)
                b_logp0.append(logp0)
                b_val0.append(val0)

                if is_self:
                    b_tok1.append(t_tok1)
                    b_id1.append(t_id1)
                    b_gf1.append(t_gf1)
                    b_mask1.append(t_m1)
                    b_act1.append(a1)
                    b_opp1.append(a0)
                    b_logp1.append(logp1)
                    b_val1.append(val1)

                b_rew.append(torch.tensor(rewards, dtype=torch.float32, device=device))
                b_luck.append(torch.tensor(lucks, dtype=torch.float32, device=device))
                b_done.append(torch.tensor(dones, dtype=torch.float32, device=device))

            # Bootstrap value(s)
            if is_self:
                raw_n0, raw_n1 = env.observe_both_bytes(hidden=True)
                tn0, idn0, gfn0, mn0 = bytes_to_tensors(raw_n0, n_envs, device)
                tn1, idn1, gfn1, mn1 = bytes_to_tensors(raw_n1, n_envs, device)
                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                    last_both = model(
                        torch.cat([tn0, tn1], dim=0),
                        torch.cat([idn0, idn1], dim=0),
                        torch.cat([gfn0, gfn1], dim=0),
                        torch.cat([mn0, mn1], dim=0),
                    )["value"]
                last_v0, last_v1 = last_both[:n_envs], last_both[n_envs:]
            else:
                tn0, idn0, gfn0, mn0 = bytes_to_tensors(env.observe_bytes(side=0, hidden=True), n_envs, device)
                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                    last_v0 = model(tn0, idn0, gfn0, mn0)["value"]

        # Luck-adjusted GAE (computed separately per side so time-series never mix!)
        rews = torch.stack(b_rew)
        lucks = torch.stack(b_luck)
        dones_t = torch.stack(b_done)
        adv0, ret0 = _compute_gae(torch.stack(b_val0), rews, lucks, dones_t, last_v0, gamma, gae_lambda, luck_coef)

        if is_self:
            adv1, ret1 = _compute_gae(torch.stack(b_val1), -rews, -lucks, dones_t, last_v1, gamma, gae_lambda, luck_coef)
            F_tok = torch.cat(b_tok0 + b_tok1, dim=0)
            F_id = torch.cat(b_id0 + b_id1, dim=0)
            F_gf = torch.cat(b_gf0 + b_gf1, dim=0)
            F_mask = torch.cat(b_mask0 + b_mask1, dim=0)
            F_act = torch.cat(b_act0 + b_act1, dim=0)
            F_opp = torch.cat(b_opp0 + b_opp1, dim=0)
            F_old_logp = torch.cat(b_logp0 + b_logp1, dim=0)
            F_ret = torch.cat([ret0.reshape(-1), ret1.reshape(-1)], dim=0)
            adv_flat = torch.cat([adv0.reshape(-1), adv1.reshape(-1)], dim=0)
        else:
            F_tok = torch.cat(b_tok0, dim=0)
            F_id = torch.cat(b_id0, dim=0)
            F_gf = torch.cat(b_gf0, dim=0)
            F_mask = torch.cat(b_mask0, dim=0)
            F_act = torch.cat(b_act0, dim=0)
            F_opp = torch.cat(b_opp0, dim=0)
            F_old_logp = torch.cat(b_logp0, dim=0)
            F_ret = ret0.reshape(-1)
            adv_flat = adv0.reshape(-1)

        adv_flat = (adv_flat - adv_flat.mean()) / (adv_flat.std() + 1e-6)
        n_samples = F_tok.shape[0]
        mb = min(max(1, minibatch_size), n_samples)

        model.train()
        last_loss = 0.0
        last_kl = 0.0
        for _ep in range(max(1, ppo_epochs)):
            perm = torch.randperm(n_samples, device=device)
            for s in range(0, n_samples, mb):
                idx = perm[s:s + mb]
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                    out = model(F_tok[idx], F_id[idx], F_gf[idx], F_mask[idx])
                    dist = torch.distributions.Categorical(logits=out["policy_logits"])
                    new_logp = dist.log_prob(F_act[idx])
                    ratio = torch.exp((new_logp - F_old_logp[idx]).clamp(-10.0, 10.0))
                    surr1 = ratio * adv_flat[idx]
                    surr2 = ratio.clamp(1.0 - clip_eps, 1.0 + clip_eps) * adv_flat[idx]
                    loss_pi = -torch.min(surr1, surr2).mean()

                    # HL-Gauss value loss
                    v_tgt = hl_gauss_targets(F_ret[idx], n_bins=model.n_bins)
                    loss_v = -(v_tgt * F.log_softmax(out["value_logits"], dim=-1)).sum(dim=-1).mean()

                    # KL penalty anchor to imitation / EMA target
                    with torch.no_grad():
                        anchor_logits = anchor_model(F_tok[idx], F_id[idx], F_gf[idx], F_mask[idx])["policy_logits"]
                        anchor_probs = F.softmax(anchor_logits, dim=-1)
                    cur_log_probs = F.log_softmax(out["policy_logits"], dim=-1)
                    loss_kl = F.kl_div(cur_log_probs, anchor_probs, reduction="batchmean")

                    # Auxiliary losses (opp action, remaining turns)
                    loss_opp = F.cross_entropy(out["opp_policy_logits"], F_opp[idx])
                    loss_turns = F.mse_loss(out["aux_turns"].squeeze(-1), F_gf[idx, 1])
                    loss_aux = loss_opp + 0.5 * loss_turns

                    ent = dist.entropy().mean()
                    loss = loss_pi + 0.5 * loss_v + kl_coef * loss_kl + aux_coef * loss_aux - 0.01 * ent

                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()

                last_loss = float(loss.item())
                last_kl = float(loss_kl.item())

        # Slow EMA update of anchor network
        with torch.no_grad():
            for pa, pm in zip(anchor_model.parameters(), model.parameters()):
                pa.mul_(0.995).add_(pm, alpha=0.005)

        do_eval = (upd == start_upd) or (upd % max(1, eval_every) == 0) or (upd == updates)
        if do_eval:
            elapsed = max(time.perf_counter() - session_start, 1e-6)
            gps = session_games / elapsed
            wr = evaluate_vs_heuristic(
                model, dex, val_teams, device,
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
                hof_pool.append(copy.deepcopy(model).eval())
                if len(hof_pool) > 4:
                    hof_pool.pop(0)
                save_checkpoint(
                    model,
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
            past_pool.append(copy.deepcopy(model).eval())
            if len(past_pool) > 4:
                past_pool.pop(0)

        do_save = (upd % max(1, save_every) == 0) or (upd == updates)
        if do_save:
            save_checkpoint(
                model,
                save_path,
                meta={"format": fmt, "stage": "ppo", "updates": upd, "games": total_games, "best_val_wr": round(best_val_wr, 4)},
            )
            _save_train_state(
                state_path, model, anchor_model, opt, past_pool, hof_pool,
                upd, best_val_wr, plateau_strikes, total_games, history,
            )

    return save_path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--format", default="gen4lc")
    ap.add_argument("--n-envs", type=int, default=64)
    ap.add_argument("--rollout-steps", type=int, default=32)
    ap.add_argument("--updates", type=int, default=500)
    ap.add_argument("--ppo-epochs", type=int, default=3)
    ap.add_argument("--minibatch-size", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--save-every", type=int, default=25)
    ap.add_argument("--eval-every", type=int, default=25)
    ap.add_argument("--eval-games", type=int, default=64)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--init-ckpt", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--team-pool", type=Path, default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--amp", action="store_true", default=None)
    ap.add_argument("--no-amp", action="store_true")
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
            compact=args.compact,
        )
    print(f"Saved PPO checkpoint: {p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
