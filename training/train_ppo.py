#!/usr/bin/env python3
"""
Hog Clanker / Wolfe_Alt6767 / Tactigon / ChangClef PPO Self-Play Trainer for Gen 3-8 LC.

Features:
  * Supports both v1 (8-layer LayerNorm ~7.0M) and v2 (4-layer RMSNorm + 6x6 bias ~4.0M)
  * Zero-alloc Rust keys + fused `step_and_observe_both_ex_bytes` (supports mixed v2 vs v1!)
  * Preallocated contiguous BF16/int32 GPU rollout buffers + pinned host staging
  * Batched dual-side GPU forward pass + 2x training samples/game during self-play
  * Fast log_softmax + torch.multinomial + gather (no Categorical validate_args syncs)
  * Precomputed KL `anchor_probs` once per update
  * GAE lambda=0.80 default (ChangClef +12 Elo), luck-adjusted rewards, masked aux_fate final HP
  * MuonWithAuxAdam (--optimizer muon) or fused AdamW (--optimizer adamw)
  * LR floor (--min-lr), smoothed plateau patience (--plateau-patience), and --override-lr revival
  * Evaluates vs 0-ply heuristic (val_wr), 1-ply Rust search bot (search_wr), and optional v1 sparring (vs_v1)
  * Atomic periodic auto-save + full `.train_state.pt` resume (disconnect-safe on Drive!)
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
from training.optim import make_muon_optimizer
from training.teams import load_team_pool, mutate_team
from training.train_imitation import SLOT_ORDER_NP, build_model


def _disable_dropout(model: nn.Module) -> None:
    """Disable dropout during PPO for exact rollout/update policy ratios and fastest SDPA kernels."""
    for m in model.modules():
        if isinstance(m, nn.Dropout):
            m.p = 0.0


def bytes_ex_to_tensors(
    raw: tuple[bytes, bytes, bytes, bytes, bytes],
    n_envs: int,
    device: torch.device,
    tok_dtype: torch.dtype = torch.float32,
    need_pair: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Convert contiguous Rust PyBytes 5-tuple buffers to GPU tensors with zero Python loops."""
    b_tok, b_id, b_gf, b_mask, b_pair = raw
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
    t_pair: torch.Tensor | None = None
    if need_pair and len(b_pair) > 0:
        t_pair = torch.from_numpy(
            np.frombuffer(b_pair, dtype=np.float32).reshape(n_envs, lc_sim.PAIR_LEN).copy()
        )
    if device.type == "cuda":
        t_tok = t_tok.pin_memory().to(device, dtype=tok_dtype, non_blocking=True)
        t_id = t_id.pin_memory().to(device, non_blocking=True)
        t_gf = t_gf.pin_memory().to(device, non_blocking=True)
        t_mask = t_mask.pin_memory().to(device, non_blocking=True)
        if t_pair is not None:
            t_pair = t_pair.pin_memory().to(device, dtype=tok_dtype, non_blocking=True)
    else:
        t_tok = t_tok.to(device, dtype=tok_dtype)
        if t_pair is not None:
            t_pair = t_pair.to(device, dtype=tok_dtype)
    return t_tok, t_id, t_gf, t_mask, t_pair


def _sample_actions(logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Fast Categorical sampling without validate_args host/device syncs."""
    logp_all = F.log_softmax(logits.float(), dim=-1)
    probs = logp_all.exp()
    acts = torch.multinomial(probs, 1).squeeze(-1)
    chosen_logp = logp_all.gather(-1, acts.unsqueeze(-1)).squeeze(-1)
    return acts, chosen_logp


def _run_eval_loop(
    model: nn.Module,
    dex: lc_sim.Dex,
    val_teams: list[list[dict[str, Any]]],
    device: torch.device,
    opp_fn,
    n_games: int = 64,
    seed: int = 999,
    amp_enabled: bool = False,
    amp_dtype: torch.dtype = torch.float32,
) -> float:
    n_envs = max(2, n_games)
    env = lc_sim.VecSelfPlayEnv(dex, val_teams, n_envs=n_envs, seed=seed)
    obs_v = getattr(model, "obs_version", 1)
    model.eval()
    wins = 0
    finished = 0
    with torch.inference_mode():
        for step in range(90):
            t_tok, t_id, t_gf, t_mask, t_pair = bytes_ex_to_tensors(
                env.observe_bytes_ex(side=0, hidden=True, obs_version=obs_v),
                n_envs,
                device,
                need_pair=(obs_v >= 2),
            )
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                logits = model(t_tok, t_id, t_gf, t_mask, pair_feats=t_pair)["policy_logits"]
            a0 = logits.argmax(dim=-1).cpu().tolist()
            a1 = opp_fn(env, step)
            _, _, dones, w = env.step_all(a0, a1, auto_reset=True)
            for di, wi in zip(dones, w):
                if di:
                    finished += 1
                    if wi == 0:
                        wins += 1
            if finished >= n_games:
                break
    return wins / max(finished, 1)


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
    """Measure win rate of `model` (side 0) against Rust heuristic_actions (side 1)."""
    return _run_eval_loop(
        model, dex, val_teams, device,
        opp_fn=lambda env, _step: env.heuristic_actions(1),
        n_games=n_games, seed=seed, amp_enabled=amp_enabled, amp_dtype=amp_dtype,
    )


def evaluate_vs_search_bot(
    model: nn.Module,
    dex: lc_sim.Dex,
    val_teams: list[list[dict[str, Any]]],
    device: torch.device,
    n_games: int = 32,
    seed: int = 1337,
    amp_enabled: bool = False,
    amp_dtype: torch.dtype = torch.float32,
) -> float:
    """Measure win rate of `model` (side 0) against Rust 1-ply Regret-Matching search bot (side 1)."""
    return _run_eval_loop(
        model, dex, val_teams, device,
        opp_fn=lambda env, step: env.search_actions(1, seed=seed + step),
        n_games=n_games, seed=seed, amp_enabled=amp_enabled, amp_dtype=amp_dtype,
    )


def evaluate_vs_model(
    model: nn.Module,
    opp_model: nn.Module,
    dex: lc_sim.Dex,
    val_teams: list[list[dict[str, Any]]],
    device: torch.device,
    n_games: int = 64,
    seed: int = 2027,
    amp_enabled: bool = False,
    amp_dtype: torch.dtype = torch.float32,
) -> float:
    """Head-to-head eval supporting mixed architectures (e.g. v2 side 0 vs frozen v1 side 1)."""
    o_obs_v = getattr(opp_model, "obs_version", 1)
    opp_model.eval()

    def _opp_fn(env: lc_sim.VecSelfPlayEnv, _step: int) -> list[int]:
        n_envs = max(2, n_games)
        tok1, id1, gf1, m1, pf1 = bytes_ex_to_tensors(
            env.observe_bytes_ex(side=1, hidden=True, obs_version=o_obs_v),
            n_envs, device, need_pair=(o_obs_v >= 2),
        )
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
            logits1 = opp_model(tok1, id1, gf1, m1, pair_feats=pf1)["policy_logits"]
        return logits1.argmax(dim=-1).cpu().tolist()

    return _run_eval_loop(
        model, dex, val_teams, device, opp_fn=_opp_fn,
        n_games=n_games, seed=seed, amp_enabled=amp_enabled, amp_dtype=amp_dtype,
    )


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


def _make_optimizer(model: nn.Module, lr: float, optimizer_name: str, device: torch.device) -> torch.optim.Optimizer:
    if optimizer_name == "muon":
        return make_muon_optimizer(model, lr=lr, weight_decay=1e-4)
    return _make_adamw(model, lr=lr, device=device)


def _base_lr(opt: torch.optim.Optimizer) -> float:
    for pg in opt.param_groups:
        if not pg.get("use_muon", False):
            return float(pg["lr"])
    return float(opt.param_groups[0]["lr"])


def _set_opt_lr(opt: torch.optim.Optimizer, new_lr: float) -> None:
    for pg in opt.param_groups:
        if pg.get("use_muon", False):
            pg["lr"] = min(new_lr * 6.0, 1.2e-3)
        else:
            pg["lr"] = new_lr


def _save_train_state(
    state_path: Path,
    model: LCTransformerNet,
    anchor_model: LCTransformerNet,
    opt: torch.optim.Optimizer,
    past_pool: list[LCTransformerNet],
    hof_pool: list[LCTransformerNet],
    upd: int,
    best_val_wr: float,
    best_smooth_score: float,
    plateau_strikes: int,
    total_games: int,
    history: list[dict[str, Any]],
    optimizer_name: str,
) -> None:
    atomic_torch_save(
        {
            "cfg": model.cfg,
            "model_state": _cpu_state_dict(model),
            "anchor_state": _cpu_state_dict(anchor_model),
            "opt_state": opt.state_dict(),
            "optimizer_name": optimizer_name,
            "past_pool": [_cpu_state_dict(m) for m in past_pool],
            "hof_pool": [_cpu_state_dict(m) for m in hof_pool],
            "upd": upd,
            "best_val_wr": best_val_wr,
            "best_smooth_score": best_smooth_score,
            "plateau_strikes": plateau_strikes,
            "total_games": total_games,
            "history": history,
        },
        state_path,
    )


def _backfill_fate(
    step_final_hps: np.ndarray,
    dones_np: np.ndarray,
    pre_actives: np.ndarray,
    obs_v: int,
    is_self: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Backfill exact terminal HP fractions [2, T, N, 12] and validity mask [2, T, N]."""
    T, N = dones_np.shape
    fate = np.zeros((2, T, N, 12), dtype=np.float32)
    fvalid = np.zeros((2, T, N), dtype=np.float32)
    cur_hp = np.zeros((N, 12), dtype=np.float32)
    has_term = np.zeros(N, dtype=np.float32)

    for t in range(T - 1, -1, -1):
        done_mask = dones_np[t] > 0.5
        if np.any(done_mask):
            cur_hp[done_mask] = step_final_hps[t, done_mask]
            has_term[done_mask] = 1.0
        fvalid[0, t] = has_term
        if is_self:
            fvalid[1, t] = has_term
        if np.any(has_term > 0.5):
            if obs_v >= 2:
                pa0 = pre_actives[t, :, 0]
                pa1 = pre_actives[t, :, 1]
                o0 = SLOT_ORDER_NP[pa0]
                o1 = SLOT_ORDER_NP[pa1] + 6
                rows = np.arange(N)[:, None]
                fate[0, t, :, :6] = cur_hp[rows, o0]
                fate[0, t, :, 6:] = cur_hp[rows, o1]
                if is_self:
                    fate[1, t, :, :6] = cur_hp[rows, o1]
                    fate[1, t, :, 6:] = cur_hp[rows, o0]
            else:
                fate[0, t] = cur_hp
                if is_self:
                    fate[1, t, :, :6] = cur_hp[:, 6:]
                    fate[1, t, :, 6:] = cur_hp[:, :6]
    return fate, fvalid


def train_ppo(
    fmt: str = "gen4lc",
    n_envs: int = 2048,
    rollout_steps: int = 32,
    updates: int = 100,
    ppo_epochs: int = 1,
    minibatch_size: int = 4096,
    lr: float = 1.5e-4,
    min_lr: float = 1.5e-5,
    override_lr: float = 0.0,
    plateau_patience: int = 8,
    gamma: float = 0.99,
    gae_lambda: float = 0.80,
    clip_eps: float = 0.2,
    kl_coef: float = 0.04,
    luck_coef: float = 0.25,
    aux_coef: float = 0.30,
    save_every: int = 20,
    eval_every: int = 20,
    eval_games: int = 64,
    eval_search_games: int = 32,
    resume: bool = False,
    reset_opt: bool = False,
    init_ckpt: Path | None = None,
    sparring_ckpt: Path | None = None,
    out_path: Path | None = None,
    team_pool: Path | None = None,
    device_str: str | None = None,
    use_amp: bool | None = None,
    use_compile: bool = False,
    compact: bool = False,
    arch: str = "v1",
    optimizer_name: str | None = None,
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
    best_smooth_score = -1.0
    plateau_strikes = 0
    total_games = 0
    history: list[dict[str, Any]] = []
    opt_choice = optimizer_name or ("muon" if arch == "v2" else "adamw")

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

        saved_opt_name = st.get("optimizer_name", "adamw")
        opt_choice = saved_opt_name if (not reset_opt and optimizer_name is None) else (optimizer_name or saved_opt_name)
        opt = _make_optimizer(raw_model, lr=lr, optimizer_name=opt_choice, device=device)
        if not reset_opt and opt_choice == saved_opt_name:
            try:
                opt.load_state_dict(st["opt_state"])
            except Exception:
                if opt_choice == "adamw":
                    opt = torch.optim.AdamW(raw_model.parameters(), lr=lr, weight_decay=1e-4)
                    opt.load_state_dict(st["opt_state"])
                else:
                    print(f"[ppo:{fmt}] could not load opt_state into {opt_choice}; starting fresh optimizer state", flush=True)

        past_pool = []
        for sd in st.get("past_pool", []):
            pm = LCTransformerNet(**st["cfg"]).to(device).eval()
            pm.load_state_dict(sd)
            _disable_dropout(pm)
            for p in pm.parameters():
                p.requires_grad_(False)
            past_pool.append(pm)
        if not past_pool:
            past_pool.append(copy.deepcopy(raw_model).eval())
        hof_pool = []
        for sd in st.get("hof_pool", []):
            hm = LCTransformerNet(**st["cfg"]).to(device).eval()
            hm.load_state_dict(sd)
            _disable_dropout(hm)
            for p in hm.parameters():
                p.requires_grad_(False)
            hof_pool.append(hm)
        if not hof_pool:
            hof_pool.append(copy.deepcopy(raw_model).eval())

        start_upd = int(st["upd"]) + 1
        best_val_wr = float(st.get("best_val_wr", -1.0))
        best_smooth_score = float(st.get("best_smooth_score", best_val_wr))
        plateau_strikes = int(st.get("plateau_strikes", 0))
        total_games = int(st.get("total_games", 0))
        history = list(st.get("history", []))

        cur_lr = _base_lr(opt)
        if override_lr > 0.0:
            _set_opt_lr(opt, override_lr)
            plateau_strikes = 0
            print(f"[ppo:{fmt}] override LR applied: {cur_lr:.2e} -> {override_lr:.2e} (plateau_strikes reset)", flush=True)
        elif min_lr > 0.0 and cur_lr < min_lr:
            _set_opt_lr(opt, min_lr)
            plateau_strikes = 0
            print(f"[ppo:{fmt}] clamped resumed LR to floor: {cur_lr:.2e} -> {min_lr:.2e} (plateau_strikes reset)", flush=True)

        print(
            f"[ppo:{fmt}] resumed from {state_path} at upd={start_upd}/{updates} "
            f"(arch=v{raw_model.arch_version}, opt={opt_choice}, games={total_games}, "
            f"best_val_wr={max(best_val_wr, 0)*100:.1f}%, n_envs={n_envs}, lr={_base_lr(opt):.2e}, "
            f"gae_lambda={gae_lambda}, amp={amp_dtype if amp_enabled else 'off'})",
            flush=True,
        )
    else:
        if init_ckpt is not None and init_ckpt.exists():
            raw_model, _ = load_checkpoint(init_ckpt, device=device)
            _disable_dropout(raw_model)
            print(
                f"[ppo:{fmt}] initialized from {init_ckpt} "
                f"(arch=v{raw_model.arch_version}, {raw_model.num_parameters():,} params, n_envs={n_envs}, opt={opt_choice})",
                flush=True,
            )
        else:
            raw_model = build_model(dex, compact=compact, arch=arch).to(device)
            _disable_dropout(raw_model)
            print(
                f"[ppo:{fmt}] starting fresh "
                f"(arch=v{raw_model.arch_version}, {raw_model.num_parameters():,} params, n_envs={n_envs}, opt={opt_choice})",
                flush=True,
            )
        anchor_model = copy.deepcopy(raw_model).eval()
        for p in anchor_model.parameters():
            p.requires_grad_(False)
        opt_choice = optimizer_name or ("muon" if raw_model.arch_version == 2 else "adamw")
        opt = _make_optimizer(raw_model, lr=lr, optimizer_name=opt_choice, device=device)
        past_pool = [copy.deepcopy(raw_model).eval()]
        hof_pool = [copy.deepcopy(raw_model).eval()]

    # Optional frozen sparring partner (e.g. v1 gen4lc_best.pt for mixed v2 vs v1 league & vs_v1 eval)
    sparring_model: LCTransformerNet | None = None
    sparring_obs_v = 1
    if sparring_ckpt is not None and Path(sparring_ckpt).exists():
        sparring_model, sp_meta = load_checkpoint(Path(sparring_ckpt), device=device)
        _disable_dropout(sparring_model)
        sparring_model.eval()
        for p in sparring_model.parameters():
            p.requires_grad_(False)
        sparring_obs_v = sparring_model.obs_version
        print(
            f"[ppo:{fmt}] loaded sparring partner {sparring_ckpt} "
            f"(arch=v{sparring_model.arch_version}, obs_v{sparring_obs_v}, best_val_wr={sp_meta.get('best_val_wr', 'n/a')})",
            flush=True,
        )

    if start_upd > updates:
        print(f"[ppo:{fmt}] already completed {start_upd - 1}/{updates} updates.", flush=True)
        return save_path

    obs_v = raw_model.obs_version
    need_pair = obs_v >= 2

    exec_model: nn.Module = raw_model
    if use_compile and hasattr(torch, "compile"):
        try:
            exec_model = torch.compile(raw_model, mode="default")
            print(f"[ppo:{fmt}] torch.compile enabled (first update warms up kernels)", flush=True)
        except Exception as e:
            print(f"[ppo:{fmt}] torch.compile skipped ({e})", flush=True)
            exec_model = raw_model

    # Team pool with mutation diversity (Hog Clanker)
    augmented_pool = list(train_teams)
    n_mut = min(len(train_teams) // 4, 250)
    for t in train_teams[:n_mut]:
        augmented_pool.append(mutate_team(t, train_teams, rng))

    env = lc_sim.VecSelfPlayEnv(dex, augmented_pool, n_envs=n_envs, seed=seed)
    session_start = time.perf_counter()
    session_games = 0

    T = rollout_steps
    N = n_envs
    # Preallocated contiguous GPU rollout buffers
    buf_tok = torch.empty((2, T, N, lc_sim.N_TOKENS, lc_sim.TOKEN_DIM), dtype=tok_buf_dtype, device=device)
    buf_id = torch.empty((2, T, N, lc_sim.N_TOKENS, lc_sim.N_IDS_PER_TOKEN), dtype=torch.int32, device=device)
    buf_gf = torch.empty((2, T, N, lc_sim.GLOBAL_DIM), dtype=torch.float32, device=device)
    buf_mask = torch.empty((2, T, N, lc_sim.N_ACTIONS), dtype=torch.bool, device=device)
    buf_pair = (
        torch.empty((2, T, N, lc_sim.PAIR_LEN), dtype=tok_buf_dtype, device=device)
        if need_pair
        else None
    )
    buf_act = torch.empty((2, T, N), dtype=torch.long, device=device)
    buf_opp = torch.empty((2, T, N), dtype=torch.long, device=device)
    buf_logp = torch.empty((2, T, N), dtype=torch.float32, device=device)
    buf_val = torch.empty((2, T, N), dtype=torch.float32, device=device)
    buf_rew = torch.empty((T, N), dtype=torch.float32, device=device)
    buf_luck = torch.empty((T, N), dtype=torch.float32, device=device)
    buf_done = torch.empty((T, N), dtype=torch.float32, device=device)

    # Host arrays for exact terminal aux_fate backfill
    step_final_hps = np.zeros((T, N, 12), dtype=np.float32)
    step_dones_np = np.zeros((T, N), dtype=np.float32)
    step_pre_act = np.zeros((T, N, 2), dtype=np.int64)

    recent_scores: list[float] = [float(h.get("score", h.get("val_wr", 0.0))) for h in history[-3:]]

    for upd in range(start_upd, updates + 1):
        r_opp = rng.random()
        opp_obs_v = obs_v
        if sparring_model is not None and r_opp < 0.10:
            opp_model: nn.Module = sparring_model
            opp_tag = "sparring"
            opp_obs_v = sparring_obs_v
        elif r_opp < (0.55 if sparring_model is not None else 0.50):
            opp_model = exec_model
            opp_tag = "self"
        elif r_opp < 0.80:
            opp_model = rng.choice(past_pool)
            opp_tag = "past"
        else:
            opp_model = rng.choice(hof_pool)
            opp_tag = "hof"
        is_self = opp_tag == "self"

        exec_model.eval()
        raw0_ex, raw1_ex = env.observe_both_bytes_ex(hidden=True, obs_v0=obs_v, obs_v1=opp_obs_v)
        cur_tok0, cur_id0, cur_gf0, cur_m0, cur_p0 = bytes_ex_to_tensors(raw0_ex, N, device, tok_dtype=tok_buf_dtype, need_pair=need_pair)
        cur_tok1, cur_id1, cur_gf1, cur_m1, cur_p1 = bytes_ex_to_tensors(raw1_ex, N, device, tok_dtype=tok_buf_dtype, need_pair=(opp_obs_v >= 2))

        with torch.inference_mode():
            for t in range(T):
                buf_tok[0, t].copy_(cur_tok0)
                buf_id[0, t].copy_(cur_id0)
                buf_gf[0, t].copy_(cur_gf0)
                buf_mask[0, t].copy_(cur_m0)
                if buf_pair is not None and cur_p0 is not None:
                    buf_pair[0, t].copy_(cur_p0)

                if is_self:
                    buf_tok[1, t].copy_(cur_tok1)
                    buf_id[1, t].copy_(cur_id1)
                    buf_gf[1, t].copy_(cur_gf1)
                    buf_mask[1, t].copy_(cur_m1)
                    if buf_pair is not None and cur_p1 is not None:
                        buf_pair[1, t].copy_(cur_p1)
                    cat_tok = torch.cat([cur_tok0, cur_tok1], dim=0)
                    cat_id = torch.cat([cur_id0, cur_id1], dim=0)
                    cat_gf = torch.cat([cur_gf0, cur_gf1], dim=0)
                    cat_m = torch.cat([cur_m0, cur_m1], dim=0)
                    cat_p = torch.cat([cur_p0, cur_p1], dim=0) if (need_pair and cur_p0 is not None and cur_p1 is not None) else None
                    with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                        out_both = exec_model(cat_tok, cat_id, cat_gf, cat_m, pair_feats=cat_p)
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
                        out0 = exec_model(cur_tok0, cur_id0, cur_gf0, cur_m0, pair_feats=cur_p0)
                        out1 = opp_model(cur_tok1, cur_id1, cur_gf1, cur_m1, pair_feats=cur_p1)
                    a0, logp0 = _sample_actions(out0["policy_logits"])
                    a1, _ = _sample_actions(out1["policy_logits"])
                    buf_logp[0, t].copy_(logp0)
                    buf_val[0, t].copy_(out0["value"])

                buf_act[0, t].copy_(a0)
                buf_opp[0, t].copy_(a1)

                rewards, lucks, dones, fin_now, b_fhps, b_pact, next_raw0, next_raw1 = env.step_and_observe_both_ex_bytes(
                    a0.cpu().tolist(), a1.cpu().tolist(),
                    auto_reset=True, hidden=True, obs_v0=obs_v, obs_v1=opp_obs_v,
                )
                total_games += fin_now
                session_games += fin_now

                d_arr = np.asarray(dones, dtype=np.float32)
                step_dones_np[t] = d_arr
                step_final_hps[t] = np.frombuffer(b_fhps, dtype=np.float32).reshape(N, 12)
                step_pre_act[t] = np.frombuffer(b_pact, dtype=np.uint8).reshape(N, 2)

                buf_rew[t].copy_(torch.tensor(rewards, dtype=torch.float32))
                buf_luck[t].copy_(torch.tensor(lucks, dtype=torch.float32))
                buf_done[t].copy_(torch.from_numpy(d_arr))

                cur_tok0, cur_id0, cur_gf0, cur_m0, cur_p0 = bytes_ex_to_tensors(next_raw0, N, device, tok_dtype=tok_buf_dtype, need_pair=need_pair)
                cur_tok1, cur_id1, cur_gf1, cur_m1, cur_p1 = bytes_ex_to_tensors(next_raw1, N, device, tok_dtype=tok_buf_dtype, need_pair=(opp_obs_v >= 2))

            if is_self:
                cat_p_last = torch.cat([cur_p0, cur_p1], dim=0) if (need_pair and cur_p0 is not None and cur_p1 is not None) else None
                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                    last_both = exec_model(
                        torch.cat([cur_tok0, cur_tok1], dim=0),
                        torch.cat([cur_id0, cur_id1], dim=0),
                        torch.cat([cur_gf0, cur_gf1], dim=0),
                        torch.cat([cur_m0, cur_m1], dim=0),
                        pair_feats=cat_p_last,
                    )["value"]
                last_v0, last_v1 = last_both[:N], last_both[N:]
            else:
                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                    last_v0 = exec_model(cur_tok0, cur_id0, cur_gf0, cur_m0, pair_feats=cur_p0)["value"]

        # Luck-adjusted GAE separately per side (zero time-series mixing)
        adv0, ret0 = _compute_gae(buf_val[0], buf_rew, buf_luck, buf_done, last_v0, gamma, gae_lambda, luck_coef)
        fate_np, fvalid_np = _backfill_fate(step_final_hps, step_dones_np, step_pre_act, obs_v, is_self)

        if is_self:
            adv1, ret1 = _compute_gae(buf_val[1], -buf_rew, -buf_luck, buf_done, last_v1, gamma, gae_lambda, luck_coef)
            n_samples = 2 * T * N
            F_tok = buf_tok.reshape(n_samples, lc_sim.N_TOKENS, lc_sim.TOKEN_DIM)
            F_id = buf_id.reshape(n_samples, lc_sim.N_TOKENS, lc_sim.N_IDS_PER_TOKEN)
            F_gf = buf_gf.reshape(n_samples, lc_sim.GLOBAL_DIM)
            F_mask = buf_mask.reshape(n_samples, lc_sim.N_ACTIONS)
            F_pair = buf_pair.reshape(n_samples, lc_sim.PAIR_LEN) if buf_pair is not None else None
            F_act = buf_act.reshape(n_samples)
            F_opp = buf_opp.reshape(n_samples)
            F_old_logp = buf_logp.reshape(n_samples)
            F_ret = torch.cat([ret0.reshape(-1), ret1.reshape(-1)], dim=0)
            adv_flat = torch.cat([adv0.reshape(-1), adv1.reshape(-1)], dim=0)
            F_fate = torch.from_numpy(fate_np.reshape(n_samples, 12)).to(device, non_blocking=True)
            F_fvalid = torch.from_numpy(fvalid_np.reshape(n_samples)).to(device, non_blocking=True)
        else:
            n_samples = T * N
            F_tok = buf_tok[0].reshape(n_samples, lc_sim.N_TOKENS, lc_sim.TOKEN_DIM)
            F_id = buf_id[0].reshape(n_samples, lc_sim.N_TOKENS, lc_sim.N_IDS_PER_TOKEN)
            F_gf = buf_gf[0].reshape(n_samples, lc_sim.GLOBAL_DIM)
            F_mask = buf_mask[0].reshape(n_samples, lc_sim.N_ACTIONS)
            F_pair = buf_pair[0].reshape(n_samples, lc_sim.PAIR_LEN) if buf_pair is not None else None
            F_act = buf_act[0].reshape(n_samples)
            F_opp = buf_opp[0].reshape(n_samples)
            F_old_logp = buf_logp[0].reshape(n_samples)
            F_ret = ret0.reshape(-1)
            adv_flat = adv0.reshape(-1)
            F_fate = torch.from_numpy(fate_np[0].reshape(n_samples, 12)).to(device, non_blocking=True)
            F_fvalid = torch.from_numpy(fvalid_np[0].reshape(n_samples)).to(device, non_blocking=True)

        adv_flat = (adv_flat - adv_flat.mean()) / (adv_flat.std() + 1e-6)
        mb = min(max(1, minibatch_size), n_samples)

        # Precompute KL anchor_probs ONCE per update
        F_anchor_probs = torch.empty((n_samples, lc_sim.N_ACTIONS), dtype=torch.float32, device=device)
        with torch.inference_mode():
            for s in range(0, n_samples, mb):
                e = min(s + mb, n_samples)
                pf_s = F_pair[s:e] if F_pair is not None else None
                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                    a_logits = anchor_model(F_tok[s:e], F_id[s:e], F_gf[s:e], F_mask[s:e], pair_feats=pf_s)["policy_logits"]
                F_anchor_probs[s:e].copy_(F.softmax(a_logits, dim=-1))

        exec_model.train()
        last_loss = 0.0
        last_kl = 0.0
        for _ep in range(max(1, ppo_epochs)):
            perm = torch.randperm(n_samples, device=device)
            for s in range(0, n_samples, mb):
                idx = perm[s:s + mb]
                opt.zero_grad(set_to_none=True)
                pf_b = F_pair[idx] if F_pair is not None else None
                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                    out = exec_model(F_tok[idx], F_id[idx], F_gf[idx], F_mask[idx], pair_feats=pf_b)
                    cur_log_probs = F.log_softmax(out["policy_logits"], dim=-1)
                    new_logp = cur_log_probs.gather(-1, F_act[idx].unsqueeze(-1)).squeeze(-1)
                    ratio = torch.exp((new_logp - F_old_logp[idx]).clamp(-10.0, 10.0))
                    surr1 = ratio * adv_flat[idx]
                    surr2 = ratio.clamp(1.0 - clip_eps, 1.0 + clip_eps) * adv_flat[idx]
                    loss_pi = -torch.min(surr1, surr2).mean()

                    v_tgt = hl_gauss_targets(F_ret[idx], n_bins=raw_model.n_bins)
                    loss_v = -(v_tgt * F.log_softmax(out["value_logits"], dim=-1)).sum(dim=-1).mean()
                    loss_kl = F.kl_div(cur_log_probs, F_anchor_probs[idx], reduction="batchmean")

                    loss_opp = F.cross_entropy(out["opp_policy_logits"], F_opp[idx])
                    loss_turns = F.mse_loss(out["aux_turns"].squeeze(-1), F_gf[idx, 1])
                    fv = F_fvalid[idx]
                    fv_sum = fv.sum()
                    loss_fate = (
                        ((torch.sigmoid(out["aux_fate"]) - F_fate[idx]) ** 2).mean(dim=-1) * fv
                    ).sum() / fv_sum.clamp(min=1.0)
                    loss_aux = loss_opp + 0.5 * loss_turns + 0.5 * loss_fate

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
                n_games=eval_games, amp_enabled=amp_enabled, amp_dtype=amp_dtype,
            )
            search_wr: float | None = None
            if eval_search_games > 0:
                search_wr = evaluate_vs_search_bot(
                    raw_model, dex, val_teams, device,
                    n_games=eval_search_games, amp_enabled=amp_enabled, amp_dtype=amp_dtype,
                )
            vs_v1: float | None = None
            if sparring_model is not None:
                vs_v1 = evaluate_vs_model(
                    raw_model, sparring_model, dex, val_teams, device,
                    n_games=eval_games, amp_enabled=amp_enabled, amp_dtype=amp_dtype,
                )

            score = (0.5 * wr + 0.5 * search_wr) if search_wr is not None else wr
            recent_scores.append(score)
            if len(recent_scores) > 3:
                recent_scores.pop(0)
            smooth_score = sum(recent_scores) / len(recent_scores)

            cur_lr = _base_lr(opt)
            entry: dict[str, Any] = {
                "upd": upd,
                "games": total_games,
                "loss": round(last_loss, 4),
                "kl": round(last_kl, 4),
                "val_wr": round(wr, 4),
                "score": round(score, 4),
                "lr": cur_lr,
            }
            if search_wr is not None:
                entry["search_wr"] = round(search_wr, 4)
            if vs_v1 is not None:
                entry["vs_v1"] = round(vs_v1, 4)
            history.append(entry)

            extras = []
            if search_wr is not None:
                extras.append(f"search_wr={search_wr*100:.1f}%")
            if vs_v1 is not None:
                extras.append(f"vs_v1={vs_v1*100:.1f}%")
            extra_str = (" " + " ".join(extras)) if extras else ""
            print(
                f"[ppo:{fmt}] upd={upd}/{updates} games={total_games} ({gps:.1f} g/s) "
                f"opp={opp_tag} lr={cur_lr:.2e} loss={last_loss:.3f} kl={last_kl:.4f} "
                f"val_wr={wr*100:.1f}%{extra_str}",
                flush=True,
            )

            best_metric = score if search_wr is not None else wr
            best_prev = float(st_best_score) if "st_best_score" in locals() else best_val_wr
            if best_metric > best_prev:
                st_best_score = best_metric
                if wr > best_val_wr:
                    best_val_wr = wr
                hof_pool.append(copy.deepcopy(raw_model).eval())
                if len(hof_pool) > 4:
                    hof_pool.pop(0)
                save_checkpoint(
                    raw_model,
                    best_path,
                    meta={
                        "format": fmt,
                        "stage": "ppo_best",
                        "arch_version": raw_model.arch_version,
                        "obs_version": raw_model.obs_version,
                        "updates": upd,
                        "games": total_games,
                        "best_val_wr": round(best_val_wr, 4),
                        "search_wr": round(search_wr, 4) if search_wr is not None else None,
                        "vs_v1": round(vs_v1, 4) if vs_v1 is not None else None,
                        "best_score": round(best_metric, 4),
                    },
                )

            if len(recent_scores) >= 3:
                if smooth_score > best_smooth_score + 1e-4:
                    best_smooth_score = smooth_score
                    plateau_strikes = 0
                else:
                    plateau_strikes += 1
                    if plateau_strikes >= max(1, plateau_patience):
                        plateau_strikes = 0
                        if cur_lr > min_lr + 1e-12:
                            target_lr = max(cur_lr * 0.5, min_lr)
                            _set_opt_lr(opt, target_lr)
                            print(f"[ppo:{fmt}] plateau detected -> halved LR to {target_lr:.2e} (floor={min_lr:.2e})", flush=True)
            else:
                best_smooth_score = max(best_smooth_score, smooth_score)

            past_pool.append(copy.deepcopy(raw_model).eval())
            if len(past_pool) > 4:
                past_pool.pop(0)

        do_save = (upd % max(1, save_every) == 0) or (upd == updates)
        if do_save:
            save_checkpoint(
                raw_model,
                save_path,
                meta={
                    "format": fmt,
                    "stage": "ppo",
                    "arch_version": raw_model.arch_version,
                    "obs_version": raw_model.obs_version,
                    "updates": upd,
                    "games": total_games,
                    "best_val_wr": round(best_val_wr, 4),
                },
            )
            _save_train_state(
                state_path, raw_model, anchor_model, opt, past_pool, hof_pool,
                upd, best_val_wr, best_smooth_score, plateau_strikes, total_games, history, opt_choice,
            )

    return save_path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--format", default="gen4lc")
    ap.add_argument("--arch", choices=["v1", "v2"], default="v1")
    ap.add_argument("--optimizer", choices=["adamw", "muon"], default=None)
    ap.add_argument("--n-envs", type=int, default=64)
    ap.add_argument("--rollout-steps", type=int, default=32)
    ap.add_argument("--updates", type=int, default=100)
    ap.add_argument("--ppo-epochs", type=int, default=1)
    ap.add_argument("--minibatch-size", type=int, default=4096)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--min-lr", type=float, default=1.5e-5)
    ap.add_argument("--override-lr", type=float, default=0.0)
    ap.add_argument("--plateau-patience", type=int, default=8)
    ap.add_argument("--gae-lambda", type=float, default=0.80)
    ap.add_argument("--save-every", type=int, default=20)
    ap.add_argument("--eval-every", type=int, default=20)
    ap.add_argument("--eval-games", type=int, default=64)
    ap.add_argument("--eval-search-games", type=int, default=32)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--reset-opt", action="store_true")
    ap.add_argument("--init-ckpt", default="")
    ap.add_argument("--sparring-ckpt", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--team-pool", default="")
    ap.add_argument("--device", default=None)
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--compact", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    use_amp = True if args.amp else (False if args.no_amp else None)
    train_ppo(
        fmt=args.format,
        n_envs=args.n_envs,
        rollout_steps=args.rollout_steps,
        updates=args.updates,
        ppo_epochs=args.ppo_epochs,
        minibatch_size=args.minibatch_size,
        lr=args.lr,
        min_lr=args.min_lr,
        override_lr=args.override_lr,
        plateau_patience=args.plateau_patience,
        gae_lambda=args.gae_lambda,
        save_every=args.save_every,
        eval_every=args.eval_every,
        eval_games=args.eval_games,
        eval_search_games=args.eval_search_games,
        resume=args.resume,
        reset_opt=args.reset_opt,
        init_ckpt=Path(args.init_ckpt) if args.init_ckpt else None,
        sparring_ckpt=Path(args.sparring_ckpt) if args.sparring_ckpt else None,
        out_path=Path(args.out) if args.out else None,
        team_pool=Path(args.team_pool) if args.team_pool else None,
        device_str=args.device,
        use_amp=use_amp,
        use_compile=args.compile,
        compact=args.compact,
        arch=args.arch,
        optimizer_name=args.optimizer,
        seed=args.seed,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
