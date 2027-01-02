#!/usr/bin/env python3
"""
ChangClef / Hog Clanker / Wolfe_Alt6767 / Tactigon PPO Self-Play Trainer for Gen 3-8 LC.

Features:
  * Supports v1 (~7.0M), v2 (~4.0M), and ChangClef-optimal leak-free v3 (~3.99M, 22 tokens,
    7 IDs/token, asymmetric 6x6x8 pair bias, opponent active move heads, opp_type conditioning)
  * Preallocated `PinnedObsStager` (zero per-step pinned memory reallocations!)
  * ChangClef "Vine" copied-battle branching (`--vine-k 4`) with symmetric paired root advantages
  * Midgame/endgame curriculum resets (`--curriculum-prob 0.20`)
  * Zero-mean luck adjustment, masked `aux_fate` final HP, and fixed masked remaining-turns `aux_turns`
  * MuonWithAuxAdam (`--optimizer muon`) with cosine LR schedule (`--lr-schedule cosine`) and no KL drag (`--kl-coef 0.0` for v3)
  * Fixed `best_score` persistence in `.train_state.pt` + 16-slot `past_pool` + 8-slot `hof_pool`
  * Optional `--human-opp-ckpt`, `--sparring-ckpt`, and `--search-opp-prob` (Rust 1-ply Regret-Matching bot)
  * Late-stage SWA weight averaging (`--swa-start-frac 0.75` -> saves `{stem}_swa.pt`)
"""

from __future__ import annotations

import argparse
import copy
import math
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
from training.model import (
    LCTransformerNet,
    atomic_torch_save,
    hl_gauss_targets,
    load_checkpoint,
    obs_shapes,
    save_checkpoint,
)
from training.optim import make_muon_optimizer
from training.teams import load_team_pool, mutate_team
from training.train_imitation import SLOT_ORDER_NP, build_model


def _disable_dropout(model: nn.Module) -> None:
    """Disable dropout during PPO for exact rollout/update policy ratios and fastest SDPA kernels."""
    for m in model.modules():
        if isinstance(m, nn.Dropout):
            m.p = 0.0


class PinnedObsStager:
    """Preallocated pinned host buffers for zero-alloc Rust PyBytes -> GPU non-blocking copies."""

    def __init__(
        self,
        n_envs: int,
        obs_version: int,
        device: torch.device,
        tok_dtype: torch.dtype = torch.float32,
    ):
        self.n_envs = n_envs
        self.obs_version = obs_version
        self.device = device
        self.tok_dtype = tok_dtype
        nt, ni, _pd, pl = obs_shapes(obs_version)
        self.nt = nt
        self.ni = ni
        self.pl = pl
        pin = device.type == "cuda"

        self.h_tok = torch.empty((n_envs, nt, lc_sim.TOKEN_DIM), dtype=torch.float32, pin_memory=pin)
        self.h_id = torch.empty((n_envs, nt, ni), dtype=torch.int32, pin_memory=pin)
        self.h_gf = torch.empty((n_envs, lc_sim.GLOBAL_DIM), dtype=torch.float32, pin_memory=pin)
        self.h_mask = torch.empty((n_envs, lc_sim.N_ACTIONS), dtype=torch.bool, pin_memory=pin)
        self.h_pair = torch.empty((n_envs, pl), dtype=torch.float32, pin_memory=pin) if pl > 0 else None

        self.np_tok = self.h_tok.numpy()
        self.np_id = self.h_id.numpy()
        self.np_gf = self.h_gf.numpy()
        self.np_mask = self.h_mask.numpy()
        self.np_pair = self.h_pair.numpy() if self.h_pair is not None else None

        if device.type == "cuda":
            self.d_tok = torch.empty((n_envs, nt, lc_sim.TOKEN_DIM), dtype=tok_dtype, device=device)
            self.d_id = torch.empty((n_envs, nt, ni), dtype=torch.int32, device=device)
            self.d_gf = torch.empty((n_envs, lc_sim.GLOBAL_DIM), dtype=torch.float32, device=device)
            self.d_mask = torch.empty((n_envs, lc_sim.N_ACTIONS), dtype=torch.bool, device=device)
            self.d_pair = torch.empty((n_envs, pl), dtype=tok_dtype, device=device) if pl > 0 else None
        else:
            self.d_tok = None
            self.d_id = None
            self.d_gf = None
            self.d_mask = None
            self.d_pair = None

    def stage(
        self, raw: tuple[bytes, bytes, bytes, bytes, bytes]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        b_tok, b_id, b_gf, b_mask, b_pair = raw
        np.copyto(self.np_tok, np.frombuffer(b_tok, dtype=np.float32).reshape(self.n_envs, self.nt, lc_sim.TOKEN_DIM))
        np.copyto(self.np_id, np.frombuffer(b_id, dtype=np.int32).reshape(self.n_envs, self.nt, self.ni))
        np.copyto(self.np_gf, np.frombuffer(b_gf, dtype=np.float32).reshape(self.n_envs, lc_sim.GLOBAL_DIM))
        np.copyto(self.np_mask, np.frombuffer(b_mask, dtype=np.bool_).reshape(self.n_envs, lc_sim.N_ACTIONS))
        if self.np_pair is not None and len(b_pair) > 0:
            np.copyto(self.np_pair, np.frombuffer(b_pair, dtype=np.float32).reshape(self.n_envs, self.pl))

        if self.device.type == "cuda":
            assert self.d_tok is not None and self.d_id is not None and self.d_gf is not None and self.d_mask is not None
            self.d_tok.copy_(self.h_tok, non_blocking=True)
            self.d_id.copy_(self.h_id, non_blocking=True)
            self.d_gf.copy_(self.h_gf, non_blocking=True)
            self.d_mask.copy_(self.h_mask, non_blocking=True)
            if self.d_pair is not None and self.h_pair is not None:
                self.d_pair.copy_(self.h_pair, non_blocking=True)
            return self.d_tok, self.d_id, self.d_gf, self.d_mask, self.d_pair

        return (
            self.h_tok.to(dtype=self.tok_dtype),
            self.h_id,
            self.h_gf,
            self.h_mask,
            self.h_pair.to(dtype=self.tok_dtype) if self.h_pair is not None else None,
        )


def bytes_ex_to_tensors(
    raw: tuple[bytes, bytes, bytes, bytes, bytes],
    n_envs: int,
    device: torch.device,
    tok_dtype: torch.dtype = torch.float32,
    need_pair: bool = False,
    obs_version: int = 2,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Convert contiguous Rust PyBytes 5-tuple buffers to GPU/CPU tensors (used in eval helpers)."""
    b_tok, b_id, b_gf, b_mask, b_pair = raw
    nt, ni, _pd, pl = obs_shapes(obs_version if (need_pair or obs_version >= 3) else 1)
    t_tok = torch.from_numpy(
        np.frombuffer(b_tok, dtype=np.float32).reshape(n_envs, nt, lc_sim.TOKEN_DIM).copy()
    )
    t_id = torch.from_numpy(
        np.frombuffer(b_id, dtype=np.int32).reshape(n_envs, nt, ni).copy()
    )
    t_gf = torch.from_numpy(
        np.frombuffer(b_gf, dtype=np.float32).reshape(n_envs, lc_sim.GLOBAL_DIM).copy()
    )
    t_mask = torch.from_numpy(
        np.frombuffer(b_mask, dtype=np.bool_).reshape(n_envs, lc_sim.N_ACTIONS).copy()
    )
    t_pair: torch.Tensor | None = None
    if need_pair and pl > 0 and len(b_pair) > 0:
        t_pair = torch.from_numpy(
            np.frombuffer(b_pair, dtype=np.float32).reshape(n_envs, pl).copy()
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


def _sample_actions(logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fast Categorical sampling without validate_args host/device syncs. Returns (acts, chosen_logp, logp_all)."""
    logp_all = F.log_softmax(logits.float(), dim=-1)
    probs = logp_all.exp()
    acts = torch.multinomial(probs, 1).squeeze(-1)
    chosen_logp = logp_all.gather(-1, acts.unsqueeze(-1)).squeeze(-1)
    return acts, chosen_logp, logp_all


def _run_eval_loop(
    model: nn.Module,
    dex: lc_sim.Dex,
    val_teams: list[list[dict[str, Any]]],
    device: torch.device,
    opp_fn,
    n_games: int = 64,
    seed: int = 999,
    opp_type: int = 0,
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
                env.observe_bytes_ex(side=0, hidden=True, obs_version=obs_v, opp_type=opp_type),
                n_envs,
                device,
                need_pair=(obs_v >= 2),
                obs_version=obs_v,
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
        n_games=n_games, seed=seed, opp_type=1, amp_enabled=amp_enabled, amp_dtype=amp_dtype,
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
        n_games=n_games, seed=seed, opp_type=3, amp_enabled=amp_enabled, amp_dtype=amp_dtype,
    )


def evaluate_vs_model(
    model: nn.Module,
    opp_model: nn.Module,
    dex: lc_sim.Dex,
    val_teams: list[list[dict[str, Any]]],
    device: torch.device,
    n_games: int = 64,
    seed: int = 2027,
    opp_type: int = 1,
    amp_enabled: bool = False,
    amp_dtype: torch.dtype = torch.float32,
) -> float:
    """Head-to-head eval supporting mixed architectures (e.g. v3 side 0 vs frozen v2/v1/human side 1)."""
    o_obs_v = getattr(opp_model, "obs_version", 1)
    opp_model.eval()

    def _opp_fn(env: lc_sim.VecSelfPlayEnv, _step: int) -> list[int]:
        n_envs = max(2, n_games)
        tok1, id1, gf1, m1, pf1 = bytes_ex_to_tensors(
            env.observe_bytes_ex(side=1, hidden=True, obs_version=o_obs_v, opp_type=0),
            n_envs, device, need_pair=(o_obs_v >= 2), obs_version=o_obs_v,
        )
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
            logits1 = opp_model(tok1, id1, gf1, m1, pair_feats=pf1)["policy_logits"]
        return logits1.argmax(dim=-1).cpu().tolist()

    return _run_eval_loop(
        model, dex, val_teams, device, opp_fn=_opp_fn,
        n_games=n_games, seed=seed, opp_type=opp_type, amp_enabled=amp_enabled, amp_dtype=amp_dtype,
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
    """Compute zero-mean luck-adjusted GAE advantages and [0, 1] value targets for a single side [T, N]."""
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


def _cosine_lr(upd: int, total_updates: int, base_lr: float, min_lr: float, warmup: int) -> float:
    if upd <= warmup and warmup > 0:
        frac = float(upd) / float(max(warmup, 1))
        return base_lr * (0.25 + 0.75 * frac)
    prog = float(upd - warmup) / float(max(total_updates - warmup, 1))
    prog = min(max(prog, 0.0), 1.0)
    return min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * prog))


def _prune_pool(pool: list[LCTransformerNet], cap: int) -> None:
    """Keep early, mid, and recent snapshots (strided drop) so the league stays diverse."""
    while len(pool) > cap:
        # Remove index 1..cap-2 evenly rather than always dropping the oldest anchor
        drop_i = 1 if cap >= 4 else 0
        pool.pop(drop_i)


def _update_swa(
    swa_state: dict[str, torch.Tensor] | None,
    swa_count: int,
    model: nn.Module,
) -> tuple[dict[str, torch.Tensor], int]:
    src = model.state_dict()
    if swa_state is None or swa_count <= 0:
        return {k: v.detach().cpu().clone() for k, v in src.items()}, 1
    new_count = swa_count + 1
    inv = 1.0 / float(new_count)
    for k, v in src.items():
        if v.is_floating_point():
            buf = swa_state[k].float()
            buf.mul_(float(swa_count) * inv).add_(v.detach().cpu().float(), alpha=inv)
            swa_state[k] = buf.to(dtype=v.dtype)
        else:
            swa_state[k] = v.detach().cpu().clone()
    return swa_state, new_count


def _save_train_state(
    state_path: Path,
    model: LCTransformerNet,
    anchor_model: LCTransformerNet | None,
    opt: torch.optim.Optimizer,
    past_pool: list[LCTransformerNet],
    hof_pool: list[LCTransformerNet],
    upd: int,
    best_val_wr: float,
    best_score: float,
    best_smooth_score: float,
    plateau_strikes: int,
    total_games: int,
    history: list[dict[str, Any]],
    optimizer_name: str,
    swa_state: dict[str, torch.Tensor] | None = None,
    swa_count: int = 0,
) -> None:
    atomic_torch_save(
        {
            "cfg": model.cfg,
            "model_state": _cpu_state_dict(model),
            "anchor_state": _cpu_state_dict(anchor_model) if anchor_model is not None else None,
            "opt_state": opt.state_dict(),
            "optimizer_name": optimizer_name,
            "past_pool": [_cpu_state_dict(m) for m in past_pool],
            "hof_pool": [_cpu_state_dict(m) for m in hof_pool],
            "upd": upd,
            "best_val_wr": best_val_wr,
            "best_score": best_score,
            "best_smooth_score": best_smooth_score,
            "plateau_strikes": plateau_strikes,
            "total_games": total_games,
            "history": history,
            "swa_state": swa_state,
            "swa_count": swa_count,
        },
        state_path,
    )


def _backfill_terminal_targets(
    step_final_hps: np.ndarray,
    dones_np: np.ndarray,
    pre_actives: np.ndarray,
    obs_v: int,
    is_self: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Backfill exact terminal HP fractions [2, T, N, 12], remaining turns / 50 [2, T, N], and validity mask [2, T, N]."""
    T, N = dones_np.shape
    fate = np.zeros((2, T, N, 12), dtype=np.float32)
    rem_turns = np.zeros((2, T, N), dtype=np.float32)
    fvalid = np.zeros((2, T, N), dtype=np.float32)
    cur_hp = np.zeros((N, 12), dtype=np.float32)
    steps_to_end = np.zeros(N, dtype=np.float32)
    has_term = np.zeros(N, dtype=np.float32)

    for t in range(T - 1, -1, -1):
        done_mask = dones_np[t] > 0.5
        if np.any(done_mask):
            cur_hp[done_mask] = step_final_hps[t, done_mask]
            steps_to_end[done_mask] = 1.0
            has_term[done_mask] = 1.0
        non_done_active = (~done_mask) & (has_term > 0.5)
        if np.any(non_done_active):
            steps_to_end[non_done_active] += 1.0
        fvalid[0, t] = has_term
        rt = np.minimum(steps_to_end / 50.0, 2.0) * has_term
        rem_turns[0, t] = rt
        if is_self:
            fvalid[1, t] = has_term
            rem_turns[1, t] = rt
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
    return fate, rem_turns, fvalid


def train_ppo(
    fmt: str = "gen4lc",
    n_envs: int = 2048,
    rollout_steps: int = 32,
    updates: int = 100,
    ppo_epochs: int = 1,
    minibatch_size: int = 4096,
    lr: float = 1.5e-4,
    min_lr: float = 3.0e-5,
    override_lr: float = 0.0,
    lr_schedule: str | None = None,
    plateau_patience: int = 8,
    gamma: float = 0.99,
    gae_lambda: float = 0.80,
    clip_eps: float = 0.2,
    kl_coef: float | None = None,
    luck_coef: float = 0.25,
    aux_coef: float = 0.30,
    vine_k: int | None = None,
    curriculum_prob: float | None = None,
    search_opp_prob: float | None = None,
    swa_start_frac: float | None = None,
    save_every: int = 20,
    eval_every: int = 20,
    eval_games: int = 64,
    eval_search_games: int = 32,
    resume: bool = False,
    reset_opt: bool = False,
    init_ckpt: Path | None = None,
    sparring_ckpt: Path | None = None,
    human_opp_ckpt: Path | None = None,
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
    swa_path = save_path.with_name(f"{save_path.stem}_swa{save_path.suffix}")
    state_path = save_path.with_name(f"{save_path.name}.train_state.pt")

    start_upd = 1
    best_val_wr = -1.0
    best_score = -1.0
    best_smooth_score = -1.0
    plateau_strikes = 0
    total_games = 0
    history: list[dict[str, Any]] = []
    swa_state: dict[str, torch.Tensor] | None = None
    swa_count = 0
    opt_choice = optimizer_name or ("muon" if arch in ("v2", "v3") else "adamw")

    if resume and state_path.exists():
        st = torch.load(state_path, map_location=device, weights_only=False)
        raw_model = LCTransformerNet(**st["cfg"]).to(device)
        raw_model.load_state_dict(st["model_state"])
        _disable_dropout(raw_model)

        saved_anchor = st.get("anchor_state")
        if saved_anchor is not None:
            anchor_model: LCTransformerNet | None = LCTransformerNet(**st["cfg"]).to(device)
            anchor_model.load_state_dict(saved_anchor)
            _disable_dropout(anchor_model)
            anchor_model.eval()
            for p in anchor_model.parameters():
                p.requires_grad_(False)
        else:
            anchor_model = None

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
        best_score = float(st.get("best_score", best_val_wr))
        best_smooth_score = float(st.get("best_smooth_score", best_score))
        plateau_strikes = int(st.get("plateau_strikes", 0))
        total_games = int(st.get("total_games", 0))
        history = list(st.get("history", []))
        swa_state = st.get("swa_state")
        swa_count = int(st.get("swa_count", 0))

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
            f"best_val_wr={max(best_val_wr, 0)*100:.1f}%, best_score={max(best_score, 0)*100:.1f}%, "
            f"n_envs={n_envs}, lr={_base_lr(opt):.2e}, gae_lambda={gae_lambda}, amp={amp_dtype if amp_enabled else 'off'})",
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
        anchor_model = None
        opt_choice = optimizer_name or ("muon" if raw_model.arch_version in (2, 3) else "adamw")
        opt = _make_optimizer(raw_model, lr=lr, optimizer_name=opt_choice, device=device)
        past_pool = [copy.deepcopy(raw_model).eval()]
        hof_pool = [copy.deepcopy(raw_model).eval()]

    # Apply architecture-smart defaults (ChangClef v3 vs legacy v1/v2)
    is_v3 = raw_model.arch_version >= 3
    eff_lr_sched = lr_schedule or ("cosine" if is_v3 else "plateau")
    eff_kl_coef = (0.0 if is_v3 else 0.04) if kl_coef is None else float(kl_coef)
    eff_vine_k = (4 if is_v3 else 1) if vine_k is None else max(1, int(vine_k))
    eff_curr_prob = (0.20 if is_v3 else 0.0) if curriculum_prob is None else float(curriculum_prob)
    eff_search_opp_prob = (0.05 if is_v3 else 0.0) if search_opp_prob is None else float(search_opp_prob)
    eff_swa_start = (0.75 if is_v3 else 0.0) if swa_start_frac is None else float(swa_start_frac)
    if eff_kl_coef > 0.0 and anchor_model is None:
        anchor_model = copy.deepcopy(raw_model).eval()
        for p in anchor_model.parameters():
            p.requires_grad_(False)
    past_cap = 16 if is_v3 else 4
    hof_cap = 8 if is_v3 else 4
    warmup_upds = min(20, max(1, updates // 20)) if eff_lr_sched == "cosine" else 0
    base_lr_sched = override_lr if override_lr > 0.0 else lr

    # Optional frozen sparring partner (e.g. v2 or v1 checkpoint)
    sparring_model: LCTransformerNet | None = None
    sparring_obs_v = 1
    sparring_label = "vs_ref"
    if sparring_ckpt is not None and Path(sparring_ckpt).exists():
        sparring_model, sp_meta = load_checkpoint(Path(sparring_ckpt), device=device)
        _disable_dropout(sparring_model)
        sparring_model.eval()
        for p in sparring_model.parameters():
            p.requires_grad_(False)
        sparring_obs_v = sparring_model.obs_version
        sparring_label = "vs_v1" if sparring_model.arch_version == 1 else f"vs_v{sparring_model.arch_version}"
        print(
            f"[ppo:{fmt}] loaded sparring partner {sparring_ckpt} "
            f"(arch=v{sparring_model.arch_version}, obs_v{sparring_obs_v}, best_val_wr={sp_meta.get('best_val_wr', 'n/a')})",
            flush=True,
        )

    # Optional frozen Human Tournament Opponent Model (ChangClef late-stage opponent-copy practice)
    human_opp_model: LCTransformerNet | None = None
    human_obs_v = 3
    if human_opp_ckpt is not None and Path(human_opp_ckpt).exists():
        human_opp_model, h_meta = load_checkpoint(Path(human_opp_ckpt), device=device)
        _disable_dropout(human_opp_model)
        human_opp_model.eval()
        for p in human_opp_model.parameters():
            p.requires_grad_(False)
        human_obs_v = human_opp_model.obs_version
        print(
            f"[ppo:{fmt}] loaded human opp model {human_opp_ckpt} "
            f"(obs_v{human_obs_v}, top1={h_meta.get('top1_acc', 'n/a')})",
            flush=True,
        )

    if start_upd > updates:
        print(f"[ppo:{fmt}] already completed {start_upd - 1}/{updates} updates.", flush=True)
        return save_path

    obs_v = raw_model.obs_version
    nt, ni, _pd, pl = obs_shapes(obs_v)
    need_pair = pl > 0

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

    env = lc_sim.VecSelfPlayEnv(dex, augmented_pool, n_envs=n_envs, seed=seed, curriculum_prob=eff_curr_prob)
    session_start = time.perf_counter()
    session_games = 0

    T = rollout_steps
    N = n_envs
    use_vine_capable = eff_vine_k > 1 and N >= eff_vine_k and N % eff_vine_k == 0

    # Preallocated pinned host stagers keyed by obs_version
    stager0 = PinnedObsStager(N, obs_v, device, tok_dtype=tok_buf_dtype)
    stagers1: dict[int, PinnedObsStager] = {obs_v: PinnedObsStager(N, obs_v, device, tok_dtype=tok_buf_dtype)}
    for ov in {sparring_obs_v if sparring_model is not None else obs_v, human_obs_v if human_opp_model is not None else obs_v}:
        if ov not in stagers1:
            stagers1[ov] = PinnedObsStager(N, ov, device, tok_dtype=tok_buf_dtype)

    # Preallocated contiguous GPU rollout buffers
    buf_tok = torch.empty((2, T, N, nt, lc_sim.TOKEN_DIM), dtype=tok_buf_dtype, device=device)
    buf_id = torch.empty((2, T, N, nt, ni), dtype=torch.int32, device=device)
    buf_gf = torch.empty((2, T, N, lc_sim.GLOBAL_DIM), dtype=torch.float32, device=device)
    buf_mask = torch.empty((2, T, N, lc_sim.N_ACTIONS), dtype=torch.bool, device=device)
    buf_pair = (
        torch.empty((2, T, N, pl), dtype=tok_buf_dtype, device=device)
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

    # Host arrays for exact terminal aux_fate & remaining-turns backfill
    step_final_hps = np.zeros((T, N, 12), dtype=np.float32)
    step_dones_np = np.zeros((T, N), dtype=np.float32)
    step_pre_act = np.zeros((T, N, 2), dtype=np.int64)

    recent_scores: list[float] = [float(h.get("score", h.get("val_wr", 0.0))) for h in history[-3:]]
    print(
        f"[ppo:{fmt}] config: sched={eff_lr_sched} kl={eff_kl_coef} vine_k={eff_vine_k if use_vine_capable else 1} "
        f"curr={eff_curr_prob:.2f} search_opp={eff_search_opp_prob:.2f} swa_start={eff_swa_start:.2f} "
        f"pools=({past_cap},{hof_cap})",
        flush=True,
    )

    for upd in range(start_upd, updates + 1):
        if eff_lr_sched == "cosine" and override_lr <= 0.0:
            new_lr = _cosine_lr(upd, updates, base_lr_sched, min_lr, warmup_upds)
            _set_opt_lr(opt, new_lr)

        # Sample opponent with explicit ChangClef opp_type tag:
        # 0=self/Nash, 1=past/HoF/sparring, 2=human, 3=search
        r_opp = rng.random()
        opp_obs_v = obs_v
        opp_type0 = 0
        opp_type1 = 0
        opp_model: nn.Module | None = None
        is_search_opp = False

        p_search = eff_search_opp_prob
        p_human = 0.10 if human_opp_model is not None else 0.0
        p_spar = 0.08 if sparring_model is not None else 0.0
        p_hof = 0.12
        p_past = 0.20
        acc = p_search
        if p_search > 0.0 and r_opp < acc:
            is_search_opp = True
            opp_tag = "search"
            opp_type0 = 3
        elif p_human > 0.0 and r_opp < (acc := acc + p_human):
            opp_model = human_opp_model
            opp_tag = "human"
            opp_obs_v = human_obs_v
            opp_type0 = 2
        elif p_spar > 0.0 and r_opp < (acc := acc + p_spar):
            opp_model = sparring_model
            opp_tag = "sparring"
            opp_obs_v = sparring_obs_v
            opp_type0 = 1
        elif r_opp < (acc := acc + p_hof):
            opp_model = rng.choice(hof_pool)
            opp_tag = "hof"
            opp_type0 = 1
        elif r_opp < (acc := acc + p_past):
            opp_model = rng.choice(past_pool)
            opp_tag = "past"
            opp_type0 = 1
        else:
            opp_model = exec_model
            opp_tag = "self"
            opp_type0 = 0
            opp_type1 = 0

        is_self = opp_tag == "self"
        use_vine_now = is_self and use_vine_capable
        if use_vine_now:
            env.vine_fork(eff_vine_k)

        exec_model.eval()
        raw0_ex, raw1_ex = env.observe_both_bytes_ex(
            hidden=True, obs_v0=obs_v, obs_v1=opp_obs_v, opp_type0=opp_type0, opp_type1=opp_type1
        )
        cur_tok0, cur_id0, cur_gf0, cur_m0, cur_p0 = stager0.stage(raw0_ex)
        cur_tok1, cur_id1, cur_gf1, cur_m1, cur_p1 = stagers1[opp_obs_v].stage(raw1_ex)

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
                    cat_p = (
                        torch.cat([cur_p0, cur_p1], dim=0)
                        if (need_pair and cur_p0 is not None and cur_p1 is not None)
                        else None
                    )
                    with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                        out_both = exec_model(cat_tok, cat_id, cat_gf, cat_m, pair_feats=cat_p)
                    acts_both, logps_both, logp_all_both = _sample_actions(out_both["policy_logits"])
                    vals_both = out_both["value"]
                    a0, a1 = acts_both[:N], acts_both[N:]
                    lp0, lp1 = logps_both[:N], logps_both[N:]

                    # Symmetric Vine paired branching at t=0:
                    # First half of groups hold side 1's action fixed while side 0 branches K ways;
                    # Second half hold side 0's action fixed while side 1 branches K ways.
                    if use_vine_now and t == 0:
                        K = eff_vine_k
                        G = N // K
                        half_g = G // 2
                        half_n = half_g * K
                        if half_g > 0:
                            a1_g = a1[:half_n].view(half_g, K)
                            a1_shared = a1_g[:, :1].expand(half_g, K).reshape(half_n)
                            a1 = a1.clone()
                            a1[:half_n] = a1_shared
                            lp1 = lp1.clone()
                            lp1[:half_n] = logp_all_both[N : N + half_n].gather(-1, a1_shared.unsqueeze(-1)).squeeze(-1)

                        rem_g = G - half_g
                        if rem_g > 0:
                            a0_g = a0[half_n:].view(rem_g, K)
                            a0_shared = a0_g[:, :1].expand(rem_g, K).reshape(rem_g * K)
                            a0 = a0.clone()
                            a0[half_n:] = a0_shared
                            lp0 = lp0.clone()
                            lp0[half_n:] = logp_all_both[half_n:N].gather(-1, a0_shared.unsqueeze(-1)).squeeze(-1)

                    buf_logp[0, t].copy_(lp0)
                    buf_logp[1, t].copy_(lp1)
                    buf_val[0, t].copy_(vals_both[:N])
                    buf_val[1, t].copy_(vals_both[N:])
                    buf_act[1, t].copy_(a1)
                    buf_opp[1, t].copy_(a0)
                    a0_list = a0.cpu().tolist()
                    a1_list = a1.cpu().tolist()
                elif is_search_opp:
                    with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                        out0 = exec_model(cur_tok0, cur_id0, cur_gf0, cur_m0, pair_feats=cur_p0)
                    a0, logp0, _ = _sample_actions(out0["policy_logits"])
                    buf_logp[0, t].copy_(logp0)
                    buf_val[0, t].copy_(out0["value"])
                    a1_list = env.search_actions(1, seed=seed + upd * 1009 + t)
                    a1_np = (
                        np.frombuffer(a1_list, dtype=np.uint8)
                        if isinstance(a1_list, (bytes, bytearray))
                        else np.asarray(a1_list, dtype=np.uint8)
                    )
                    a1 = torch.from_numpy(a1_np.copy()).to(device=device, dtype=torch.long)
                    a0_list = a0.cpu().tolist()
                else:
                    assert opp_model is not None
                    with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                        out0 = exec_model(cur_tok0, cur_id0, cur_gf0, cur_m0, pair_feats=cur_p0)
                        out1 = opp_model(cur_tok1, cur_id1, cur_gf1, cur_m1, pair_feats=cur_p1)
                    a0, logp0, _ = _sample_actions(out0["policy_logits"])
                    a1, _, _ = _sample_actions(out1["policy_logits"])
                    buf_logp[0, t].copy_(logp0)
                    buf_val[0, t].copy_(out0["value"])
                    a0_list = a0.cpu().tolist()
                    a1_list = a1.cpu().tolist()

                buf_act[0, t].copy_(a0)
                buf_opp[0, t].copy_(a1)

                rewards, lucks, dones, fin_now, b_fhps, b_pact, next_raw0, next_raw1 = env.step_and_observe_both_ex_bytes(
                    a0_list, a1_list,
                    auto_reset=True, hidden=True,
                    obs_v0=obs_v, obs_v1=opp_obs_v,
                    opp_type0=opp_type0, opp_type1=opp_type1,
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

                cur_tok0, cur_id0, cur_gf0, cur_m0, cur_p0 = stager0.stage(next_raw0)
                cur_tok1, cur_id1, cur_gf1, cur_m1, cur_p1 = stagers1[opp_obs_v].stage(next_raw1)

            if is_self:
                cat_p_last = (
                    torch.cat([cur_p0, cur_p1], dim=0)
                    if (need_pair and cur_p0 is not None and cur_p1 is not None)
                    else None
                )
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

        # Zero-mean luck-adjusted GAE separately per side
        adv0, ret0 = _compute_gae(buf_val[0], buf_rew, buf_luck, buf_done, last_v0, gamma, gae_lambda, luck_coef)
        fate_np, rem_np, fvalid_np = _backfill_terminal_targets(step_final_hps, step_dones_np, step_pre_act, obs_v, is_self)

        if is_self:
            adv1, ret1 = _compute_gae(buf_val[1], -buf_rew, -buf_luck, buf_done, last_v1, gamma, gae_lambda, luck_coef)
            if use_vine_now:
                K = eff_vine_k
                G = N // K
                half_n = (G // 2) * K
                if half_n > 0:
                    r0_g = (2.0 * ret0[0, :half_n] - 1.0).view(G // 2, K)
                    vine_adv0 = (r0_g - r0_g.mean(dim=1, keepdim=True)).reshape(half_n)
                    adv0[0, :half_n] = 0.5 * adv0[0, :half_n] + 0.5 * vine_adv0
                if N - half_n > 0:
                    rem_g = G - (G // 2)
                    r1_g = (2.0 * ret1[0, half_n:] - 1.0).view(rem_g, K)
                    vine_adv1 = (r1_g - r1_g.mean(dim=1, keepdim=True)).reshape(N - half_n)
                    adv1[0, half_n:] = 0.5 * adv1[0, half_n:] + 0.5 * vine_adv1

            n_samples = 2 * T * N
            F_tok = buf_tok.reshape(n_samples, nt, lc_sim.TOKEN_DIM)
            F_id = buf_id.reshape(n_samples, nt, ni)
            F_gf = buf_gf.reshape(n_samples, lc_sim.GLOBAL_DIM)
            F_mask = buf_mask.reshape(n_samples, lc_sim.N_ACTIONS)
            F_pair = buf_pair.reshape(n_samples, pl) if buf_pair is not None else None
            F_act = buf_act.reshape(n_samples)
            F_opp = buf_opp.reshape(n_samples)
            F_old_logp = buf_logp.reshape(n_samples)
            F_ret = torch.cat([ret0.reshape(-1), ret1.reshape(-1)], dim=0)
            adv_flat = torch.cat([adv0.reshape(-1), adv1.reshape(-1)], dim=0)
            F_fate = torch.from_numpy(fate_np.reshape(n_samples, 12)).to(device, non_blocking=True)
            F_rem = torch.from_numpy(rem_np.reshape(n_samples)).to(device, non_blocking=True)
            F_fvalid = torch.from_numpy(fvalid_np.reshape(n_samples)).to(device, non_blocking=True)
        else:
            n_samples = T * N
            F_tok = buf_tok[0].reshape(n_samples, nt, lc_sim.TOKEN_DIM)
            F_id = buf_id[0].reshape(n_samples, nt, ni)
            F_gf = buf_gf[0].reshape(n_samples, lc_sim.GLOBAL_DIM)
            F_mask = buf_mask[0].reshape(n_samples, lc_sim.N_ACTIONS)
            F_pair = buf_pair[0].reshape(n_samples, pl) if buf_pair is not None else None
            F_act = buf_act[0].reshape(n_samples)
            F_opp = buf_opp[0].reshape(n_samples)
            F_old_logp = buf_logp[0].reshape(n_samples)
            F_ret = ret0.reshape(-1)
            adv_flat = adv0.reshape(-1)
            F_fate = torch.from_numpy(fate_np[0].reshape(n_samples, 12)).to(device, non_blocking=True)
            F_rem = torch.from_numpy(rem_np[0].reshape(n_samples)).to(device, non_blocking=True)
            F_fvalid = torch.from_numpy(fvalid_np[0].reshape(n_samples)).to(device, non_blocking=True)

        adv_flat = (adv_flat - adv_flat.mean()) / (adv_flat.std() + 1e-6)
        mb = min(max(1, minibatch_size), n_samples)

        use_kl = eff_kl_coef > 0.0 and anchor_model is not None
        F_anchor_probs: torch.Tensor | None = None
        if use_kl:
            assert anchor_model is not None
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
                    if use_kl and F_anchor_probs is not None:
                        loss_kl = F.kl_div(cur_log_probs, F_anchor_probs[idx], reduction="batchmean")
                    else:
                        # Log approximate policy shift (mean |log_ratio|) when anchor KL drag is disabled
                        loss_kl = (new_logp - F_old_logp[idx]).abs().mean().detach()

                    loss_opp = F.cross_entropy(out["opp_policy_logits"], F_opp[idx])
                    fv = F_fvalid[idx]
                    fv_sum = fv.sum()
                    # Fixed: predict masked REMAINING turns (not current turn already in input!)
                    loss_turns = (((out["aux_turns"].squeeze(-1) - F_rem[idx]) ** 2) * fv).sum() / fv_sum.clamp(min=1.0)
                    loss_fate = (
                        ((torch.sigmoid(out["aux_fate"]) - F_fate[idx]) ** 2).mean(dim=-1) * fv
                    ).sum() / fv_sum.clamp(min=1.0)
                    loss_aux = loss_opp + 0.5 * loss_turns + 0.5 * loss_fate

                    ent = -(cur_log_probs.exp() * cur_log_probs.clamp(min=-100.0)).sum(dim=-1).mean()
                    loss = loss_pi + 0.5 * loss_v + aux_coef * loss_aux - 0.01 * ent
                    if use_kl:
                        loss = loss + eff_kl_coef * loss_kl

                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()

                last_loss = float(loss.item())
                last_kl = float(loss_kl.item())

        if use_kl and anchor_model is not None:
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
            vs_ref: float | None = None
            if sparring_model is not None:
                vs_ref = evaluate_vs_model(
                    raw_model, sparring_model, dex, val_teams, device,
                    n_games=eval_games, opp_type=1, amp_enabled=amp_enabled, amp_dtype=amp_dtype,
                )
            vs_human: float | None = None
            if human_opp_model is not None:
                vs_human = evaluate_vs_model(
                    raw_model, human_opp_model, dex, val_teams, device,
                    n_games=eval_games, opp_type=2, amp_enabled=amp_enabled, amp_dtype=amp_dtype,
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
            if vs_ref is not None:
                entry[sparring_label] = round(vs_ref, 4)
            if vs_human is not None:
                entry["vs_human"] = round(vs_human, 4)
            history.append(entry)

            extras = []
            if search_wr is not None:
                extras.append(f"search_wr={search_wr*100:.1f}%")
            if vs_ref is not None:
                extras.append(f"{sparring_label}={vs_ref*100:.1f}%")
            if vs_human is not None:
                extras.append(f"vs_human={vs_human*100:.1f}%")
            extra_str = (" " + " ".join(extras)) if extras else ""
            print(
                f"[ppo:{fmt}] upd={upd}/{updates} games={total_games} ({gps:.1f} g/s) "
                f"opp={opp_tag} lr={cur_lr:.2e} loss={last_loss:.3f} shift={last_kl:.4f} "
                f"val_wr={wr*100:.1f}%{extra_str}",
                flush=True,
            )

            best_metric = score if search_wr is not None else wr
            if wr > best_val_wr:
                best_val_wr = wr
            if best_metric > best_score:
                best_score = best_metric
                hof_pool.append(copy.deepcopy(raw_model).eval())
                _prune_pool(hof_pool, hof_cap)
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
                        sparring_label: round(vs_ref, 4) if vs_ref is not None else None,
                        "vs_human": round(vs_human, 4) if vs_human is not None else None,
                        "best_score": round(best_score, 4),
                    },
                )
            elif upd % 100 == 0:
                # Keep periodic milestone snapshots in HoF even without noisy eval spikes
                hof_pool.append(copy.deepcopy(raw_model).eval())
                _prune_pool(hof_pool, hof_cap)

            if eff_lr_sched == "plateau":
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
            else:
                best_smooth_score = max(best_smooth_score, smooth_score)

            past_pool.append(copy.deepcopy(raw_model).eval())
            _prune_pool(past_pool, past_cap)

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
                    "best_score": round(best_score, 4),
                },
            )
            if eff_swa_start > 0.0 and upd >= max(1, int(updates * eff_swa_start)):
                swa_state, swa_count = _update_swa(swa_state, swa_count, raw_model)
                atomic_torch_save(
                    {
                        "cfg": raw_model.cfg,
                        "state_dict": swa_state,
                        "meta": {
                            "format": fmt,
                            "stage": "ppo_swa",
                            "arch_version": raw_model.arch_version,
                            "obs_version": raw_model.obs_version,
                            "updates": upd,
                            "games": total_games,
                            "swa_count": swa_count,
                        },
                    },
                    swa_path,
                )
            _save_train_state(
                state_path, raw_model, anchor_model, opt, past_pool, hof_pool,
                upd, best_val_wr, best_score, best_smooth_score, plateau_strikes,
                total_games, history, opt_choice, swa_state=swa_state, swa_count=swa_count,
            )

    return save_path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--format", default="gen4lc")
    ap.add_argument("--arch", choices=["v1", "v2", "v3"], default="v3")
    ap.add_argument("--optimizer", choices=["adamw", "muon"], default=None)
    ap.add_argument("--n-envs", type=int, default=2048)
    ap.add_argument("--rollout-steps", type=int, default=32)
    ap.add_argument("--updates", type=int, default=4000)
    ap.add_argument("--ppo-epochs", type=int, default=1)
    ap.add_argument("--minibatch-size", type=int, default=4096)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--min-lr", type=float, default=3e-5)
    ap.add_argument("--override-lr", type=float, default=0.0)
    ap.add_argument("--lr-schedule", choices=["cosine", "plateau"], default=None)
    ap.add_argument("--plateau-patience", type=int, default=8)
    ap.add_argument("--gae-lambda", type=float, default=0.80)
    ap.add_argument("--kl-coef", type=float, default=None)
    ap.add_argument("--vine-k", type=int, default=None)
    ap.add_argument("--curriculum-prob", type=float, default=None)
    ap.add_argument("--search-opp-prob", type=float, default=None)
    ap.add_argument("--swa-start-frac", type=float, default=None)
    ap.add_argument("--save-every", type=int, default=20)
    ap.add_argument("--eval-every", type=int, default=20)
    ap.add_argument("--eval-games", type=int, default=64)
    ap.add_argument("--eval-search-games", type=int, default=32)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--reset-opt", action="store_true")
    ap.add_argument("--init-ckpt", default="")
    ap.add_argument("--sparring-ckpt", default="")
    ap.add_argument("--human-opp-ckpt", default="")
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
        lr_schedule=args.lr_schedule,
        plateau_patience=args.plateau_patience,
        gae_lambda=args.gae_lambda,
        kl_coef=args.kl_coef,
        vine_k=args.vine_k,
        curriculum_prob=args.curriculum_prob,
        search_opp_prob=args.search_opp_prob,
        swa_start_frac=args.swa_start_frac,
        save_every=args.save_every,
        eval_every=args.eval_every,
        eval_games=args.eval_games,
        eval_search_games=args.eval_search_games,
        resume=args.resume,
        reset_opt=args.reset_opt,
        init_ckpt=Path(args.init_ckpt) if args.init_ckpt else None,
        sparring_ckpt=Path(args.sparring_ckpt) if args.sparring_ckpt else None,
        human_opp_ckpt=Path(args.human_opp_ckpt) if args.human_opp_ckpt else None,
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
