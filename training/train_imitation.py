#!/usr/bin/env python3
"""
Supervised imitation warm-start for LCTransformerNet (Wolfe_Alt6767 recipe).

Generates self-play trajectories from Rust VecSelfPlayEnv using the fast LC-tuned
heuristic policy, and trains LCTransformerNet on:
  - Policy CE (our action)
  - Opponent-prediction CE (opponent action)
  - HL-Gauss distributional value loss (game outcome in [0, 1])
  - Auxiliary turns & fate losses (Hog Clanker)

Usage:
  python training/train_imitation.py --format gen4lc --steps 200 --out checkpoints/gen4lc_imitation.pt
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import lc_sim
from training.model import LCTransformerNet, hl_gauss_targets, save_checkpoint
from training.teams import load_team_pool


def build_model(dex: lc_sim.Dex, compact: bool = False) -> LCTransformerNet:
    if compact:
        return LCTransformerNet(
            num_species=max(dex.num_species, 1200),
            num_abilities=max(dex.num_abilities, 300),
            num_items=max(dex.num_items, 600),
            num_moves=max(dex.num_moves, 900),
            d_model=64,
            n_heads=4,
            n_layers=2,
            d_ff=128,
        )
    return LCTransformerNet(
        num_species=max(dex.num_species, 1200),
        num_abilities=max(dex.num_abilities, 300),
        num_items=max(dex.num_items, 600),
        num_moves=max(dex.num_moves, 900),
        d_model=256,
        n_heads=8,
        n_layers=8,
        d_ff=1024,
    )


def bytes_to_obs_arrays(raw: tuple[bytes, bytes, bytes, bytes], n_envs: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    b_tok, b_id, b_gf, b_mask = raw
    t_arr = np.frombuffer(b_tok, dtype=np.float32).reshape(n_envs, lc_sim.N_TOKENS, lc_sim.TOKEN_DIM).copy()
    i_arr = np.frombuffer(b_id, dtype=np.int32).reshape(n_envs, lc_sim.N_TOKENS, lc_sim.N_IDS_PER_TOKEN).copy()
    g_arr = np.frombuffer(b_gf, dtype=np.float32).reshape(n_envs, lc_sim.GLOBAL_DIM).copy()
    m_arr = np.frombuffer(b_mask, dtype=np.bool_).reshape(n_envs, lc_sim.N_ACTIONS).copy()
    return t_arr, i_arr, g_arr, m_arr


def train_imitation(
    fmt: str = "gen4lc",
    n_envs: int = 32,
    rollout_steps: int = 16,
    epochs: int = 4,
    lr: float = 3e-4,
    device_str: str | None = None,
    compact: bool = False,
    out_path: Path | None = None,
    team_pool: Path | None = None,
    use_amp: bool | None = None,
    skip_if_exists: bool = False,
    seed: int = 42,
) -> Path:
    save_path = out_path or (ROOT / "checkpoints" / f"{fmt}_imitation.pt")
    if skip_if_exists and save_path.exists():
        print(f"[imitation:{fmt}] checkpoint already exists at {save_path} — skipping.", flush=True)
        return save_path

    gen = int(fmt[3])
    dex = lc_sim.Dex(str(ROOT / "data" / "dex" / f"gen{gen}.json"))
    train_teams, _ = load_team_pool(fmt, pool_path=team_pool)
    device = torch.device(device_str or ("cuda" if torch.cuda.is_available() else "cpu"))
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")

    amp_enabled = (device.type == "cuda") if use_amp is None else (use_amp and device.type == "cuda")
    amp_dtype = torch.bfloat16 if (amp_enabled and torch.cuda.is_bf16_supported()) else torch.float16
    use_scaler = amp_enabled and (amp_dtype == torch.float16)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    env = lc_sim.VecSelfPlayEnv(dex, train_teams, n_envs=n_envs, seed=seed)
    model = build_model(dex, compact=compact).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    # Collect heuristic dataset with terminal value labeling
    tok_list, id_list, gf_list, mask_list = [], [], [], []
    act0_list, act1_list, val_list, turn_list = [], [], [], []

    env_traj: list[list[int]] = [[] for _ in range(n_envs)]
    for _step in range(rollout_steps):
        t_arr, i_arr, g_arr, m_arr = bytes_to_obs_arrays(env.observe_bytes(side=0, hidden=True), n_envs)
        a0 = env.heuristic_actions(0)
        a1 = env.heuristic_actions(1)
        rewards, _lucks, dones, winners = env.step_all(a0, a1, auto_reset=True)

        base_idx = len(val_list)
        for ei in range(n_envs):
            tok_list.append(t_arr[ei])
            id_list.append(i_arr[ei])
            gf_list.append(g_arr[ei])
            mask_list.append(m_arr[ei])
            act0_list.append(int(a0[ei]))
            act1_list.append(int(a1[ei]))
            val_list.append(0.5)
            turn_list.append(float(g_arr[ei, 1]))
            env_traj[ei].append(base_idx + ei)
            if dones[ei]:
                outcome = 1.0 if winners[ei] == 0 else (0.0 if winners[ei] == 1 else 0.5)
                for idx in env_traj[ei]:
                    val_list[idx] = outcome
                env_traj[ei].clear()

    n_samples = len(val_list)
    T_tok = torch.from_numpy(np.stack(tok_list)).to(device)
    T_id = torch.from_numpy(np.stack(id_list)).to(device=device, dtype=torch.long)
    T_gf = torch.from_numpy(np.stack(gf_list)).to(device)
    T_mask = torch.from_numpy(np.stack(mask_list)).to(device)
    T_a0 = torch.tensor(act0_list, dtype=torch.long, device=device)
    T_a1 = torch.tensor(act1_list, dtype=torch.long, device=device)
    T_val = torch.tensor(val_list, dtype=torch.float32, device=device)
    T_turn = torch.tensor(turn_list, dtype=torch.float32, device=device)

    bs = min(256 if device.type == "cuda" else 128, n_samples)
    model.train()
    for ep in range(epochs):
        perm = torch.randperm(n_samples, device=device)
        tot_loss = 0.0
        n_batches = 0
        for s in range(0, n_samples, bs):
            idx = perm[s:s + bs]
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                out = model(T_tok[idx], T_id[idx], T_gf[idx], T_mask[idx])
                loss_pi = F.cross_entropy(out["policy_logits"], T_a0[idx])
                loss_opp = F.cross_entropy(out["opp_policy_logits"], T_a1[idx])
                v_tgt = hl_gauss_targets(T_val[idx], n_bins=model.n_bins)
                loss_v = -(v_tgt * F.log_softmax(out["value_logits"], dim=-1)).sum(dim=-1).mean()
                loss_aux = F.mse_loss(out["aux_turns"].squeeze(-1), T_turn[idx])
                loss = loss_pi + 0.5 * loss_opp + loss_v + 0.3 * loss_aux
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            tot_loss += float(loss.item())
            n_batches += 1
        print(
            f"[imitation:{fmt}] epoch {ep+1}/{epochs} loss={tot_loss/max(n_batches,1):.4f} "
            f"samples={n_samples} amp={amp_dtype if amp_enabled else 'off'}",
            flush=True,
        )

    save_checkpoint(model, save_path, meta={"format": fmt, "stage": "imitation", "samples": n_samples})
    return save_path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--format", default="gen4lc")
    ap.add_argument("--n-envs", type=int, default=64)
    ap.add_argument("--rollout-steps", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--device", default=None)
    ap.add_argument("--compact", action="store_true")
    ap.add_argument("--team-pool", type=Path, default=None)
    ap.add_argument("--amp", action="store_true", default=None)
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--skip-if-exists", action="store_true")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    use_amp = False if args.no_amp else args.amp
    p = train_imitation(
        fmt=args.format,
        n_envs=args.n_envs,
        rollout_steps=args.rollout_steps,
        epochs=args.epochs,
        lr=args.lr,
        device_str=args.device,
        compact=args.compact,
        out_path=args.out,
        team_pool=args.team_pool,
        use_amp=use_amp,
        skip_if_exists=args.skip_if_exists,
    )
    print(f"Saved imitation checkpoint: {p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
