#!/usr/bin/env python3
"""
Supervised imitation & cross-architecture teacher distillation warm-start for LCTransformerNet.

Supports:
  * Heuristic warm-start (for formats with no v1 checkpoint yet)
  * Cross-architecture teacher distillation (e.g. v1 gen4lc_best.pt -> v2 student!)
  * Masked aux_fate terminal HP supervision for both v1 and v2

Usage:
  python training/train_imitation.py --format gen4lc --arch v2 --teacher-ckpt checkpoints/gen4lc_best.pt --out checkpoints/gen4lc_v2_imitation.pt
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
from training.model import LCTransformerNet, hl_gauss_targets, load_checkpoint, obs_shapes, save_checkpoint
from training.teams import load_team_pool


def build_model(dex: lc_sim.Dex, compact: bool = False, arch: str = "v1") -> LCTransformerNet:
    if arch == "v3":
        return LCTransformerNet(
            **LCTransformerNet.v3_kwargs(
                num_species=max(dex.num_species, 1200),
                num_abilities=max(dex.num_abilities, 300),
                num_items=max(dex.num_items, 600),
                num_moves=max(dex.num_moves, 900),
                compact=compact,
            )
        )
    if arch == "v2":
        return LCTransformerNet(
            **LCTransformerNet.v2_kwargs(
                num_species=max(dex.num_species, 1200),
                num_abilities=max(dex.num_abilities, 300),
                num_items=max(dex.num_items, 600),
                num_moves=max(dex.num_moves, 900),
                compact=compact,
            )
        )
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


def _slot_order_table_np() -> np.ndarray:
    """Row a = [a, other0..other4] matching Rust canonical_slot_order."""
    tbl = np.zeros((6, 6), dtype=np.int64)
    for a in range(6):
        tbl[a, 0] = a
        k = 1
        for i in range(6):
            if i != a:
                tbl[a, k] = i
                k += 1
    return tbl


SLOT_ORDER_NP = _slot_order_table_np()


def bytes_ex_to_obs_arrays(
    raw: tuple[bytes, bytes, bytes, bytes, bytes],
    n_envs: int,
    obs_version: int = 1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    b_tok, b_id, b_gf, b_mask, b_pair = raw
    nt, ni, _pd, pl = obs_shapes(obs_version)
    t_arr = np.frombuffer(b_tok, dtype=np.float32).reshape(n_envs, nt, lc_sim.TOKEN_DIM).copy()
    i_arr = np.frombuffer(b_id, dtype=np.int32).reshape(n_envs, nt, ni).copy()
    g_arr = np.frombuffer(b_gf, dtype=np.float32).reshape(n_envs, lc_sim.GLOBAL_DIM).copy()
    m_arr = np.frombuffer(b_mask, dtype=np.bool_).reshape(n_envs, lc_sim.N_ACTIONS).copy()
    p_arr = None
    if pl > 0 and len(b_pair) > 0:
        p_arr = np.frombuffer(b_pair, dtype=np.float32).reshape(n_envs, pl).copy()
    return t_arr, i_arr, g_arr, m_arr, p_arr


def _sample_actions_np(probs: np.ndarray) -> np.ndarray:
    cdf = np.cumsum(probs, axis=-1)
    cdf[:, -1] = 1.0
    u = np.random.random((probs.shape[0], 1))
    return (u <= cdf).argmax(axis=-1).astype(np.uint8)


def train_imitation(
    fmt: str = "gen4lc",
    n_envs: int = 32,
    rollout_steps: int = 16,
    epochs: int = 4,
    lr: float = 3e-4,
    device_str: str | None = None,
    compact: bool = False,
    arch: str = "v1",
    teacher_ckpt: Path | None = None,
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

    model = build_model(dex, compact=compact, arch=arch).to(device)
    s_obs_v = model.obs_version

    teacher_model: LCTransformerNet | None = None
    t_obs_v = 1
    if teacher_ckpt is not None and Path(teacher_ckpt).exists():
        teacher_model, t_meta = load_checkpoint(Path(teacher_ckpt), device=device)
        teacher_model.eval()
        for p in teacher_model.parameters():
            p.requires_grad_(False)
        t_obs_v = teacher_model.obs_version
        print(
            f"[imitation:{fmt}] distilling into {arch} (obs_v{s_obs_v}) from teacher {teacher_ckpt} "
            f"(arch_v{teacher_model.arch_version}, obs_v{t_obs_v}, best_val_wr={t_meta.get('best_val_wr', 'n/a')})",
            flush=True,
        )
    else:
        print(f"[imitation:{fmt}] heuristic warm-start into {arch} (obs_v{s_obs_v})", flush=True)

    env = lc_sim.VecSelfPlayEnv(dex, train_teams, n_envs=n_envs, seed=seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    tok_list, id_list, gf_list, mask_list, pair_list = [], [], [], [], []
    pi_target_list, opp_target_list = [], []
    val_list, turn_list = [], []
    fate_list, fate_valid_list, pre_act_list = [], [], []
    teacher_val_list = []

    env_traj: list[list[int]] = [[] for _ in range(n_envs)]
    cur_raw0 = env.observe_bytes_ex(side=0, hidden=True, obs_version=s_obs_v)
    cur_raw1 = env.observe_bytes_ex(side=1, hidden=True, obs_version=t_obs_v) if teacher_model is not None else None
    cur_t_raw0 = (
        env.observe_bytes_ex(side=0, hidden=True, obs_version=t_obs_v)
        if (teacher_model is not None and t_obs_v != s_obs_v)
        else (cur_raw0 if teacher_model is not None else None)
    )

    for step in range(rollout_steps):
        t_arr, i_arr, g_arr, m_arr, p_arr = bytes_ex_to_obs_arrays(cur_raw0, n_envs, obs_version=s_obs_v)

        if teacher_model is not None:
            assert cur_t_raw0 is not None and cur_raw1 is not None
            tt0, ti0, tg0, tm0, tp0 = bytes_ex_to_obs_arrays(cur_t_raw0, n_envs, obs_version=t_obs_v)
            tt1, ti1, tg1, tm1, tp1 = bytes_ex_to_obs_arrays(cur_raw1, n_envs, obs_version=t_obs_v)
            with torch.inference_mode():
                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                    out_t0 = teacher_model(
                        torch.from_numpy(tt0).to(device),
                        torch.from_numpy(ti0).to(device=device, dtype=torch.long),
                        torch.from_numpy(tg0).to(device),
                        torch.from_numpy(tm0).to(device),
                        torch.from_numpy(tp0).to(device) if tp0 is not None else None,
                    )
                    out_t1 = teacher_model(
                        torch.from_numpy(tt1).to(device),
                        torch.from_numpy(ti1).to(device=device, dtype=torch.long),
                        torch.from_numpy(tg1).to(device),
                        torch.from_numpy(tm1).to(device),
                        torch.from_numpy(tp1).to(device) if tp1 is not None else None,
                    )
                t_probs0 = F.softmax(out_t0["policy_logits"], dim=-1).cpu().numpy()
                t_opp0 = F.softmax(out_t0["opp_policy_logits"], dim=-1).cpu().numpy()
                t_vals0 = out_t0["value"].cpu().numpy()
                t_probs1 = F.softmax(out_t1["policy_logits"], dim=-1).cpu().numpy()

            a0 = _sample_actions_np(t_probs0).tolist()
            # 80% teacher self-play, 20% heuristic diversity
            if step % 5 == 4:
                a1 = env.heuristic_actions(1)
            else:
                a1 = _sample_actions_np(t_probs1).tolist()
        else:
            a0 = env.heuristic_actions(0)
            a1 = env.heuristic_actions(1)
            t_probs0 = None
            t_opp0 = None
            t_vals0 = None

        rewards, _lucks, dones, _fin, b_fhps, b_pact, next_s0, next_t1 = env.step_and_observe_both_ex_bytes(
            a0, a1, auto_reset=True, hidden=True, obs_v0=s_obs_v, obs_v1=t_obs_v if teacher_model is not None else 1
        )
        fhps = np.frombuffer(b_fhps, dtype=np.float32).reshape(n_envs, 12)
        pacts = np.frombuffer(b_pact, dtype=np.uint8).reshape(n_envs, 2)

        base_idx = len(val_list)
        for ei in range(n_envs):
            tok_list.append(t_arr[ei])
            id_list.append(i_arr[ei])
            gf_list.append(g_arr[ei])
            mask_list.append(m_arr[ei])
            if p_arr is not None:
                pair_list.append(p_arr[ei])
            if teacher_model is not None and t_probs0 is not None and t_opp0 is not None and t_vals0 is not None:
                pi_target_list.append(t_probs0[ei].astype(np.float32))
                opp_target_list.append(t_opp0[ei].astype(np.float32))
                tv = float(t_vals0[ei])
                teacher_val_list.append(tv)
                val_list.append(tv)
            else:
                pi_target_list.append(int(a0[ei]))
                opp_target_list.append(int(a1[ei]))
                teacher_val_list.append(0.5)
                val_list.append(0.5)
            turn_list.append(0.0)
            fate_list.append(np.zeros(12, dtype=np.float32))
            fate_valid_list.append(0.0)
            pre_act_list.append((int(pacts[ei, 0]), int(pacts[ei, 1])))
            env_traj[ei].append(base_idx + ei)
            if dones[ei]:
                r = float(rewards[ei])
                outcome = 1.0 if r > 0.0 else (0.0 if r < 0.0 else 0.5)
                term_hp = fhps[ei]
                traj_len = len(env_traj[ei])
                for pos_i, idx in enumerate(env_traj[ei]):
                    val_list[idx] = (0.5 * teacher_val_list[idx] + 0.5 * outcome) if teacher_model is not None else outcome
                    turn_list[idx] = min(float(traj_len - pos_i) / 50.0, 2.0)
                    if s_obs_v >= 2:
                        pa0, pa1 = pre_act_list[idx]
                        o0 = SLOT_ORDER_NP[pa0]
                        o1 = SLOT_ORDER_NP[pa1] + 6
                        fate_list[idx] = np.concatenate([term_hp[o0], term_hp[o1]])
                    else:
                        fate_list[idx] = term_hp.copy()
                    fate_valid_list[idx] = 1.0
                env_traj[ei].clear()

        cur_raw0 = next_s0
        if teacher_model is not None:
            cur_raw1 = next_t1
            if t_obs_v != s_obs_v:
                cur_t_raw0 = env.observe_bytes_ex(side=0, hidden=True, obs_version=t_obs_v)
            else:
                cur_t_raw0 = next_s0

    n_samples = len(val_list)
    T_tok = torch.from_numpy(np.stack(tok_list)).to(device)
    T_id = torch.from_numpy(np.stack(id_list)).to(device=device, dtype=torch.long)
    T_gf = torch.from_numpy(np.stack(gf_list)).to(device)
    T_mask = torch.from_numpy(np.stack(mask_list)).to(device)
    T_pair = torch.from_numpy(np.stack(pair_list)).to(device) if pair_list else None
    is_distill = teacher_model is not None
    if is_distill:
        T_pi = torch.from_numpy(np.stack(pi_target_list)).to(device)
        T_opp = torch.from_numpy(np.stack(opp_target_list)).to(device)
    else:
        T_pi = torch.tensor(pi_target_list, dtype=torch.long, device=device)
        T_opp = torch.tensor(opp_target_list, dtype=torch.long, device=device)
    T_val = torch.tensor(val_list, dtype=torch.float32, device=device)
    T_turn = torch.tensor(turn_list, dtype=torch.float32, device=device)
    T_fate = torch.from_numpy(np.stack(fate_list)).to(device)
    T_fvalid = torch.tensor(fate_valid_list, dtype=torch.float32, device=device)

    bs = min(256 if device.type == "cuda" else 128, n_samples)
    model.train()
    for ep in range(epochs):
        perm = torch.randperm(n_samples, device=device)
        tot_loss = 0.0
        n_batches = 0
        for s in range(0, n_samples, bs):
            idx = perm[s:s + bs]
            opt.zero_grad(set_to_none=True)
            pf_b = T_pair[idx] if T_pair is not None else None
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                out = model(T_tok[idx], T_id[idx], T_gf[idx], T_mask[idx], pair_feats=pf_b)
                if is_distill:
                    logp = F.log_softmax(out["policy_logits"], dim=-1)
                    loss_pi = -(T_pi[idx] * logp.clamp(min=-30.0)).sum(dim=-1).mean()
                    opp_logp = F.log_softmax(out["opp_policy_logits"], dim=-1)
                    loss_opp = -(T_opp[idx] * opp_logp.clamp(min=-30.0)).sum(dim=-1).mean()
                else:
                    loss_pi = F.cross_entropy(out["policy_logits"], T_pi[idx])
                    loss_opp = F.cross_entropy(out["opp_policy_logits"], T_opp[idx])
                v_tgt = hl_gauss_targets(T_val[idx], n_bins=model.n_bins)
                loss_v = -(v_tgt * F.log_softmax(out["value_logits"], dim=-1)).sum(dim=-1).mean()
                fv = T_fvalid[idx]
                fv_sum = fv.sum()
                loss_turns = (((out["aux_turns"].squeeze(-1) - T_turn[idx]) ** 2) * fv).sum() / fv_sum.clamp(min=1.0)
                loss_fate = (
                    ((torch.sigmoid(out["aux_fate"]) - T_fate[idx]) ** 2).mean(dim=-1) * fv
                ).sum() / fv_sum.clamp(min=1.0)
                loss_aux = loss_turns + 0.5 * loss_fate
                loss = loss_pi + 0.5 * loss_opp + loss_v + 0.3 * loss_aux
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            tot_loss += float(loss.item())
            n_batches += 1
        amp_tag = str(amp_dtype) if amp_enabled else "off"
        print(
            f"[imitation:{fmt}] epoch {ep+1}/{epochs} loss={tot_loss/max(n_batches,1):.4f} "
            f"samples={n_samples} arch={arch} distill={is_distill} amp={amp_tag}",
            flush=True,
        )

    save_checkpoint(
        model,
        save_path,
        meta={
            "format": fmt,
            "stage": "distill" if is_distill else "imitation",
            "arch_version": model.arch_version,
            "obs_version": model.obs_version,
            "samples": n_samples,
            "epochs": epochs,
        },
    )
    print(f"Saved imitation checkpoint: {save_path}", flush=True)
    return save_path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--format", default="gen4lc")
    ap.add_argument("--n-envs", type=int, default=64)
    ap.add_argument("--rollout-steps", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--arch", choices=["v1", "v2", "v3"], default="v1")
    ap.add_argument("--teacher-ckpt", default="")
    ap.add_argument("--device", default=None)
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--skip-if-exists", action="store_true")
    ap.add_argument("--compact", action="store_true")
    ap.add_argument("--out", default="")
    ap.add_argument("--team-pool", default="")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    use_amp = True if args.amp else (False if args.no_amp else None)
    train_imitation(
        fmt=args.format,
        n_envs=args.n_envs,
        rollout_steps=args.rollout_steps,
        epochs=args.epochs,
        lr=args.lr,
        device_str=args.device,
        compact=args.compact,
        arch=args.arch,
        teacher_ckpt=Path(args.teacher_ckpt) if args.teacher_ckpt else None,
        out_path=Path(args.out) if args.out else None,
        team_pool=Path(args.team_pool) if args.team_pool else None,
        use_amp=use_amp,
        skip_if_exists=args.skip_if_exists,
        seed=args.seed,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
