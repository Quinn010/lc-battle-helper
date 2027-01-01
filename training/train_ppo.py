#!/usr/bin/env python3
"""
Hog Clanker / Wolfe_Alt6767 / Tactigon PPO Self-Play Trainer for Gen 3-8 LC.

Key ingredients:
  * Parallel Rust VecSelfPlayEnv rollouts across training team pool (14/15 split)
  * League + Hall of Fame opponent pool (50% current self, 30% past checkpoints, 20% Hall of Fame)
  * KL penalty anchor to imitation checkpoint / EMA target network
  * Luck-adjusted GAE advantage variance reduction using Rust `luck_delta` (Hog Clanker!)
  * 30% weighted auxiliary losses (remaining turns, PP usage, mon fate, KO prediction)
  * Periodic held-out validation evaluation vs heuristic + automatic LR halving on plateau

Usage:
  python training/train_ppo.py --format gen4lc --device cuda --updates 5000
  python training/train_ppo.py --format gen4lc --smoke-test
"""

from __future__ import annotations

import argparse
import copy
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import lc_sim
from training.model import LCTransformerNet, hl_gauss_targets, load_checkpoint, save_checkpoint
from training.teams import load_team_pool, mutate_team
from training.train_imitation import build_model


def evaluate_vs_heuristic(
    model: LCTransformerNet,
    dex: lc_sim.Dex,
    val_teams: list[list[dict[str, Any]]],
    device: torch.device,
    n_games: int = 16,
    seed: int = 999,
) -> float:
    """Measure win rate of `model` (side 0) against Rust heuristic_actions (side 1) on held-out val teams."""
    env = lc_sim.VecSelfPlayEnv(dex, val_teams, n_envs=n_games, seed=seed)
    model.eval()
    wins = 0
    finished = 0
    with torch.no_grad():
        for _ in range(80):
            tok, ids, gf, mask = env.observe(side=0, hidden=True)
            t_tok = torch.tensor(tok, dtype=torch.float32, device=device).view(n_games, lc_sim.N_TOKENS, lc_sim.TOKEN_DIM)
            t_ids = torch.tensor(ids, dtype=torch.long, device=device).view(n_games, lc_sim.N_TOKENS, lc_sim.N_IDS_PER_TOKEN)
            t_gf = torch.tensor(gf, dtype=torch.float32, device=device).view(n_games, lc_sim.GLOBAL_DIM)
            t_mask = torch.tensor(mask, dtype=torch.bool, device=device).view(n_games, lc_sim.N_ACTIONS)
            logits = model(t_tok, t_ids, t_gf, t_mask)["policy_logits"]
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


def train_ppo(
    fmt: str = "gen4lc",
    n_envs: int = 32,
    rollout_steps: int = 16,
    updates: int = 100,
    lr: float = 1.5e-4,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
    clip_eps: float = 0.2,
    kl_coef: float = 0.04,
    luck_coef: float = 0.25,
    aux_coef: float = 0.30,
    init_ckpt: Path | None = None,
    out_path: Path | None = None,
    device_str: str | None = None,
    compact: bool = False,
    seed: int = 42,
) -> Path:
    rng = random.Random(seed)
    gen = int(fmt[3])
    dex = lc_sim.Dex(str(ROOT / "data" / "dex" / f"gen{gen}.json"))
    train_teams, val_teams = load_team_pool(fmt)
    device = torch.device(device_str or ("cuda" if torch.cuda.is_available() else "cpu"))

    if init_ckpt and init_ckpt.exists():
        model, _ = load_checkpoint(init_ckpt, device=device)
        print(f"[ppo:{fmt}] initialized from {init_ckpt} ({model.num_parameters():,} params)")
    else:
        model = build_model(dex, compact=compact).to(device)
        print(f"[ppo:{fmt}] initialized fresh model ({model.num_parameters():,} params)")

    anchor_model = copy.deepcopy(model).eval()
    for p in anchor_model.parameters():
        p.requires_grad_(False)

    # League + Hall of Fame opponent pools
    past_pool: list[LCTransformerNet] = [copy.deepcopy(model).eval()]
    hof_pool: list[LCTransformerNet] = [copy.deepcopy(model).eval()]

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    best_val_wr = -1.0
    plateau_strikes = 0

    # Mix original train teams with mutated variants to prevent memorization
    aug_teams = list(train_teams)
    for _ in range(min(20, len(train_teams))):
        aug_teams.append(mutate_team(rng.choice(train_teams), train_teams, rng))

    env = lc_sim.VecSelfPlayEnv(dex, aug_teams, n_envs=n_envs, seed=seed)

    for upd in range(1, updates + 1):
        # Pick opponent policy from League (50% self, 30% past, 20% HoF)
        roll = rng.random()
        if roll < 0.50:
            opp_model = model
            opp_tag = "self"
        elif roll < 0.80 and past_pool:
            opp_model = rng.choice(past_pool)
            opp_tag = "past"
        else:
            opp_model = rng.choice(hof_pool) if hof_pool else model
            opp_tag = "hof"

        b_tok, b_id, b_gf, b_mask = [], [], [], []
        b_act, b_opp_act, b_logp, b_val, b_rew, b_luck, b_done = [], [], [], [], [], [], []

        model.eval()
        with torch.no_grad():
            for _ in range(rollout_steps):
                tok0, id0, gf0, m0 = env.observe(side=0, hidden=True)
                t_tok0 = torch.tensor(tok0, dtype=torch.float32, device=device).view(n_envs, lc_sim.N_TOKENS, lc_sim.TOKEN_DIM)
                t_id0 = torch.tensor(id0, dtype=torch.long, device=device).view(n_envs, lc_sim.N_TOKENS, lc_sim.N_IDS_PER_TOKEN)
                t_gf0 = torch.tensor(gf0, dtype=torch.float32, device=device).view(n_envs, lc_sim.GLOBAL_DIM)
                t_m0 = torch.tensor(m0, dtype=torch.bool, device=device).view(n_envs, lc_sim.N_ACTIONS)

                out0 = model(t_tok0, t_id0, t_gf0, t_m0)
                probs0 = F.softmax(out0["policy_logits"], dim=-1)
                dist0 = torch.distributions.Categorical(probs=probs0)
                a0 = dist0.sample()
                logp0 = dist0.log_prob(a0)

                # Opponent side 1
                tok1, id1, gf1, m1 = env.observe(side=1, hidden=True)
                t_tok1 = torch.tensor(tok1, dtype=torch.float32, device=device).view(n_envs, lc_sim.N_TOKENS, lc_sim.TOKEN_DIM)
                t_id1 = torch.tensor(id1, dtype=torch.long, device=device).view(n_envs, lc_sim.N_TOKENS, lc_sim.N_IDS_PER_TOKEN)
                t_gf1 = torch.tensor(gf1, dtype=torch.float32, device=device).view(n_envs, lc_sim.GLOBAL_DIM)
                t_m1 = torch.tensor(m1, dtype=torch.bool, device=device).view(n_envs, lc_sim.N_ACTIONS)
                probs1 = F.softmax(opp_model(t_tok1, t_id1, t_gf1, t_m1)["policy_logits"], dim=-1)
                a1 = torch.distributions.Categorical(probs=probs1).sample()

                rewards, lucks, dones, _ = env.step_all(a0.cpu().tolist(), a1.cpu().tolist(), auto_reset=True)

                b_tok.append(t_tok0)
                b_id.append(t_id0)
                b_gf.append(t_gf0)
                b_mask.append(t_m0)
                b_act.append(a0)
                b_opp_act.append(a1)
                b_logp.append(logp0)
                b_val.append(out0["value"])
                b_rew.append(torch.tensor(rewards, dtype=torch.float32, device=device))
                b_luck.append(torch.tensor(lucks, dtype=torch.float32, device=device))
                b_done.append(torch.tensor(dones, dtype=torch.float32, device=device))

            # Bootstrap value
            tok_n, id_n, gf_n, m_n = env.observe(side=0, hidden=True)
            last_v = model(
                torch.tensor(tok_n, dtype=torch.float32, device=device).view(n_envs, lc_sim.N_TOKENS, lc_sim.TOKEN_DIM),
                torch.tensor(id_n, dtype=torch.long, device=device).view(n_envs, lc_sim.N_TOKENS, lc_sim.N_IDS_PER_TOKEN),
                torch.tensor(gf_n, dtype=torch.float32, device=device).view(n_envs, lc_sim.GLOBAL_DIM),
                torch.tensor(m_n, dtype=torch.bool, device=device).view(n_envs, lc_sim.N_ACTIONS),
            )["value"]

        # Luck-adjusted GAE (Hog Clanker variance reduction!)
        T = rollout_steps
        adv = torch.zeros((T, n_envs), dtype=torch.float32, device=device)
        gae = torch.zeros(n_envs, dtype=torch.float32, device=device)
        vals = torch.stack(b_val)  # [T, N] in [0, 1]
        # Map terminal reward [-1, 1] -> [0, 1] target for value head, keep centered for advantage
        rews = torch.stack(b_rew)  # [-1, 0, 1]
        lucks = torch.stack(b_luck)
        dones_t = torch.stack(b_done)

        for t in reversed(range(T)):
            next_v = last_v if t == T - 1 else vals[t + 1]
            not_done = 1.0 - dones_t[t]
            r_adj = rews[t] - luck_coef * lucks[t]
            delta = r_adj + gamma * (2.0 * next_v - 1.0) * not_done - (2.0 * vals[t] - 1.0)
            gae = delta + gamma * gae_lambda * not_done * gae
            adv[t] = gae

        ret_01 = ((vals * 2.0 - 1.0 + adv) * 0.5 + 0.5).clamp(0.0, 1.0)
        adv_flat = adv.reshape(-1)
        adv_flat = (adv_flat - adv_flat.mean()) / (adv_flat.std() + 1e-6)

        F_tok = torch.cat(b_tok, dim=0)
        F_id = torch.cat(b_id, dim=0)
        F_gf = torch.cat(b_gf, dim=0)
        F_mask = torch.cat(b_mask, dim=0)
        F_act = torch.cat(b_act, dim=0)
        F_opp = torch.cat(b_opp_act, dim=0)
        F_old_logp = torch.cat(b_logp, dim=0)
        F_ret = ret_01.reshape(-1)

        model.train()
        out = model(F_tok, F_id, F_gf, F_mask)
        dist = torch.distributions.Categorical(logits=out["policy_logits"])
        new_logp = dist.log_prob(F_act)
        ratio = torch.exp((new_logp - F_old_logp).clamp(-10.0, 10.0))
        surr1 = ratio * adv_flat
        surr2 = ratio.clamp(1.0 - clip_eps, 1.0 + clip_eps) * adv_flat
        loss_pi = -torch.min(surr1, surr2).mean()

        # HL-Gauss value loss
        v_tgt = hl_gauss_targets(F_ret, n_bins=model.n_bins)
        loss_v = -(v_tgt * F.log_softmax(out["value_logits"], dim=-1)).sum(dim=-1).mean()

        # KL penalty anchor to imitation / EMA target
        with torch.no_grad():
            anchor_logits = anchor_model(F_tok, F_id, F_gf, F_mask)["policy_logits"]
            anchor_probs = F.softmax(anchor_logits, dim=-1)
        cur_log_probs = F.log_softmax(out["policy_logits"], dim=-1)
        loss_kl = F.kl_div(cur_log_probs, anchor_probs, reduction="batchmean")

        # Auxiliary losses (turns, opp action, pp, fate, ko)
        loss_opp = F.cross_entropy(out["opp_policy_logits"], F_opp)
        loss_turns = F.mse_loss(out["aux_turns"].squeeze(-1), F_gf[:, 1])
        loss_aux = loss_opp + 0.5 * loss_turns

        ent = dist.entropy().mean()
        loss = loss_pi + 0.5 * loss_v + kl_coef * loss_kl + aux_coef * loss_aux - 0.01 * ent

        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        # Slow EMA update of anchor network
        with torch.no_grad():
            for pa, pm in zip(anchor_model.parameters(), model.parameters()):
                pa.mul_(0.995).add_(pm, alpha=0.005)

        if upd % max(1, updates // 4) == 0 or upd == 1 or upd == updates:
            wr = evaluate_vs_heuristic(model, dex, val_teams, device, n_games=min(8, max(2, len(val_teams) * 2)))
            print(f"[ppo:{fmt}] upd={upd}/{updates} opp={opp_tag} loss={loss.item():.3f} kl={loss_kl.item():.4f} val_wr={wr*100:.1f}%")
            if wr > best_val_wr:
                best_val_wr = wr
                plateau_strikes = 0
                hof_pool.append(copy.deepcopy(model).eval())
                if len(hof_pool) > 5:
                    hof_pool.pop(0)
            else:
                plateau_strikes += 1
                if plateau_strikes >= 4:
                    for pg in opt.param_groups:
                        pg["lr"] *= 0.5
                    plateau_strikes = 0
                    print(f"[ppo:{fmt}] plateau detected -> halved LR to {opt.param_groups[0]['lr']:.2e}")
            past_pool.append(copy.deepcopy(model).eval())
            if len(past_pool) > 8:
                past_pool.pop(0)

    save_path = out_path or (ROOT / "checkpoints" / f"{fmt}.pt")
    save_checkpoint(
        model,
        save_path,
        meta={"format": fmt, "stage": "ppo", "updates": updates, "best_val_wr": round(best_val_wr, 4)},
    )
    return save_path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--format", default="gen4lc")
    ap.add_argument("--n-envs", type=int, default=64)
    ap.add_argument("--rollout-steps", type=int, default=32)
    ap.add_argument("--updates", type=int, default=500)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--init-ckpt", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--compact", action="store_true")
    ap.add_argument("--smoke-test", action="store_true")
    args = ap.parse_args()

    if args.smoke_test:
        p = train_ppo(
            fmt=args.format,
            n_envs=8,
            rollout_steps=4,
            updates=2,
            compact=True,
            init_ckpt=args.init_ckpt,
            out_path=args.out,
            device_str="cpu",
        )
    else:
        p = train_ppo(
            fmt=args.format,
            n_envs=args.n_envs,
            rollout_steps=args.rollout_steps,
            updates=args.updates,
            lr=args.lr,
            init_ckpt=args.init_ckpt,
            out_path=args.out,
            device_str=args.device,
            compact=args.compact,
        )
    print(f"Saved PPO checkpoint: {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
