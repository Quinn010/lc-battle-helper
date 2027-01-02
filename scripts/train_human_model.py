#!/usr/bin/env python3
"""
Train a lightweight supervised Human Tournament Opponent Model (~0.69M params, obs_version=3)
from real Smogon LC tournament replays indexed in `data/replays/gen{g}lc_urls.json`.

ChangClef finding:
  Opponent-modeled play-outs jumped from 61.0% -> 82.5% vs Foul Play,
  and late-stage practice against opponent copies jumped raw policy from 70.0% -> 81.2%!

Usage (Colab / local):
  python scripts/train_human_model.py --format gen4lc --max-replays 500 --epochs 8 \
      --cache-jsonl /content/drive/MyDrive/lc-battle-helper/replays/cache/gen4lc_replays.jsonl \
      --out /content/drive/MyDrive/lc-battle-helper/checkpoints/gen4lc_human_opp.pt --skip-if-exists
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import random
import sys
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "python"))

import lc_sim
from lc_helper.protocol import BattleStateTracker
from lc_helper.setlib import to_id
from training.model import LCTransformerNet, hl_gauss_targets, obs_shapes, save_checkpoint
from training.teams import load_team_pool


def _replay_json_url(url: str) -> str | None:
    u = url.strip()
    if not u:
        return None
    if u.endswith(".json"):
        return u
    parsed = urlparse(u)
    path = parsed.path.rstrip("/")
    if not path:
        return None
    return f"https://replay.pokemonshowdown.com{path}.json"


def fetch_and_cache_replays(
    urls_json: Path,
    cache_jsonl: Path | None,
    max_replays: int = 500,
    workers: int = 8,
) -> list[dict[str, Any]]:
    """Fetch Showdown replay JSONs concurrently (preserving private -pw tokens) and cache to JSONL."""
    cached: dict[str, dict[str, Any]] = {}
    if cache_jsonl is not None and cache_jsonl.exists():
        for line in cache_jsonl.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
                if rec.get("url") and rec.get("log"):
                    cached[rec["url"]] = rec
            except Exception:
                continue

    if len(cached) >= max_replays:
        return list(cached.values())[:max_replays]

    if not urls_json.exists():
        return list(cached.values())

    index = json.loads(urls_json.read_text(encoding="utf-8"))
    candidates = [r for r in index.get("replays", []) if r.get("url") and r["url"] not in cached]
    need = max(0, max_replays - len(cached))
    to_fetch = candidates[:need]
    if not to_fetch:
        return list(cached.values())

    def _fetch_one(item: dict[str, Any]) -> dict[str, Any] | None:
        jurl = _replay_json_url(str(item["url"]))
        if not jurl:
            return None
        try:
            with httpx.Client(timeout=10.0, follow_redirects=True) as client:
                r = client.get(jurl)
                if r.status_code != 200:
                    return None
                data = r.json()
                log = data.get("log", "")
                if not log or "|turn|" not in log:
                    return None
                return {"url": item["url"], "log": log}
        except Exception:
            return None

    fetched: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        for res in ex.map(_fetch_one, to_fetch):
            if res is not None:
                fetched.append(res)

    if cache_jsonl is not None and fetched:
        cache_jsonl.parent.mkdir(parents=True, exist_ok=True)
        with cache_jsonl.open("a", encoding="utf-8") as f:
            for rec in fetched:
                f.write(json.dumps(rec, separators=(",", ":")) + "\n")

    all_recs = list(cached.values()) + fetched
    return all_recs[:max_replays]


def _winner_side_from_log(lines: list[str]) -> str | None:
    players: dict[str, str] = {}
    win_name = ""
    for ln in lines:
        if ln.startswith("|player|"):
            ps = ln.split("|")
            if len(ps) >= 4 and ps[2] in ("p1", "p2") and ps[3].strip():
                players[ps[3].strip().lower()] = ps[2]
        elif ln.startswith("|win|"):
            win_name = ln.split("|", 2)[2].strip().lower()
    if win_name and win_name in players:
        return players[win_name]
    return None


def _parse_replay_decisions(
    fmt: str,
    log: str,
    rng: random.Random,
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, float]]:
    """Parse one Showdown replay from BOTH p1 and p2 perspectives into (obs_v3, act_idx, outcome)."""
    lines = [ln.strip() for ln in log.splitlines() if ln.strip().startswith("|")]
    win_side = _winner_side_from_log(lines)
    samples: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, float]] = []
    nt, ni, _pd, pl = obs_shapes(3)

    for my_side in ("p1", "p2"):
        outcome = 0.5 if win_side is None else (1.0 if win_side == my_side else 0.0)
        my_idx = 0 if my_side == "p1" else 1
        tracker = BattleStateTracker(fmt, my_side)
        pre = []
        for ln in lines:
            if ln.startswith("|turn|"):
                break
            pre.append(ln)
        tracker.prescan_own_team_from_replay(lines)
        tracker.sync_log(pre)

        cur_lines: list[str] = []
        cur_turn = 0
        played_move = ""
        played_switch = ""
        fainted_me = False

        for ln in lines:
            if ln.startswith("|turn|"):
                if (
                    cur_turn > 0
                    and (played_move or played_switch)
                    and tracker.active_species.get("p1")
                    and tracker.active_species.get("p2")
                ):
                    try:
                        b = tracker.build_world_battle(rng)
                        legal = b.legal_actions(my_idx)
                        act_idx: int | None = None
                        if played_move:
                            my_sp = tracker.active_species.get(my_side, "")
                            my_mon = tracker.sides[my_side].get(my_sp)
                            mv_id = to_id(played_move)
                            if my_mon:
                                for mi, mv in enumerate(my_mon.moves[:4]):
                                    if to_id(mv) == mv_id and mi in legal:
                                        act_idx = mi
                                        break
                        elif played_switch:
                            sw_id = to_id(played_switch)
                            for a, _slot, name in b.active_bench_slots(my_idx):
                                if to_id(name) == sw_id and a in legal:
                                    act_idx = int(a)
                                    break
                        if act_idx is not None:
                            tok, ids, gf, mask, pf = b.encode_v3(my_idx, hidden=True, opp_type=0)
                            samples.append((
                                np.asarray(tok, dtype=np.float32).reshape(nt, lc_sim.TOKEN_DIM),
                                np.asarray(ids, dtype=np.int32).reshape(nt, ni),
                                np.asarray(gf, dtype=np.float32).reshape(lc_sim.GLOBAL_DIM),
                                np.asarray(mask, dtype=np.bool_).reshape(lc_sim.N_ACTIONS),
                                np.asarray(pf, dtype=np.float32).reshape(pl),
                                act_idx,
                                outcome,
                            ))
                    except Exception:
                        pass
                if cur_lines:
                    tracker.sync_log(tracker._raw_log_lines + cur_lines)
                cur_turn += 1
                cur_lines = [ln]
                played_move = ""
                played_switch = ""
                fainted_me = False
            else:
                cur_lines.append(ln)
                if ln.startswith(f"|faint|{my_side}a:"):
                    fainted_me = True
                elif ln.startswith(f"|move|{my_side}a:"):
                    ps = ln.split("|")
                    if len(ps) >= 4 and not played_move:
                        played_move = ps[3].strip()
                elif ln.startswith(f"|switch|{my_side}a:") and not fainted_me and not played_move and not played_switch:
                    ps = ln.split("|")
                    if len(ps) >= 4:
                        played_switch = tracker.lib.canonical_species(ps[3].split(",")[0].strip())
    return samples


def _synthetic_decisions(
    fmt: str,
    n_games: int,
    seed: int,
) -> tuple[list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, float]], list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, float]]]:
    """Generate offline heuristic/search decisions (used in CI smoke tests or when offline)."""
    gen = int(fmt[3])
    dex = lc_sim.Dex(str(ROOT / "data" / "dex" / f"gen{gen}.json"))
    train_teams, _ = load_team_pool(fmt)
    n_envs = max(4, min(n_games, 16))
    env = lc_sim.VecSelfPlayEnv(dex, train_teams, n_envs=n_envs, seed=seed)
    nt, ni, _pd, pl = obs_shapes(3)
    all_s: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, float]] = []
    for step in range(max(4, n_games // 2)):
        raw = env.observe_bytes_ex(side=0, hidden=True, obs_version=3, opp_type=0)
        b_tok, b_id, b_gf, b_mask, b_pair = raw
        t_arr = np.frombuffer(b_tok, dtype=np.float32).reshape(n_envs, nt, lc_sim.TOKEN_DIM).copy()
        i_arr = np.frombuffer(b_id, dtype=np.int32).reshape(n_envs, nt, ni).copy()
        g_arr = np.frombuffer(b_gf, dtype=np.float32).reshape(n_envs, lc_sim.GLOBAL_DIM).copy()
        m_arr = np.frombuffer(b_mask, dtype=np.bool_).reshape(n_envs, lc_sim.N_ACTIONS).copy()
        p_arr = np.frombuffer(b_pair, dtype=np.float32).reshape(n_envs, pl).copy()
        a0 = env.heuristic_actions(0)
        a1 = env.heuristic_actions(1)
        rew, _, _, _ = env.step_all(a0, a1, auto_reset=True)
        for ei in range(n_envs):
            outc = 1.0 if rew[ei] > 0 else (0.0 if rew[ei] < 0 else 0.5)
            all_s.append((t_arr[ei], i_arr[ei], g_arr[ei], m_arr[ei], p_arr[ei], int(a0[ei]), outc))
    cut = max(1, int(len(all_s) * 0.85))
    return all_s[:cut], all_s[cut:]


def _pack(samples, device: torch.device):
    T_tok = torch.from_numpy(np.stack([s[0] for s in samples])).to(device)
    T_id = torch.from_numpy(np.stack([s[1] for s in samples])).to(device=device, dtype=torch.long)
    T_gf = torch.from_numpy(np.stack([s[2] for s in samples])).to(device)
    T_mask = torch.from_numpy(np.stack([s[3] for s in samples])).to(device)
    T_pair = torch.from_numpy(np.stack([s[4] for s in samples])).to(device)
    T_act = torch.tensor([s[5] for s in samples], dtype=torch.long, device=device)
    T_val = torch.tensor([s[6] for s in samples], dtype=torch.float32, device=device)
    return T_tok, T_id, T_gf, T_mask, T_pair, T_act, T_val


def train_human_model(
    fmt: str = "gen4lc",
    urls_json: Path | None = None,
    cache_jsonl: Path | None = None,
    logs_jsonl: Path | None = None,
    out_path: Path | None = None,
    max_replays: int = 500,
    epochs: int = 8,
    lr: float = 5e-4,
    batch_size: int = 256,
    workers: int = 8,
    device_str: str | None = None,
    compact: bool = False,
    synthetic_fallback: bool = False,
    skip_if_exists: bool = False,
    seed: int = 42,
) -> Path:
    save_path = out_path or (ROOT / "checkpoints" / f"{fmt}_human_opp.pt")
    if skip_if_exists and save_path.exists():
        print(f"[human-opp:{fmt}] checkpoint already exists at {save_path} — skipping.", flush=True)
        return save_path

    rng = random.Random(seed)
    gen = int(fmt[3])
    dex = lc_sim.Dex(str(ROOT / "data" / "dex" / f"gen{gen}.json"))
    device = torch.device(device_str or ("cuda" if torch.cuda.is_available() else "cpu"))

    replays: list[dict[str, Any]] = []
    if logs_jsonl is not None and logs_jsonl.exists():
        for line in logs_jsonl.read_text(encoding="utf-8").splitlines():
            if line.strip():
                replays.append(json.loads(line))
    else:
        idx_path = urls_json or (ROOT / "data" / "replays" / f"{fmt}_urls.json")
        replays = fetch_and_cache_replays(idx_path, cache_jsonl, max_replays=max_replays, workers=workers)

    n_replays = len(replays)
    if n_replays > 0:
        rng.shuffle(replays)
        cut = max(1, int(n_replays * 0.9))
        train_recs = replays[:cut]
        val_recs = replays[cut:] if cut < n_replays else replays[-1:]
        train_samples = []
        for rec in train_recs:
            train_samples.extend(_parse_replay_decisions(fmt, rec["log"], rng))
        val_samples = []
        for rec in val_recs:
            val_samples.extend(_parse_replay_decisions(fmt, rec["log"], rng))
    else:
        train_samples, val_samples = [], []

    if (not train_samples) and synthetic_fallback:
        print(f"[human-opp:{fmt}] no replay logs available; using synthetic fallback dataset.", flush=True)
        train_samples, val_samples = _synthetic_decisions(fmt, n_games=16, seed=seed)
        n_replays = 0

    if not train_samples:
        raise RuntimeError(f"[human-opp:{fmt}] no training decisions extracted (replays={n_replays}).")
    if not val_samples:
        val_samples = train_samples[-max(1, len(train_samples) // 10):]

    model = LCTransformerNet(
        **LCTransformerNet.human_opp_kwargs(
            num_species=max(dex.num_species, 1200),
            num_abilities=max(dex.num_abilities, 300),
            num_items=max(dex.num_items, 600),
            num_moves=max(dex.num_moves, 900),
            compact=compact,
        )
    ).to(device)
    print(
        f"[human-opp:{fmt}] training {model.num_parameters():,} params on "
        f"{len(train_samples)} train / {len(val_samples)} val decisions ({n_replays} replays, device={device})",
        flush=True,
    )

    tr_tok, tr_id, tr_gf, tr_m, tr_pf, tr_act, tr_val = _pack(train_samples, device)
    va_tok, va_id, va_gf, va_m, va_pf, va_act, _va_val = _pack(val_samples, device)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    bs = min(max(1, batch_size), len(train_samples))
    best_top1 = 0.0
    best_top2 = 0.0
    best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    for ep in range(1, epochs + 1):
        cur_lr = lr * 0.5 * (1.0 + math.cos(math.pi * (ep - 1) / max(epochs, 1)))
        for pg in opt.param_groups:
            pg["lr"] = max(cur_lr, lr * 0.1)

        model.train()
        perm = torch.randperm(len(train_samples), device=device)
        tot_loss = 0.0
        n_b = 0
        for s in range(0, len(train_samples), bs):
            idx = perm[s:s + bs]
            opt.zero_grad(set_to_none=True)
            out = model(tr_tok[idx], tr_id[idx], tr_gf[idx], tr_m[idx], pair_feats=tr_pf[idx])
            loss_pi = F.cross_entropy(out["policy_logits"], tr_act[idx])
            v_tgt = hl_gauss_targets(tr_val[idx], n_bins=model.n_bins)
            loss_v = -(v_tgt * F.log_softmax(out["value_logits"], dim=-1)).sum(dim=-1).mean()
            loss = loss_pi + 0.25 * loss_v
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot_loss += float(loss.item())
            n_b += 1

        model.eval()
        with torch.inference_mode():
            v_logits = model(va_tok, va_id, va_gf, va_m, pair_feats=va_pf)["policy_logits"]
            top2 = torch.topk(v_logits, k=min(2, v_logits.size(-1)), dim=-1).indices
            top1_acc = float((top2[:, 0] == va_act).float().mean().item())
            top2_acc = float((top2 == va_act.unsqueeze(-1)).any(dim=-1).float().mean().item())
            val_ce = float(F.cross_entropy(v_logits, va_act).item())

        if top1_acc >= best_top1:
            best_top1 = top1_acc
            best_top2 = top2_acc
            best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        print(
            f"[human-opp:{fmt}] ep {ep}/{epochs} loss={tot_loss/max(n_b,1):.4f} "
            f"val_ce={val_ce:.4f} top1={top1_acc*100:.1f}% top2={top2_acc*100:.1f}%",
            flush=True,
        )

    model.load_state_dict(best_sd)
    save_checkpoint(
        model,
        save_path,
        meta={
            "format": fmt,
            "role": "human_opp",
            "arch_version": model.arch_version,
            "obs_version": model.obs_version,
            "replays": n_replays,
            "decisions": len(train_samples) + len(val_samples),
            "top1_acc": round(best_top1, 4),
            "top2_acc": round(best_top2, 4),
        },
    )
    print(f"Saved human opponent model: {save_path} (top1={best_top1*100:.1f}%, top2={best_top2*100:.1f}%)", flush=True)
    return save_path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--format", default="gen4lc")
    ap.add_argument("--urls-json", default="")
    ap.add_argument("--cache-jsonl", default="")
    ap.add_argument("--logs-jsonl", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--max-replays", type=int, default=500)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--device", default=None)
    ap.add_argument("--compact", action="store_true")
    ap.add_argument("--synthetic-fallback", action="store_true")
    ap.add_argument("--skip-if-exists", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    train_human_model(
        fmt=args.format,
        urls_json=Path(args.urls_json) if args.urls_json else None,
        cache_jsonl=Path(args.cache_jsonl) if args.cache_jsonl else None,
        logs_jsonl=Path(args.logs_jsonl) if args.logs_jsonl else None,
        out_path=Path(args.out) if args.out else None,
        max_replays=args.max_replays,
        epochs=args.epochs,
        lr=args.lr,
        batch_size=args.batch_size,
        workers=args.workers,
        device_str=args.device,
        compact=args.compact,
        synthetic_fallback=args.synthetic_fallback,
        skip_if_exists=args.skip_if_exists,
        seed=args.seed,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
