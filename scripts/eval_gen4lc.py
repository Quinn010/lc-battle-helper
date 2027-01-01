#!/usr/bin/env python3
"""
Comprehensive evaluation suite for trained Gen 4 LC (`gen4lc_v2.pt`) checkpoint:
  1. Head-to-head strength on held-out val teams:
       - gen4lc_v2 (raw policy) vs 0-ply Rust Heuristic (200 games)
       - gen4lc_v2 (raw policy) vs 1-ply Rust Regret-Matching Search Bot (200 games)
       - gen4lc_v2 (raw policy) vs gen4lc_best.pt (v1) (200 games)
       - gen4lc_v2 + CRN Play-out Search vs gen4lc_v2 raw policy (80 paired games)
  2. Real human DPP LC replay agreement (fetches public gen4lc replays if network allows)
  3. 5 classic Gen 4 LC tactical sanity positions + CPU latency benchmark (fast vs deep)
"""

from __future__ import annotations

import argparse
import math
import random
import sys
import time
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "python"))

import lc_sim
from lc_helper.evaluator import NeuralEvaluator
from lc_helper.protocol import BattleStateTracker
from lc_helper.search import _neural_crn_playouts, analyze_position
from lc_helper.setlib import to_id
from training.teams import load_team_pool
from training.train_ppo import (
    evaluate_vs_heuristic,
    evaluate_vs_model,
    evaluate_vs_search_bot,
)


def _se_elo(wr: float, n: int) -> tuple[float, float]:
    se = math.sqrt(max(wr * (1.0 - wr), 1e-6) / max(n, 1))
    clamped = min(max(wr, 0.005), 0.995)
    elo = 400.0 * math.log10(clamped / (1.0 - clamped))
    return se, elo


def _run_crn_vs_raw(
    ev_v2: NeuralEvaluator,
    dex: lc_sim.Dex,
    val_teams: list[list[dict[str, Any]]],
    n_games: int = 80,
    depth: int = 6,
    futures: int = 8,
    seed: int = 31415,
) -> tuple[int, int, int]:
    rng = random.Random(seed)
    wins = 0
    losses = 0
    ties = 0
    for g in range(n_games):
        ta = rng.choice(val_teams)
        tb = rng.choice(val_teams)
        b = lc_sim.Battle(dex, ta, tb)
        for t in range(100):
            if b.winner is not None:
                break
            l0 = b.legal_actions(0)
            l1 = b.legal_actions(1)
            if len(l0) <= 1:
                a0 = int(l0[0]) if l0 else 13
            else:
                our_p, _, opp_p = ev_v2.evaluate_root(b, 0)
                cands = sorted(l0, key=lambda a: float(our_p[a]), reverse=True)[:4]
                if len(cands) <= 1:
                    a0 = cands[0]
                else:
                    sc = _neural_crn_playouts(
                        ev_v2, [b], 0, cands, opp_p, depth=depth, n_futures=futures, seed=seed + g * 997 + t
                    )
                    a0 = max(cands, key=lambda a: sc[a] + 0.02 * float(our_p[a]))
            if len(l1) <= 1:
                a1 = int(l1[0]) if l1 else 13
            else:
                p1, _, _ = ev_v2.evaluate_root(b, 1)
                a1 = int(max(l1, key=lambda a: float(p1[a])))
            b.step(a0, a1, seed=seed + g * 10007 + t * 31)
        if b.winner == 0:
            wins += 1
        elif b.winner == 1:
            losses += 1
        else:
            ties += 1
        if (g + 1) % 10 == 0 or (g + 1) == n_games:
            print(f"  [crn {g+1}/{n_games}] W-L-T={wins}-{losses}-{ties}", flush=True)
    return wins, losses, ties


def _eval_human_replays(ev_v2: NeuralEvaluator, max_replays: int = 12) -> None:
    print("\n=== 2. Real Human DPP LC Replay Agreement ===")
    try:
        with httpx.Client(timeout=10.0) as client:
            r = client.get("https://replay.pokemonshowdown.com/search.json?format=gen4lc")
            r.raise_for_status()
            items = r.json()[:max_replays]
    except Exception as exc:
        print(f"[skip] Could not fetch Showdown replays (network unavailable): {exc}")
        return

    if not items:
        print("[skip] No gen4lc replays returned.")
        return

    top1_pri = 0
    top2_pri = 0
    top1_srch = 0
    top2_srch = 0
    total = 0
    fetched = 0
    for it in items:
        rid = it.get("id")
        if not rid:
            continue
        try:
            with httpx.Client(timeout=10.0) as client:
                rj = client.get(f"https://replay.pokemonshowdown.com/{rid}.json")
                rj.raise_for_status()
                log = rj.json().get("log", "")
        except Exception:
            continue
        if not log:
            continue
        fetched += 1
        lines = [ln.strip() for ln in log.splitlines() if ln.strip().startswith("|")]
        tracker = BattleStateTracker("gen4lc", "p1")
        pre = []
        for ln in lines:
            if ln.startswith("|turn|"):
                break
            pre.append(ln)
        tracker.prescan_own_team_from_replay(lines)
        tracker.sync_log(pre)

        cur_lines: list[str] = []
        cur_turn = 0
        played_p1 = ""
        fainted_p1 = False
        for ln in lines:
            if ln.startswith("|turn|"):
                if cur_turn > 0 and played_p1 and tracker.active_species.get("p1") and tracker.active_species.get("p2"):
                    res = analyze_position(tracker, n_worlds=2, rollouts_per_world=1, evaluator=ev_v2, deepen=False, fast_cpu=True)
                    srch_acts = res["actions"]
                    pri_acts = sorted(srch_acts, key=lambda a: a["prior_pct"], reverse=True)
                    if pri_acts:
                        total += 1
                        pid = to_id(played_p1)
                        if to_id(pri_acts[0]["label"]) == pid:
                            top1_pri += 1
                            top2_pri += 1
                        elif len(pri_acts) >= 2 and to_id(pri_acts[1]["label"]) == pid:
                            top2_pri += 1
                        if to_id(srch_acts[0]["label"]) == pid:
                            top1_srch += 1
                            top2_srch += 1
                        elif len(srch_acts) >= 2 and to_id(srch_acts[1]["label"]) == pid:
                            top2_srch += 1
                    tracker.sync_log(tracker._raw_log_lines + cur_lines)
                elif cur_lines:
                    tracker.sync_log(tracker._raw_log_lines + cur_lines)
                cur_turn += 1
                cur_lines = [ln]
                played_p1 = ""
                fainted_p1 = False
            else:
                cur_lines.append(ln)
                if ln.startswith("|faint|p1a:"):
                    fainted_p1 = True
                elif ln.startswith("|move|p1a:"):
                    ps = ln.split("|")
                    if len(ps) >= 4:
                        played_p1 = ps[3].strip()
                elif ln.startswith("|switch|p1a:") and not fainted_p1 and not played_p1:
                    ps = ln.split("|")
                    if len(ps) >= 4:
                        sp = tracker.lib.canonical_species(ps[3].split(",")[0].strip())
                        played_p1 = f"Switch: {sp}"
    if total == 0:
        print(f"Fetched {fetched} replays, 0 evaluable p1 decisions.")
        return
    print(f"Replays fetched: {fetched} | Decisions evaluated: {total}")
    print(f"Policy Top-1 / Top-2 agreement: {top1_pri}/{total} ({100.0*top1_pri/total:.1f}%) / {top2_pri}/{total} ({100.0*top2_pri/total:.1f}%)")
    print(f"Search Top-1 / Top-2 agreement: {top1_srch}/{total} ({100.0*top1_srch/total:.1f}%) / {top2_srch}/{total} ({100.0*top2_srch/total:.1f}%)")


def _classic_positions() -> list[tuple[str, list[str], dict[str, Any]]]:
    def _mk_req(active_sp: str, hp_str: str, stats: dict[str, int], moves: list[tuple[str, int]], item: str, ability: str, bench: list[tuple[str, str, str, list[str]]] | None = None):
        pkmn = [{
            "details": f"{active_sp}, L5",
            "condition": hp_str,
            "active": True,
            "stats": stats,
            "moves": [to_id(m) for m, _ in moves],
            "item": item,
            "ability": ability,
        }]
        for bsp, bhp, bit, bmvs in (bench or []):
            pkmn.append({
                "details": f"{bsp}, L5",
                "condition": bhp,
                "active": False,
                "stats": {"atk": 14, "def": 13, "spa": 12, "spd": 12, "spe": 15},
                "moves": [to_id(m) for m in bmvs],
                "item": bit,
                "ability": "",
            })
        return {
            "active": [{"moves": [{"move": m, "pp": pp} for m, pp in moves]}],
            "side": {"id": "p1", "pokemon": pkmn},
        }

    std_bench = [
        ("Bronzor", "25/25", "oranberry", ["Stealth Rock", "Psychic", "Earthquake", "Hypnosis"]),
        ("Munchlax", "30/30", "oranberry", ["Return", "Pursuit", "Earthquake", "Rest"]),
        ("Chinchou", "24/24", "choicescarf", ["Hydro Pump", "Thunderbolt", "Ice Beam", "Hidden Power Ground"]),
        ("Machop", "23/23", "oranberry", ["Dynamic Punch", "Payback", "Bullet Punch", "Ice Punch"]),
        ("Stunky", "24/24", "oranberry", ["Pursuit", "Sucker Punch", "Explosion", "Crunch"]),
    ]

    def _with_six(lead_sp: str, key_bench: list[tuple[str, str, str, list[str]]]) -> list[tuple[str, str, str, list[str]]]:
        used = {lead_sp} | {b[0] for b in key_bench}
        out = list(key_bench)
        for tm in std_bench:
            if len(out) >= 5:
                break
            if tm[0] not in used:
                out.append(tm)
                used.add(tm[0])
        return out[:5]

    return [
        (
            "Lead Gligar (Oran) vs Machop",
            ["|gen|4", "|tier|[Gen 4] LC", "|start", "|switch|p1a: Gligar|Gligar, L5|23/23", "|switch|p2a: Machop|Machop, L5|100/100", "|turn|1"],
            _mk_req("Gligar", "23/23", {"atk": 17, "def": 17, "spa": 9, "spd": 13, "spe": 19}, [("Earthquake", 16), ("Aerial Ace", 32), ("Night Slash", 24), ("U-turn", 32)], "oranberry", "hypercutter", _with_six("Gligar", [("Gastly", "19/19", "choicescarf", ["Shadow Ball", "Sludge Bomb", "Trick", "Thunderbolt"])])),
        ),
        (
            "Lead Gastly vs Bronzor (Houndour/Gligar bench)",
            ["|gen|4", "|tier|[Gen 4] LC", "|start", "|switch|p1a: Gastly|Gastly, L5|19/19", "|switch|p2a: Bronzor|Bronzor, L5|100/100", "|turn|1"],
            _mk_req("Gastly", "19/19", {"atk": 9, "def": 9, "spa": 19, "spd": 9, "spe": 17}, [("Shadow Ball", 24), ("Sludge Bomb", 16), ("Substitute", 16), ("Hypnosis", 32)], "lifeorb", "levitate", _with_six("Gastly", [("Houndour", "21/21", "lifeorb", ["Fire Blast", "Dark Pulse", "Sucker Punch", "Pursuit"]), ("Gligar", "23/23", "oranberry", ["Earthquake", "Aerial Ace", "Stealth Rock", "U-turn"])])),
        ),
        (
            "Lead Munchlax vs Gastly (Pursuit/Crunch/Payback)",
            ["|gen|4", "|tier|[Gen 4] LC", "|start", "|switch|p1a: Munchlax|Munchlax, L5|30/30", "|switch|p2a: Gastly|Gastly, L5|100/100", "|turn|1"],
            _mk_req("Munchlax", "30/30", {"atk": 19, "def": 11, "spa": 9, "spd": 18, "spe": 6}, [("Pursuit", 32), ("Return", 32), ("Earthquake", 16), ("Rest", 16)], "oranberry", "thickfat", _with_six("Munchlax", [("Gligar", "23/23", "oranberry", ["Earthquake", "Aerial Ace", "Stealth Rock", "U-turn"])])),
        ),
        (
            "Low-HP Gligar vs Carvanha (Aqua Jet threat)",
            ["|gen|4", "|tier|[Gen 4] LC", "|start", "|switch|p1a: Gligar|Gligar, L5|8/23", "|switch|p2a: Carvanha|Carvanha, L5|100/100", "|turn|6"],
            _mk_req("Gligar", "8/23", {"atk": 17, "def": 17, "spa": 9, "spd": 13, "spe": 19}, [("Earthquake", 16), ("Aerial Ace", 32), ("Quick Attack", 48), ("U-turn", 32)], "oranberry", "hypercutter", _with_six("Gligar", [("Croagunk", "21/21", "oranberry", ["Fake Out", "Vacuum Wave", "Sucker Punch", "Drain Punch"])])),
        ),
        (
            "Houndour (Sucker Punch/Pursuit/Fire Blast) vs Abra",
            ["|gen|4", "|tier|[Gen 4] LC", "|start", "|switch|p1a: Houndour|Houndour, L5|21/21", "|switch|p2a: Abra|Abra, L5|100/100", "|turn|3"],
            _mk_req("Houndour", "21/21", {"atk": 14, "def": 9, "spa": 18, "spd": 11, "spe": 17}, [("Fire Blast", 8), ("Dark Pulse", 24), ("Sucker Punch", 8), ("Pursuit", 32)], "lifeorb", "flashfire", _with_six("Houndour", [("Gligar", "23/23", "oranberry", ["Earthquake", "Aerial Ace", "Stealth Rock", "U-turn"])])),
        ),
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate gen4lc_v2.pt checkpoint")
    parser.add_argument("--skip-h2h", action="store_true", help="Skip Section 1 head-to-head benchmarks")
    args = parser.parse_args()

    v2_path = ROOT / "checkpoints" / "gen4lc_v2.pt"
    v1_path = ROOT / "checkpoints" / "gen4lc_best.pt"
    if not v2_path.exists():
        print(f"ERROR: Missing {v2_path}", file=sys.stderr)
        return 1

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dex = lc_sim.Dex(str(ROOT / "data" / "dex" / "gen4.json"))
    _, val_teams = load_team_pool("gen4lc")

    ev_v2 = NeuralEvaluator("gen4lc", v2_path, device=str(device))
    print(f"Loaded gen4lc_v2.pt: arch_v{ev_v2.arch_version}, obs_v{ev_v2.obs_version}, params={ev_v2.model.num_parameters():,}, device={device}, meta={ev_v2.meta}")

    if not args.skip_h2h:
        print("\n=== 1. Head-to-Head Strength Suite (held-out val_teams) ===")
        wr_h = evaluate_vs_heuristic(ev_v2.model, dex, val_teams, device, n_games=200, seed=101)
        se_h, elo_h = _se_elo(wr_h, 200)
        print(f"v2 (raw) vs 0-ply Heuristic (200g):       {wr_h*100:5.1f}% +/- {se_h*100:.1f}%  ({elo_h:+.0f} Elo)")

        wr_s = evaluate_vs_search_bot(ev_v2.model, dex, val_teams, device, n_games=200, seed=202)
        se_s, elo_s = _se_elo(wr_s, 200)
        print(f"v2 (raw) vs 1-ply Search Bot (200g):      {wr_s*100:5.1f}% +/- {se_s*100:.1f}%  ({elo_s:+.0f} Elo)")

        if v1_path.exists():
            ev_v1 = NeuralEvaluator("gen4lc", v1_path, device=str(device))
            wr_v1 = evaluate_vs_model(ev_v2.model, ev_v1.model, dex, val_teams, device, n_games=200, seed=303)
            se_v1, elo_v1 = _se_elo(wr_v1, 200)
            print(f"v2 (raw) vs v1 gen4lc_best.pt (200g):     {wr_v1*100:5.1f}% +/- {se_v1*100:.1f}%  ({elo_v1:+.0f} Elo)")
        else:
            print(f"[skip] {v1_path} not found.")

        t0 = time.perf_counter()
        if device.type == "cuda":
            c_games, c_depth, c_futures = 80, 6, 8
        else:
            c_games, c_depth, c_futures = 40, 4, 4
        cw, cl, ct = _run_crn_vs_raw(ev_v2, dex, val_teams, n_games=c_games, depth=c_depth, futures=c_futures, seed=404)
        dt_c = time.perf_counter() - t0
        wr_c = (cw + 0.5 * ct) / max(cw + cl + ct, 1)
        se_c, elo_c = _se_elo(wr_c, cw + cl + ct)
        print(f"v2 + CRN Search vs v2 raw ({c_games}g d{c_depth} f{c_futures}, {dt_c:.1f}s):  {cw}-{cl}-{ct}  {wr_c*100:5.1f}% +/- {se_c*100:.1f}%  ({elo_c:+.0f} Elo)", flush=True)

    _eval_human_replays(ev_v2, max_replays=12)

    print("\n=== 3. Classic Gen 4 LC Tactical Sanity Positions & CPU Latency ===")
    fast_latencies = []
    deep_latencies = []
    for title, log, req in _classic_positions():
        tr = BattleStateTracker("gen4lc", "p1")
        tr.apply_request(req)
        tr.sync_log(log)
        res_fast = analyze_position(tr, n_worlds=6, rollouts_per_world=2, seed=7, evaluator=ev_v2, deepen=True, fast_cpu=True)
        fast_latencies.append(res_fast["latency_ms"])
        res_deep = analyze_position(tr, n_worlds=8, rollouts_per_world=2, seed=7, evaluator=ev_v2, deepen=True, fast_cpu=False)
        deep_latencies.append(res_deep["latency_ms"])

        top3 = ", ".join(
            f"{a['label']} ({a['win_pct']:.1f}% | crn={a['playout_win_pct']} | nash={a['nash_pct']:.0f}% | pri={a['prior_pct']:.0f}%)"
            for a in res_fast["actions"][:3]
        )
        print(f"\n[{title}]")
        print(f"  fast={res_fast['latency_ms']:.1f}ms | deep={res_deep['latency_ms']:.1f}ms | win={res_fast['win_pct']:.1f}% | {res_fast['engine_mode']}")
        print(f"  top3: {top3}")

    print(f"\nCPU Latency Summary: fast avg={np.mean(fast_latencies):.1f}ms (max={np.max(fast_latencies):.1f}ms) | deep avg={np.mean(deep_latencies):.1f}ms (max={np.max(deep_latencies):.1f}ms)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
