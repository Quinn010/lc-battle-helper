#!/usr/bin/env python3
"""
Head-to-head benchmark: LC Battle Helper (gen4lc_v2.pt) vs real Foul Play (`pmariglia/poke-engine` MCTS).

Runs N real Gen 4 LC games inside our exact Rust `lc_sim.Battle` simulator:
  - Side 0: LCTransformerNet (raw policy, OR with our batched CRN play-out search via --with-search)
  - Side 1: Real `poke_engine.mcts(...)` (Foul Play's actual Rust MCTS engine, compiled for Gen 4!)
            Given exact full team info by default (strongest possible Foul Play!).

Setup (Colab or local):
  git clone --depth 1 https://github.com/pmariglia/poke-engine.git /tmp/poke-engine
  maturin build --release --manifest-path /tmp/poke-engine/poke-engine-py/Cargo.toml --interpreter "$(which python)" --out /tmp/poke-engine-wheels
  pip install --force-reinstall --no-deps /tmp/poke-engine-wheels/poke_engine-*.whl

Usage:
  python scripts/bench_vs_foul_play.py --ckpt /content/drive/MyDrive/lc-battle-helper/checkpoints/gen4lc_v2.pt --games 1000 --mcts-ms 100 --mcts-iters 2000
"""

from __future__ import annotations

import argparse
import math
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "python"))

import lc_sim
from lc_helper.evaluator import NeuralEvaluator
from lc_helper.search import _neural_crn_playouts
from training.teams import load_team_pool


def _norm(s: str) -> str:
    return "".join(ch for ch in (s or "").lower() if ch.isalnum())


def _build_pe_state(snap: dict[str, Any], pe_mod: Any) -> Any:
    """Convert exact lc_sim.Battle.snapshot() dict into a poke_engine.State (side_one = Foul Play = side 1)."""
    def _build_side(sd: dict[str, Any]) -> Any:
        mons = []
        for m in sd["team"]:
            t0, t1 = m["types"]
            t0 = t0 if t0 and t0 != "typeless" else "normal"
            t1 = t1 if t1 and t1 != "typeless" else "typeless"
            st = m["stats"]
            mvs = [
                pe_mod.Move(id=_norm(mv["id"]) or "tackle", pp=max(0, int(mv["pp"])), disabled=False)
                for mv in m["moves"][:4]
            ]
            while len(mvs) < 4:
                mvs.append(pe_mod.Move(id="none", pp=0, disabled=True))
            ab = _norm(m["ability"]) or "none"
            it = _norm(m["item"]) or "none"
            sp_id = _norm(m["id"]) or "pikachu"
            mons.append(
                pe_mod.Pokemon(
                    id=sp_id,
                    level=int(m["level"]),
                    types=(t0, t1),
                    base_types=(t0, t1),
                    hp=int(m["cur_hp"]),
                    maxhp=max(1, int(m["max_hp"])),
                    ability=ab,
                    base_ability=ab,
                    item=it,
                    nature="serious",
                    evs=(0, 0, 0, 0, 0, 0),
                    attack=int(st[1]),
                    defense=int(st[2]),
                    special_attack=int(st[3]),
                    special_defense=int(st[4]),
                    speed=int(st[5]),
                    status=str(m["status"]),
                    rest_turns=0,
                    sleep_turns=int(m["status_turns"]) if m["status"] == "sleep" else 0,
                    weight_kg=10.0,
                    moves=mvs,
                )
            )
        act_i = int(sd["active"])
        am = sd["team"][act_i]
        bo = am["boosts"]
        vs = set()
        if int(am["sub_hp"]) > 0:
            vs.add("substitute")
        if bool(am["leech_seed"]):
            vs.add("leechseed")
        if int(am["taunt_turns"]) > 0:
            vs.add("taunt")
        if int(am["confused_turns"]) > 0:
            vs.add("confusion")
        vsd = pe_mod.VolatileStatusDurations(
            confusion=int(am["confused_turns"]),
            encore=0,
            lockedmove=0,
            slowstart=0,
            taunt=int(am["taunt_turns"]),
            yawn=0,
        )
        sc = pe_mod.SideConditions(
            spikes=int(sd["spikes"]),
            toxic_spikes=int(sd["toxic_spikes"]),
            stealth_rock=1 if sd["stealth_rock"] else 0,
            sticky_web=1 if sd["sticky_web"] else 0,
            tailwind=int(sd["tailwind_turns"]),
            reflect=int(sd["reflect_turns"]),
            light_screen=int(sd["light_screen_turns"]),
            aurora_veil=int(sd["aurora_veil_turns"]),
        )
        return pe_mod.Side(
            pokemon=mons,
            side_conditions=sc,
            active_index=str(act_i),
            volatile_status_durations=vsd,
            wish=(int(sd["wish_turns"]), int(sd["wish_hp"])),
            volatile_statuses=vs,
            substitute_health=int(am["sub_hp"]),
            attack_boost=int(bo[1]),
            defense_boost=int(bo[2]),
            special_attack_boost=int(bo[3]),
            special_defense_boost=int(bo[4]),
            speed_boost=int(bo[5]),
        )

    w_map = {
        "sunnyday": "sun",
        "raindance": "rain",
        "sandstorm": "sand",
        "hail": "hail",
    }
    w = w_map.get(str(snap["weather"]), "none")
    w_turns = int(snap["weather_turns"])
    if w_turns == 255:
        w_turns = -1
    t = str(snap["terrain"])
    return pe_mod.State(
        side_one=_build_side(snap["sides"][1]),  # Foul Play = side 1
        side_two=_build_side(snap["sides"][0]),  # Our model = side 0
        weather=w,
        weather_turns_remaining=w_turns if w != "none" else 0,
        terrain=t if t in ("electricterrain", "grassyterrain", "mistyterrain", "psychicterrain") else "none",
        terrain_turns_remaining=int(snap["terrain_turns"]) if t != "none" else 0,
        trick_room=int(snap["trick_room_turns"]) > 0,
        trick_room_turns_remaining=int(snap["trick_room_turns"]),
    )


def _map_pe_choice_to_lc_action(choice: str, snap_side1: dict[str, Any], battle: lc_sim.Battle) -> int:
    legal = battle.legal_actions(1)
    if not legal:
        return 13
    if len(legal) == 1:
        return int(legal[0])
    c = (choice or "").strip().lower()
    if c.startswith("switch "):
        target_id = _norm(c[7:])
        for act, slot, name in battle.active_bench_slots(1):
            if act in legal and (_norm(name) == target_id or _norm(snap_side1["team"][slot]["id"]) == target_id):
                return int(act)
    else:
        mv_id = _norm(c)
        act_mon = snap_side1["team"][int(snap_side1["active"])]
        for mi, mv in enumerate(act_mon["moves"][:4]):
            if mi in legal and _norm(mv["id"]) == mv_id:
                return mi
    return int(legal[0])


def _foul_play_action(
    battle: lc_sim.Battle,
    pe_mod: Any,
    mcts_ms: int,
    mcts_iters: int,
    threads: int,
) -> tuple[int, bool]:
    legal = battle.legal_actions(1)
    if not legal:
        return 13, False
    if len(legal) == 1:
        return int(legal[0]), False
    snap = battle.snapshot()
    try:
        pe_state = _build_pe_state(snap, pe_mod)
        res = pe_mod.mcts(pe_state, mcts_ms, mcts_iters, threads)
        if res.s1:
            best = max(res.s1, key=lambda r: r.visits)
            return _map_pe_choice_to_lc_action(best.move_choice, snap["sides"][1], battle), False
    except (KeyboardInterrupt, SystemExit):
        raise
    except BaseException:
        pass
    # Safe fallback if poke-engine rejects a rare Gen 4 edge case
    probs = battle.heuristic_policy(1)
    return int(max(legal, key=lambda a: probs[a])), True


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--format", default="gen4lc")
    ap.add_argument("--ckpt", required=True, help="Path to trained LCTransformerNet checkpoint (.pt)")
    ap.add_argument("--team-pool", default="")
    ap.add_argument("--games", type=int, default=1000)
    ap.add_argument("--mcts-ms", type=int, default=60, help="Foul Play MCTS time budget per turn (ms)")
    ap.add_argument("--mcts-iters", type=int, default=1500, help="Foul Play MCTS iteration cap per turn")
    ap.add_argument("--threads", type=int, default=2, help="poke-engine MCTS threads")
    ap.add_argument("--with-search", action="store_true", help="Enable our batched CRN play-out search on side 0")
    ap.add_argument("--opp-type", type=int, default=-1, help="v3 opp_type flag (-1=auto: 3 for v3, 0 for v1/v2)")
    ap.add_argument("--depth", type=int, default=6)
    ap.add_argument("--futures", type=int, default=8)
    ap.add_argument("--max-turns", type=int, default=120)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default=None)
    ap.add_argument("--log-every", type=int, default=50)
    args = ap.parse_args()

    try:
        import poke_engine as pe_mod
    except ImportError:
        print(
            "ERROR: poke_engine is not installed. Build it first with:\n"
            "  git clone --depth 1 https://github.com/pmariglia/poke-engine.git /tmp/poke-engine\n"
            "  maturin build --release --manifest-path /tmp/poke-engine/poke-engine-py/Cargo.toml --interpreter \"$(which python)\" --out /tmp/poke-engine-wheels\n"
            "  pip install --force-reinstall --no-deps /tmp/poke-engine-wheels/poke_engine-*.whl",
            file=sys.stderr,
        )
        return 1

    gen = int(args.format[3])
    dex = lc_sim.Dex(str(ROOT / "data" / "dex" / f"gen{gen}.json"))
    train_teams, val_teams = load_team_pool(args.format, pool_path=Path(args.team_pool) if args.team_pool else None)
    pool = val_teams if len(val_teams) >= 8 else (val_teams + train_teams)

    dev = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    ev = NeuralEvaluator(args.format, Path(args.ckpt), device=dev)
    eff_opp_type = (3 if ev.obs_version >= 3 else 0) if args.opp_type < 0 else args.opp_type
    print(
        f"[foul-play bench] model={args.ckpt} (arch_v{ev.model.arch_version}, obs_v{ev.obs_version}, opp_type={eff_opp_type}, device={dev}) "
        f"mode={'neural+CRN-search' if args.with_search else 'neural-only'} | "
        f"Foul Play MCTS: {args.mcts_ms}ms / {args.mcts_iters} iters / {args.threads} thr | games={args.games}",
        flush=True,
    )

    rng = random.Random(args.seed)
    wins = 0
    losses = 0
    ties = 0
    fallbacks = 0
    total_turns = 0
    t0 = time.perf_counter()

    for g in range(1, args.games + 1):
        t_a = rng.choice(pool)
        t_b = rng.choice(pool)
        b = lc_sim.Battle(dex, t_a, t_b)

        for turn in range(args.max_turns):
            if b.winner is not None:
                break
            our_legal = b.legal_actions(0)
            if len(our_legal) <= 1:
                a0 = int(our_legal[0]) if our_legal else 13
            elif args.with_search:
                our_p, _, opp_p = ev.evaluate_root(b, 0, opp_type=eff_opp_type)
                cands = sorted(our_legal, key=lambda a: float(our_p[a]), reverse=True)[:4]
                if len(cands) == 1:
                    a0 = cands[0]
                else:
                    scores = _neural_crn_playouts(
                        ev, [b], 0, cands, opp_p,
                        depth=args.depth, n_futures=args.futures, seed=args.seed + g * 1009 + turn,
                        opp_type=eff_opp_type,
                    )
                    a0 = max(cands, key=lambda a: scores[a] + 0.02 * float(our_p[a]))
            else:
                our_p, _, _ = ev.evaluate_root(b, 0, opp_type=eff_opp_type)
                a0 = int(max(our_legal, key=lambda a: float(our_p[a])))

            a1, used_fb = _foul_play_action(b, pe_mod, args.mcts_ms, args.mcts_iters, args.threads)
            if used_fb:
                fallbacks += 1
            b.step(a0, a1, seed=args.seed + g * 10007 + turn * 31)
            total_turns += 1

        w = b.winner
        if w == 0:
            wins += 1
        elif w == 1:
            losses += 1
        else:
            ties += 1

        if g % max(1, args.log_every) == 0 or g == args.games:
            dt = time.perf_counter() - t0
            wr = (wins + 0.5 * ties) / g
            se = math.sqrt(max(wr * (1.0 - wr), 1e-6) / g)
            elo_diff = 400.0 * math.log10(min(max(wr, 0.01), 0.99) / (1.0 - min(max(wr, 0.01), 0.99)))
            print(
                f"[{g:4d}/{args.games}] W-L-T={wins}-{losses}-{ties} | "
                f"score={wr*100:.1f}% +/- {se*100:.1f}% | Elo={elo_diff:+.0f} | "
                f"avg_turns={total_turns/g:.1f} | fp_fallbacks={fallbacks} | "
                f"{dt:.1f}s ({g/max(dt,1e-6):.2f} g/s)",
                flush=True,
            )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
