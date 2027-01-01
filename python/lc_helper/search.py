"""
Simultaneous-move equilibrium search for Gen 3-8 LC (Hog Clanker / Wolfe_Alt6767 / mikumiku37 style):
  1. Sample W worlds from TeamBelief (proven Lv. 5 spreads, items, abilities, unrevealed bench).
  2. Evaluate (our legal actions x opp plausible actions) payoff matrix in parallel via Rust lc_sim.
  3. Solve the matrix via Regret Matching to compute Nash equilibrium mix, expected win %,
     worst-case (maximin) win %, and top opponent counterplay per action.
  4. Attach exact Lv. 5 damage roll matrices (ours vs foe & foe vs ours).
"""

from __future__ import annotations

import random
import time
from typing import Any

import numpy as np

import lc_sim

from .evaluator import Evaluator, get_evaluator
from .protocol import BattleStateTracker


def regret_matching(payoff: np.ndarray, iters: int = 200) -> tuple[np.ndarray, np.ndarray, float]:
    """Solve 2-player zero-sum matrix game (row wants MAX, col wants MIN).
    Returns (row_strategy, col_strategy, game_value).
    """
    n_r, n_c = payoff.shape
    if n_r == 1:
        col_i = int(np.argmin(payoff[0]))
        c_strat = np.zeros(n_c, dtype=np.float64)
        c_strat[col_i] = 1.0
        return np.ones(1, dtype=np.float64), c_strat, float(payoff[0, col_i])
    if n_c == 1:
        row_i = int(np.argmax(payoff[:, 0]))
        r_strat = np.zeros(n_r, dtype=np.float64)
        r_strat[row_i] = 1.0
        return r_strat, np.ones(1, dtype=np.float64), float(payoff[row_i, 0])

    r_regret = np.zeros(n_r, dtype=np.float64)
    c_regret = np.zeros(n_c, dtype=np.float64)
    r_sum = np.zeros(n_r, dtype=np.float64)
    c_sum = np.zeros(n_c, dtype=np.float64)

    for _ in range(iters):
        rp = np.maximum(r_regret, 0.0)
        r_strat = rp / rp.sum() if rp.sum() > 0 else np.full(n_r, 1.0 / n_r)
        cp = np.maximum(c_regret, 0.0)
        c_strat = cp / cp.sum() if cp.sum() > 0 else np.full(n_c, 1.0 / n_c)

        r_sum += r_strat
        c_sum += c_strat

        row_ev = payoff @ c_strat
        col_ev = r_strat @ payoff
        val = float(r_strat @ row_ev)

        r_regret += row_ev - val
        c_regret += val - col_ev

    r_final = r_sum / max(r_sum.sum(), 1e-12)
    c_final = c_sum / max(c_sum.sum(), 1e-12)
    game_val = float(r_final @ payoff @ c_final)
    return r_final, c_final, game_val


def action_label(battle: lc_sim.Battle, side: int, action: int) -> tuple[str, str]:
    """Return (kind, display_label) for an action index 0..13."""
    if action == 13:
        return "move", "Struggle"
    if action < 4 or (9 <= action < 13):
        use_z = action >= 9
        slot = action - 9 if use_z else action
        # Read move name from tracker side when available
        return ("zmove" if use_z else "move"), f"Move {slot+1}"
    if 4 <= action < 9:
        for a, _slot, name in battle.active_bench_slots(side):
            if a == action:
                return "switch", f"Switch: {name}"
    return "move", f"Act {action}"


def compute_damage_matrix(tracker: BattleStateTracker) -> dict[str, Any]:
    """Compute exact Lv. 5 damage roll ranges & KO% for both active Pokemon."""
    my_sp = tracker.active_species.get(tracker.my_side, "")
    op_sp = tracker.active_species.get(tracker.opp_side, "")
    my_mon = tracker.sides[tracker.my_side].get(my_sp)
    op_mon = tracker.sides[tracker.opp_side].get(op_sp)
    if not my_mon or not op_mon:
        return {"ours_vs_foe": [], "foe_vs_ours": []}

    our_spec = tracker._mon_state_to_spec(my_mon, is_ours=True)
    opp_belief = tracker.belief.ensure(op_sp)
    opp_best = opp_belief.best_spec()
    opp_hp_frac = 0.0 if op_mon.fainted else (op_mon.hp_cur / max(op_mon.hp_max, 1))
    opp_maxhp = int(opp_best["stats"]["hp"])
    opp_curhp = max(1, int(round(opp_maxhp * opp_hp_frac))) if opp_hp_frac > 0 else 0
    opp_dict = {
        **opp_best,
        "status": op_mon.status,
        "boosts": dict(op_mon.boosts),
        "cur_hp": opp_curhp,
    }
    my_maxhp = int(my_mon.stats.get("hp", our_spec.get("cur_hp") or 20)) if not my_mon.pixel_mode else 20
    my_curhp = my_mon.hp_cur if not my_mon.pixel_mode and my_mon.hp_max <= 45 else int(round(my_maxhp * my_mon.hp_cur / max(my_mon.hp_max, 1)))
    our_dict = {**our_spec, "cur_hp": max(0, my_curhp)}

    f_ours = tracker._current_field_dict(tracker.opp_side)
    f_foe = tracker._current_field_dict(tracker.my_side)

    ours_vs_foe = []
    for mv in my_mon.moves[:4]:
        info = tracker.lib.move_info(mv)
        if info.get("category") == "Status":
            continue
        rolls = lc_sim.calc_damage_rolls(tracker.lib.rust_dex, our_dict, opp_dict, mv, f_ours)
        mn, mx = int(min(rolls)), int(max(rolls))
        ko_cnt = sum(1 for r in rolls if r >= opp_curhp) if opp_curhp > 0 else 16
        ours_vs_foe.append({
            "move": mv,
            "type": info.get("type", "Normal"),
            "min_dmg": mn,
            "max_dmg": mx,
            "min_pct": round(100.0 * mn / max(opp_maxhp, 1), 1),
            "max_pct": round(100.0 * mx / max(opp_maxhp, 1), 1),
            "ko_chance": round(100.0 * ko_cnt / 16.0, 1),
            "rolls": rolls,
        })
    ours_vs_foe.sort(key=lambda x: x["max_pct"], reverse=True)

    foe_vs_ours = []
    foe_moves = opp_best.get("moves", [])
    for mv in foe_moves[:4]:
        info = tracker.lib.move_info(mv)
        if info.get("category") == "Status":
            continue
        rolls = lc_sim.calc_damage_rolls(tracker.lib.rust_dex, opp_dict, our_dict, mv, f_foe)
        mn, mx = int(min(rolls)), int(max(rolls))
        ko_cnt = sum(1 for r in rolls if r >= my_curhp) if my_curhp > 0 else 16
        revealed = any(m.lower() == mv.lower() for m in opp_belief.revealed_moves)
        foe_vs_ours.append({
            "move": mv,
            "type": info.get("type", "Normal"),
            "revealed": revealed,
            "min_dmg": mn,
            "max_dmg": mx,
            "min_pct": round(100.0 * mn / max(my_maxhp, 1), 1),
            "max_pct": round(100.0 * mx / max(my_maxhp, 1), 1),
            "ko_chance": round(100.0 * ko_cnt / 16.0, 1),
            "rolls": rolls,
        })
    foe_vs_ours.sort(key=lambda x: x["max_pct"], reverse=True)

    return {
        "ours_vs_foe": ours_vs_foe,
        "foe_vs_ours": foe_vs_ours,
        "opp_assumed": {
            "species": opp_best["species"],
            "item": opp_best["item"],
            "ability": opp_best["ability"],
            "nature": opp_best["nature"],
            "hp": opp_maxhp,
        },
        "our_hp": {"cur": my_curhp, "max": my_maxhp},
    }


def analyze_position(
    tracker: BattleStateTracker,
    n_worlds: int = 8,
    rollouts_per_world: int = 2,
    seed: int = 42,
    evaluator: Evaluator | None = None,
    deepen: bool = True,
) -> dict[str, Any]:
    """Run full simultaneous-move LC analysis for the current tracked position."""
    t0 = time.perf_counter()
    ev = evaluator or get_evaluator(tracker.fmt)
    rng = random.Random(seed)
    my_idx = 0 if tracker.my_side == "p1" else 1

    worlds = [tracker.build_world_battle(rng) for _ in range(max(1, n_worlds))]
    w0 = worlds[0]
    my_sp = tracker.active_species.get(tracker.my_side, "")
    my_mon = tracker.sides[tracker.my_side].get(my_sp)
    my_moves = my_mon.moves[:4] if my_mon else []

    op_sp = tracker.active_species.get(tracker.opp_side, "")
    unc_vec = tracker.belief.ensure(op_sp).to_uncertainty_vector() if op_sp else None

    our_acts = w0.legal_actions(my_idx)
    their_acts = w0.legal_actions(1 - my_idx)
    if not our_acts:
        our_acts = [13]
    if not their_acts:
        their_acts = [13]

    # Prune opponent replies to top 8 by root evaluator prior
    our_prior, root_val, opp_prior = ev.evaluate_root(w0, my_idx, uncertainty=unc_vec)
    their_acts = sorted(their_acts, key=lambda a: float(opp_prior[a]), reverse=True)[:8]

    def fmt_act(side_idx: int, act: int, is_ours: bool) -> tuple[str, str]:
        if act == 13:
            return "move", "Struggle"
        if act < 4 or (9 <= act < 13):
            use_z = act >= 9
            slot = act - 9 if use_z else act
            if is_ours and slot < len(my_moves):
                return ("zmove" if use_z else "move"), (f"Z-{my_moves[slot]}" if use_z else my_moves[slot])
            elif not is_ours and op_sp:
                op_best = tracker.belief.ensure(op_sp).best_spec().get("moves", [])
                if slot < len(op_best):
                    return ("zmove" if use_z else "move"), (f"Z-{op_best[slot]}" if use_z else op_best[slot])
        return action_label(w0, side_idx, act)

    collect_obs = (ev.mode == "neural")
    raw_vals, leaf_obs = lc_sim.evaluate_matrix(
        worlds, my_idx, our_acts, their_acts,
        rollouts_per_world=rollouts_per_world,
        seed=seed,
        collect_obs=collect_obs,
    )
    if collect_obs and leaf_obs is not None:
        tok, ids, gf, am = leaf_obs
        nn_vals = ev.evaluate_leaves(tok, ids, gf, am, raw_vals)
        # Reshape [n_ours * n_theirs, n_worlds] -> average over worlds
        n_o, n_t = len(our_acts), len(their_acts)
        mat = nn_vals.reshape(n_o, n_t, len(worlds)).mean(axis=2)
    else:
        mat = np.asarray(raw_vals, dtype=np.float64).reshape(len(our_acts), len(their_acts))

    row_strat, col_strat, game_val = regret_matching(mat, iters=200)

    # Selective 2-ply deepening on top contending (our_act, their_act) pairs
    if deepen and len(our_acts) > 1 and len(their_acts) > 1 and not tracker.force_switch:
        top_o = sorted(range(len(our_acts)), key=lambda i: (row_strat[i], float(mat[i] @ col_strat)), reverse=True)[:3]
        top_t = sorted(range(len(their_acts)), key=lambda j: (col_strat[j], -float(row_strat @ mat[:, j])), reverse=True)[:3]
        d_worlds = worlds[:min(3, len(worlds))]
        for oi in top_o:
            for ti in top_t:
                a_our = our_acts[oi]
                a_opp = their_acts[ti]
                d_vals = []
                for wi, w in enumerate(d_worlds):
                    b2 = w.clone_battle()
                    a0, a1 = (a_our, a_opp) if my_idx == 0 else (a_opp, a_our)
                    done, _, _ = b2.step(a0, a1, seed=seed + 1009 + oi * 31 + ti * 7 + wi)
                    if done or b2.winner is not None:
                        d_vals.append(float(b2.heuristic_value(my_idx)))
                        continue
                    sub_o = b2.legal_actions(my_idx)[:4]
                    sub_t = b2.legal_actions(1 - my_idx)[:4]
                    if sub_o and sub_t:
                        sv, _ = lc_sim.evaluate_matrix([b2], my_idx, sub_o, sub_t, rollouts_per_world=1, seed=seed + 2027 + wi, collect_obs=False)
                        smat = np.asarray(sv, dtype=np.float64).reshape(len(sub_o), len(sub_t))
                        _, _, s_gv = regret_matching(smat, iters=60)
                        d_vals.append(s_gv)
                    else:
                        d_vals.append(float(b2.heuristic_value(my_idx)))
                if d_vals:
                    # Blend 60% 1-ply value + 40% 2-ply lookahead for stability
                    mat[oi, ti] = 0.6 * mat[oi, ti] + 0.4 * float(np.mean(d_vals))
        row_strat, col_strat, game_val = regret_matching(mat, iters=200)

    ranked_actions = []
    for i, act in enumerate(our_acts):
        kind, label = fmt_act(my_idx, act, is_ours=True)
        ev_val = float(mat[i] @ col_strat)
        worst_idx = int(np.argmin(mat[i]))
        _, worst_reply = fmt_act(1 - my_idx, their_acts[worst_idx], is_ours=False)
        ranked_actions.append({
            "action": int(act),
            "kind": kind,
            "label": label,
            "win_pct": round(ev_val * 100.0, 1),
            "nash_pct": round(float(row_strat[i]) * 100.0, 1),
            "worst_case_pct": round(float(mat[i, worst_idx]) * 100.0, 1),
            "worst_reply": worst_reply,
            "prior_pct": round(float(our_prior[act]) * 100.0, 1),
        })

    ranked_actions.sort(key=lambda x: (x["nash_pct"], x["win_pct"]), reverse=True)
    dt_ms = round((time.perf_counter() - t0) * 1000.0, 1)

    return {
        "format": tracker.fmt,
        "gen": tracker.gen,
        "turn": tracker.turn,
        "my_side": tracker.my_side,
        "engine_mode": f"{ev.mode}+search",
        "latency_ms": dt_ms,
        "win_pct": round(game_val * 100.0, 1),
        "root_win_pct": round(root_val * 100.0, 1),
        "worlds": len(worlds),
        "actions": ranked_actions,
        "damage_matrix": compute_damage_matrix(tracker),
        "opponent_intel": tracker.opponent_intel(),
        "field": {
            "weather": tracker.weather,
            "terrain": tracker.terrain,
            "trick_room_turns": tracker.trick_room_turns,
            "our_side": dict(tracker.side_conds[tracker.my_side]),
            "opp_side": dict(tracker.side_conds[tracker.opp_side]),
        },
        "force_switch": tracker.force_switch,
    }
