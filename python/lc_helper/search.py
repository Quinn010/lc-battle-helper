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
from .setlib import to_id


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


def _sample_action_idx(rng: random.Random, probs: np.ndarray, legal: list[int]) -> int:
    if not legal:
        return 13
    weights = [max(0.0, float(probs[a])) for a in legal]
    tot = sum(weights)
    if tot <= 0.0:
        return rng.choice(legal)
    r = rng.random() * tot
    for a, w in zip(legal, weights):
        r -= w
        if r <= 0.0:
            return a
    return legal[-1]


def _build_opp_mixture(
    tracker: BattleStateTracker,
    w0: lc_sim.Battle,
    opp_idx: int,
    neural_opp_prior: np.ndarray,
    their_acts: list[int],
    col_strat: np.ndarray,
    human_opp_prior: np.ndarray | None = None,
) -> tuple[np.ndarray, dict[str, dict[str, float]]]:
    """Blend neural, human, heuristic, and greedy opponent priors using online-tracked weights."""
    n_act = lc_sim.N_ACTIONS
    h_prior = np.asarray(w0.heuristic_policy(opp_idx), dtype=np.float64)
    g_prior = np.zeros(n_act, dtype=np.float64)
    opp_legal = w0.legal_actions(opp_idx)
    if opp_legal:
        best_h = max(opp_legal, key=lambda a: float(h_prior[a]))
        g_prior[best_h] = 0.70
        rem = 0.30 / max(len(opp_legal), 1)
        for a in opp_legal:
            g_prior[a] += rem

    c_full = np.zeros(n_act, dtype=np.float64)
    for j, a in enumerate(their_acts):
        c_full[a] = float(col_strat[j])

    wts = dict(tracker.opp_model_weights)
    if human_opp_prior is not None and "human" not in wts:
        scaled = {k: v * 0.60 for k, v in wts.items()}
        scaled["human"] = 0.40
        wts = scaled

    mix = (
        float(wts.get("neural", 0.5)) * neural_opp_prior
        + float(wts.get("heuristic", 0.35)) * h_prior
        + float(wts.get("greedy", 0.15)) * g_prior
    )
    if human_opp_prior is not None:
        mix = mix + float(wts.get("human", 0.40)) * human_opp_prior

    # Light blend with 1-ply equilibrium column strategy
    mix = 0.75 * mix + 0.25 * c_full
    s = float(mix.sum())
    if s > 0.0:
        mix /= s

    # Build action-keyed dicts for online next-turn Bayesian update
    op_sp = tracker.active_species.get(tracker.opp_side, "")
    op_moves = tracker.belief.ensure(op_sp).best_spec().get("moves", []) if op_sp else []

    def _key_for(act: int) -> str:
        if act < 4 and act < len(op_moves):
            return op_moves[act].lower().replace(" ", "").replace("-", "")
        if 4 <= act < 9:
            for a, _slot, name in w0.active_bench_slots(opp_idx):
                if a == act:
                    return f"switch{name.lower().replace(' ', '').replace('-', '')}"
        return f"act{act}"

    preds_by_model = {
        "neural": {_key_for(a): float(neural_opp_prior[a]) for a in opp_legal},
        "heuristic": {_key_for(a): float(h_prior[a]) for a in opp_legal},
        "greedy": {_key_for(a): float(g_prior[a]) for a in opp_legal},
    }
    if human_opp_prior is not None:
        preds_by_model["human"] = {_key_for(a): float(human_opp_prior[a]) for a in opp_legal}
    return mix, preds_by_model


def _neural_crn_playouts(
    ev: Evaluator,
    worlds: list[lc_sim.Battle],
    my_idx: int,
    cand_acts: list[int],
    opp_mix: np.ndarray,
    depth: int,
    n_futures: int,
    seed: int,
    opp_human_weight: float = 0.0,
    opp_type: int = 0,
) -> dict[int, float]:
    """Run batched CRN multi-turn play-outs using a NeuralEvaluator (one batch per ply).
    When `ev.human_opp_model` is loaded, blends its predictions on every play-out ply 2..D!
    """
    rng = random.Random(seed)
    opp_idx = 1 - my_idx
    n_w = len(worlds)
    f_world_idx = [f % n_w for f in range(n_futures)]
    f_opp_act = [_sample_action_idx(rng, opp_mix, worlds[f % n_w].legal_actions(opp_idx)) for f in range(n_futures)]
    f_seeds = [rng.getrandbits(63) for _ in range(n_futures)]

    batch = lc_sim.PlayoutBatch(worlds, my_idx, cand_acts, f_opp_act, f_world_idx, f_seeds)
    obs_v = int(getattr(ev, "obs_version", 1))
    use_h_opp = bool(getattr(ev, "has_human_opp", False)) and opp_human_weight > 0.05
    h_obs_v = int(getattr(ev, "human_obs_version", 3))

    for _ply in range(max(0, depth - 1)):
        active_idx, raw_me = batch.encode_active_bytes(my_idx, hidden=True, obs_version=obs_v, opp_type=opp_type)
        n_act = len(active_idx)
        if n_act == 0:
            break
        _, raw_op = batch.encode_active_bytes(opp_idx, hidden=True, obs_version=obs_v, opp_type=0)
        raw_both = tuple(a + b for a, b in zip(raw_me, raw_op))
        pi_both, _, _ = ev.evaluate_batch_bytes(raw_both, 2 * n_act)  # type: ignore[attr-defined]
        pi_me = pi_both[:n_act]
        pi_op = pi_both[n_act:]
        if use_h_opp:
            if h_obs_v == obs_v:
                raw_h = raw_op
            else:
                _, raw_h = batch.encode_active_bytes(opp_idx, hidden=True, obs_version=h_obs_v, opp_type=0)
            pi_h = ev.evaluate_human_opp_batch_bytes(raw_h, n_act)  # type: ignore[attr-defined]
            if pi_h is not None:
                w_h = min(max(opp_human_weight, 0.0), 0.90)
                pi_op = (1.0 - w_h) * pi_op + w_h * pi_h
        a_me = pi_me.argmax(axis=-1).astype(np.uint8).tolist()
        a_op = pi_op.argmax(axis=-1).astype(np.uint8).tolist()
        a0, a1 = (a_me, a_op) if my_idx == 0 else (a_op, a_me)
        remaining = batch.step_active(a0, a1)
        if remaining == 0:
            break

    base_vals, is_done = batch.values()
    vals = np.asarray(base_vals, dtype=np.float64)
    active_idx, raw_leaf = batch.encode_active_bytes(my_idx, hidden=True, obs_version=obs_v, opp_type=opp_type)
    if active_idx:
        _, _, nn_vals = ev.evaluate_batch_bytes(raw_leaf, len(active_idx))  # type: ignore[attr-defined]
        for pos, slot_i in enumerate(active_idx):
            if not is_done[slot_i]:
                vals[slot_i] = float(nn_vals[pos])

    vals_2d = vals.reshape(len(cand_acts), n_futures)
    return {act: float(vals_2d[k].mean()) for k, act in enumerate(cand_acts)}


def analyze_position(
    tracker: BattleStateTracker,
    n_worlds: int = 8,
    rollouts_per_world: int = 2,
    seed: int = 42,
    evaluator: Evaluator | None = None,
    deepen: bool = True,
    playout_depth: int = 8,
    playout_futures: int = 16,
    fast_cpu: bool = True,
) -> dict[str, Any]:
    """Run simultaneous-move 1-ply equilibrium search + batched CRN multi-turn play-outs."""
    t0 = time.perf_counter()
    ev = evaluator or get_evaluator(tracker.fmt)
    rng = random.Random(seed)
    my_idx = 0 if tracker.my_side == "p1" else 1
    opp_idx = 1 - my_idx
    obs_v = int(getattr(ev, "obs_version", 1))
    is_cpu_nn = (ev.mode == "neural" and getattr(getattr(ev, "device", None), "type", "cpu") == "cpu")
    use_fast_cpu = bool(fast_cpu and is_cpu_nn)

    worlds = [tracker.build_world_battle(rng) for _ in range(max(1, n_worlds))]
    w0 = worlds[0]
    my_sp = tracker.active_species.get(tracker.my_side, "")
    my_mon = tracker.sides[tracker.my_side].get(my_sp)
    my_moves = my_mon.moves[:4] if my_mon else []

    op_sp = tracker.active_species.get(tracker.opp_side, "")
    unc_vec = tracker.belief.ensure(op_sp).to_uncertainty_vector() if op_sp else None

    our_acts = w0.legal_actions(my_idx)
    their_acts = w0.legal_actions(opp_idx)
    if tracker.disabled_move_ids or (tracker.trapped and not tracker.force_switch):
        filtered_acts: list[int] = []
        for a in our_acts:
            if 4 <= a < 9 and tracker.trapped and not tracker.force_switch:
                continue
            if 0 <= a < 4 or 9 <= a < 13:
                slot = a - 9 if a >= 9 else a
                if slot < len(my_moves) and to_id(my_moves[slot]) in tracker.disabled_move_ids:
                    continue
            filtered_acts.append(a)
        our_acts = filtered_acts if filtered_acts else [13]
    if not our_acts:
        our_acts = [13]
    if not their_acts:
        their_acts = [13]

    # Step 1: 1-ply parallel Rust matrix evaluation + Regret Matching (Nash & maximin safety)
    opp_type = 2 if (obs_v >= 3 and getattr(ev, "has_human_opp", False) and tracker.opp_model_weights.get("human", 0.4) >= 0.30) else 0
    our_prior, root_val, opp_prior = ev.evaluate_root(w0, my_idx, uncertainty=unc_vec, opp_type=opp_type)
    human_opp_prior = (
        ev.evaluate_human_opp_root(w0, opp_idx)  # type: ignore[attr-defined]
        if getattr(ev, "has_human_opp", False)
        else None
    )
    opp_cap = 5 if use_fast_cpu else 8
    their_acts = sorted(their_acts, key=lambda a: float(opp_prior[a]), reverse=True)[:opp_cap]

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
    leaf_worlds = worlds[:min(len(worlds), 3)] if use_fast_cpu else worlds
    if collect_obs and obs_v >= 2:
        raw_vals, raw5 = lc_sim.evaluate_matrix_ex(
            leaf_worlds, my_idx, our_acts, their_acts,
            rollouts_per_world=rollouts_per_world,
            seed=seed,
            collect_obs=True,
            obs_version=obs_v,
            opp_type=opp_type,
        )
        if raw5 is not None:
            n_leaf = len(our_acts) * len(their_acts) * len(leaf_worlds)
            _, _, nn_vals = ev.evaluate_batch_bytes(raw5, n_leaf)  # type: ignore[attr-defined]
            mat = nn_vals.reshape(len(our_acts), len(their_acts), len(leaf_worlds)).mean(axis=2)
        else:
            mat = np.asarray(raw_vals, dtype=np.float64).reshape(len(our_acts), len(their_acts))
    else:
        raw_vals, leaf_obs = lc_sim.evaluate_matrix(
            leaf_worlds, my_idx, our_acts, their_acts,
            rollouts_per_world=rollouts_per_world,
            seed=seed,
            collect_obs=collect_obs,
            obs_version=1,
        )
        if collect_obs and leaf_obs is not None:
            tok, ids, gf, am = leaf_obs
            nn_vals = ev.evaluate_leaves(tok, ids, gf, am, raw_vals)
            mat = nn_vals.reshape(len(our_acts), len(their_acts), len(leaf_worlds)).mean(axis=2)
        else:
            mat = np.asarray(raw_vals, dtype=np.float64).reshape(len(our_acts), len(their_acts))

    row_strat, col_strat, game_val = regret_matching(mat, iters=200)

    # Online-weighted opponent mixture (also cached on tracker for next-turn Bayesian update)
    opp_mix, preds_by_model = _build_opp_mixture(
        tracker, w0, opp_idx, opp_prior, their_acts, col_strat, human_opp_prior=human_opp_prior
    )
    tracker.record_opp_predictions(preds_by_model)
    opp_human_w = float(tracker.opp_model_weights.get("human", 0.0))

    # Step 2: Batched CRN Multi-Turn Play-outs + Sequential Halving + Policy Prior Bonus
    playout_scores: dict[int, float] = {}
    if deepen and len(our_acts) > 1 and not tracker.force_switch:
        ev_1ply = {our_acts[i]: float(mat[i] @ col_strat) for i in range(len(our_acts))}
        top6 = set(sorted(our_acts, key=lambda a: ev_1ply[a], reverse=True)[:6])
        # Keep every action with prior >= 0.002 (never prunes 0.3% tactical sacs!) or in top-6 EV
        cands = [a for a in our_acts if float(our_prior[a]) >= 0.002 or a in top6]
        if len(cands) < 2:
            cands = list(our_acts)

        # CPU latency guard for neural play-outs
        eff_depth = playout_depth
        eff_futures = playout_futures
        if use_fast_cpu:
            cands = sorted(cands, key=lambda a: (float(our_prior[a]) * 0.5 + ev_1ply[a] * 0.5), reverse=True)[:4]
            eff_depth = min(eff_depth, 4)
            eff_futures = min(eff_futures, 4)
        elif is_cpu_nn:
            eff_depth = min(eff_depth, 6)
            eff_futures = min(eff_futures, 8)

        f_r1 = max(4, eff_futures // 2)
        f_r2 = max(f_r1, eff_futures)

        # Round 1 across all candidates
        if ev.mode == "neural":
            r1 = _neural_crn_playouts(
                ev, worlds, my_idx, cands, opp_mix, eff_depth, f_r1, seed + 4001,
                opp_human_weight=opp_human_w, opp_type=opp_type,
            )
        else:
            vals1 = lc_sim.rollout_crn_heuristic(worlds, my_idx, cands, opp_mix.tolist(), eff_depth, f_r1, seed + 4001)
            r1 = {a: float(v) for a, v in zip(cands, vals1)}
        playout_scores.update(r1)

        # Sequential Halving: keep top half for Round 2 with full CRN future budget
        n_keep = max(2, (len(cands) + 1) // 2)
        finalists = sorted(cands, key=lambda a: r1[a] + 0.02 * float(our_prior[a]), reverse=True)[:n_keep]
        if len(finalists) >= 2 and f_r2 > f_r1:
            if ev.mode == "neural":
                r2 = _neural_crn_playouts(
                    ev, worlds, my_idx, finalists, opp_mix, eff_depth, f_r2, seed + 8009,
                    opp_human_weight=opp_human_w, opp_type=opp_type,
                )
            else:
                vals2 = lc_sim.rollout_crn_heuristic(worlds, my_idx, finalists, opp_mix.tolist(), eff_depth, f_r2, seed + 8009)
                r2 = {a: float(v) for a, v in zip(finalists, vals2)}
            playout_scores.update(r2)

    ranked_actions = []
    for i, act in enumerate(our_acts):
        kind, label = fmt_act(my_idx, act, is_ours=True)
        ev_1ply = float(mat[i] @ col_strat)
        worst_idx = int(np.argmin(mat[i]))
        _, worst_reply = fmt_act(opp_idx, their_acts[worst_idx], is_ours=False)
        p_val = playout_scores.get(int(act))
        # Blend 1-ply equilibrium with multi-turn CRN play-out + small prior bonus for wrong-model safety
        if p_val is not None:
            ev_final = 0.65 * p_val + 0.35 * ev_1ply
            sort_score = ev_final + 0.02 * float(our_prior[act])
        else:
            ev_final = ev_1ply
            sort_score = ev_1ply
        ranked_actions.append({
            "action": int(act),
            "kind": kind,
            "label": label,
            "win_pct": round(ev_final * 100.0, 1),
            "playout_win_pct": round(p_val * 100.0, 1) if p_val is not None else None,
            "nash_pct": round(float(row_strat[i]) * 100.0, 1),
            "worst_case_pct": round(float(mat[i, worst_idx]) * 100.0, 1),
            "worst_reply": worst_reply,
            "prior_pct": round(float(our_prior[act]) * 100.0, 1),
            "_sort": sort_score,
        })

    if playout_scores:
        ranked_actions.sort(key=lambda x: (x["_sort"], x["nash_pct"]), reverse=True)
    else:
        ranked_actions.sort(key=lambda x: (x["nash_pct"], x["win_pct"]), reverse=True)
    for item in ranked_actions:
        item.pop("_sort", None)

    dt_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    top_win_pct = ranked_actions[0]["win_pct"] if ranked_actions else round(game_val * 100.0, 1)

    return {
        "format": tracker.fmt,
        "gen": tracker.gen,
        "turn": tracker.turn,
        "my_side": tracker.my_side,
        "engine_mode": f"{ev.mode}+search",
        "arch_version": int(getattr(ev, "arch_version", 0)),
        "latency_ms": dt_ms,
        "win_pct": top_win_pct if playout_scores else round(game_val * 100.0, 1),
        "root_win_pct": round(root_val * 100.0, 1),
        "worlds": len(worlds),
        "actions": ranked_actions,
        "damage_matrix": compute_damage_matrix(tracker),
        "opponent_intel": tracker.opponent_intel(),
        "opp_model_weights": {k: round(float(v), 3) for k, v in tracker.opp_model_weights.items()},
        "field": {
            "weather": tracker.weather,
            "terrain": tracker.terrain,
            "trick_room_turns": tracker.trick_room_turns,
            "our_side": dict(tracker.side_conds[tracker.my_side]),
            "opp_side": dict(tracker.side_conds[tracker.opp_side]),
        },
        "force_switch": tracker.force_switch,
    }
