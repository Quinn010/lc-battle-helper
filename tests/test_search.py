"""
Tests for simultaneous-move Regret Matching search across all 6 LC generations
and live CPU latency check (< 500 ms).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

from lc_helper.protocol import BattleStateTracker
from lc_helper.search import analyze_position, regret_matching


def test_regret_matching_matching_pennies():
    # Standard zero-sum matching pennies -> equilibrium is (0.5, 0.5)
    payoff = np.array([[1.0, 0.0], [0.0, 1.0]])
    r, c, val = regret_matching(payoff, iters=500)
    assert abs(val - 0.5) < 0.05
    assert abs(r[0] - 0.5) < 0.08
    assert abs(c[0] - 0.5) < 0.08


@pytest.mark.parametrize("fmt,my_sp,my_moves,op_sp,extra", [
    ("gen4lc", "Gligar", ["Earthquake", "Aerial Ace", "Night Slash", "U-turn"], "Gastly", ""),
    ("gen3lc", "Doduo", ["Drill Peck", "Return", "Steel Wing", "Quick Attack"], "Abra", ""),
    ("gen5lc", "Mienfoo", ["High Jump Kick", "U-turn", "Fake Out", "Knock Off"], "Scraggy", ""),
    ("gen6lc", "Pawniard", ["Knock Off", "Iron Head", "Sucker Punch", "Stealth Rock"], "Spritzee", ""),
    ("gen7lc", "Vullaby", ["Brave Bird", "Knock Off", "Heat Wave", "U-turn"], "Mienfoo", ""),
    ("gen8lc", "Grookey", ["Grassy Glide", "Knock Off", "U-turn", "Drain Punch"], "Mareanie", "|-fieldstart|move: Grassy Terrain"),
])
def test_search_all_6_lc_formats_and_latency(fmt: str, my_sp: str, my_moves: list[str], op_sp: str, extra: str):
    gen = int(fmt[3])
    log = [
        f"|gen|{gen}",
        f"|tier|[Gen {gen}] LC",
        "|start",
        f"|switch|p1a: {my_sp}|{my_sp}, L5|22/22",
        f"|switch|p2a: {op_sp}|{op_sp}, L5|100/100",
    ]
    if extra:
        log.append(extra)
    log.append("|turn|1")
    req = {
        "active": [{"moves": [{"move": m, "pp": 16} for m in my_moves]}],
        "side": {
            "id": "p1",
            "pokemon": [{
                "details": f"{my_sp}, L5",
                "condition": "22/22",
                "active": True,
                "stats": {"atk": 16, "def": 12, "spa": 11, "spd": 11, "spe": 17},
                "moves": [m.lower().replace(" ", "") for m in my_moves],
                "item": "oranberry" if gen <= 4 else "eviolite",
                "ability": "",
            }],
        },
    }
    tr = BattleStateTracker(fmt, "p1")
    tr.apply_request(req)
    tr.sync_log(log)

    from lc_helper.evaluator import get_evaluator
    ev = get_evaluator(fmt)
    # Warm up PyTorch CPU thread pool once (1-ply + play-outs) so cold startup does not flake the 500ms assertion
    analyze_position(tr, n_worlds=2, rollouts_per_world=1, seed=7, evaluator=ev, deepen=True)

    res = analyze_position(tr, n_worlds=6, rollouts_per_world=2, seed=7, evaluator=ev)
    assert res["format"] == fmt
    assert 0.0 <= res["win_pct"] <= 100.0
    assert len(res["actions"]) >= 4
    assert res["damage_matrix"]["ours_vs_foe"]
    assert res["latency_ms"] < 500.0, f"{fmt} search too slow: {res['latency_ms']} ms"


def test_online_opp_model_weights_update():
    tr = BattleStateTracker("gen4lc", "p1")
    tr.sync_log([
        "|gen|4",
        "|tier|[Gen 4] LC",
        "|start",
        "|switch|p1a: Gligar|Gligar, L5|23/23",
        "|switch|p2a: Machop|Machop, L5|100/100",
        "|turn|1",
    ])
    w_before = dict(tr.opp_model_weights)
    tr.record_opp_predictions({
        "neural": {"dynamicpunch": 0.90},
        "heuristic": {"dynamicpunch": 0.10},
        "greedy": {"dynamicpunch": 0.10},
    })
    tr.sync_log(tr._raw_log_lines + ["|move|p2a: Machop|Dynamic Punch|p1a: Gligar"])
    assert tr.opp_model_weights["neural"] > w_before["neural"]
    assert abs(sum(tr.opp_model_weights.values()) - 1.0) < 1e-6


def test_disabled_moves_and_trapped_request_filtering():
    tr = BattleStateTracker("gen4lc", "p1")
    req = {
        "active": [{
            "trapped": True,
            "moves": [
                {"move": "Shadow Ball", "id": "shadowball", "pp": 24, "disabled": False},
                {"move": "Sludge Bomb", "id": "sludgebomb", "pp": 16, "disabled": True},
                {"move": "Trick", "id": "trick", "pp": 16, "disabled": True},
                {"move": "Thunderbolt", "id": "thunderbolt", "pp": 24, "disabled": True},
            ],
        }],
        "side": {
            "id": "p1",
            "pokemon": [
                {
                    "details": "Gastly, L5",
                    "condition": "19/19",
                    "active": True,
                    "stats": {"atk": 9, "def": 9, "spa": 19, "spd": 9, "spe": 17},
                    "moves": ["shadowball", "sludgebomb", "trick", "thunderbolt"],
                    "item": "choicescarf",
                    "ability": "levitate",
                },
                {
                    "details": "Gligar, L5",
                    "condition": "23/23",
                    "active": False,
                    "stats": {"atk": 17, "def": 17, "spa": 9, "spd": 13, "spe": 19},
                    "moves": ["earthquake", "aerialace", "nightslash", "uturn"],
                    "item": "oranberry",
                    "ability": "hypercutter",
                },
            ],
        },
    }
    tr.apply_request(req)
    tr.sync_log([
        "|gen|4",
        "|tier|[Gen 4] LC",
        "|start",
        "|switch|p1a: Gastly|Gastly, L5|19/19",
        "|switch|p2a: Machop|Machop, L5|100/100",
        "|turn|2",
    ])
    assert tr.trapped is True
    assert tr.disabled_move_ids == {"sludgebomb", "trick", "thunderbolt"}

    res = analyze_position(tr, n_worlds=4, rollouts_per_world=1, seed=11, deepen=False)
    labels = [a["label"] for a in res["actions"]]
    assert labels == ["Shadow Ball"], f"Expected only Shadow Ball, got {labels}"
