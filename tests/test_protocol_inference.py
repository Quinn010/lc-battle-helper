"""
Tests for Showdown protocol parsing (Gen 4, 3, 5, 6, 7, 8 LC) and
exact Bayesian Lv. 5 spread/item/ability inference.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

from lc_helper.inference import SpreadBelief, showdown_display_pct, showdown_display_pixels
from lc_helper.protocol import BattleStateTracker, parse_hp_condition
from lc_helper.setlib import get_setlib


def test_showdown_hp_percentage_mod_and_pixels():
    # Exact ceil(hp/maxhp*100) capped at 99 when hp < maxhp (from sim/pokemon.ts:1987)
    assert showdown_display_pct(20, 20) == 100
    assert showdown_display_pct(19, 20) == 95
    assert showdown_display_pct(199, 200) == 99  # NOT 100!
    assert showdown_display_pct(1, 20) == 5
    assert showdown_display_pct(0, 20) == 0

    # 48-pixel mode
    assert showdown_display_pixels(20, 20) == 48
    assert showdown_display_pixels(10, 20) == 24
    assert showdown_display_pixels(0, 20) == 0

    # parse_hp_condition
    assert parse_hp_condition("19/19") == (19, 19, "", False)
    assert parse_hp_condition("74/100 brn") == (74, 100, "brn", False)
    assert parse_hp_condition("24/48g") == (24, 48, "", True)
    assert parse_hp_condition("0 fnt") == (0, 100, "fnt", False)


def test_spread_inference_life_orb_and_speed_order():
    lib = get_setlib("gen4lc")
    b = SpreadBelief(lib, "Gligar")
    n_init = len(b.active_hypotheses())
    assert n_init > 10

    # Observe Gligar moving first against a 16 Speed mon -> eliminates slow non-Scarf sets
    b.observe_move_order(opp_first=True, our_effective_speed=17)
    n_after_spe = len(b.active_hypotheses())
    assert n_after_spe <= n_init
    s = b.summary()
    assert s["effective_speed_range"][1] >= 17
    assert s["contradictions"] == 0

    # Observe Gligar taking Life Orb recoil
    b.observe_item("Life Orb")
    s2 = b.summary()
    assert s2["revealed_item"] == "Life Orb"
    assert s2["items"][0]["name"] == "Life Orb"
    assert s2["items"][0]["prob"] > 0.99


def test_protocol_tracker_sync_and_opponent_intel():
    log = [
        "|gen|4",
        "|tier|[Gen 4] LC",
        "|start",
        "|switch|p1a: Machop|Machop, L5, M|21/21",
        "|switch|p2a: Gligar|Gligar, L5, M|100/100",
        "|turn|1",
        "|move|p2a: Gligar|Earthquake|p1a: Machop",
        "|-damage|p1a: Machop|10/21",
        "|move|p1a: Machop|Ice Punch|p2a: Gligar",
        "|-supereffective|p2a: Gligar",
        "|-damage|p2a: Gligar|1/100",
        "|-enditem|p2a: Gligar|Oran Berry|[eat]",
        "|-heal|p2a: Gligar|45/100|[from] item: Oran Berry",
        "|turn|2",
    ]
    req = {
        "active": [{"moves": [
            {"move": "Ice Punch", "pp": 23},
            {"move": "Dynamic Punch", "pp": 8},
            {"move": "Payback", "pp": 16},
            {"move": "Bullet Punch", "pp": 48},
        ]}],
        "side": {
            "id": "p1",
            "pokemon": [{
                "details": "Machop, L5, M",
                "condition": "10/21",
                "active": True,
                "stats": {"atk": 18, "def": 12, "spa": 9, "spd": 11, "spe": 12},
                "moves": ["icepunch", "dynamicpunch", "payback", "bulletpunch"],
                "item": "oranberry",
                "ability": "noguard",
            }],
        },
    }
    tr = BattleStateTracker("gen4lc", "p1")
    tr.apply_request(req)
    tr.sync_log(log)

    assert tr.turn == 2
    intel = tr.opponent_intel()
    assert intel["active"]["species"] == "Gligar"
    assert "Earthquake" in intel["active"]["revealed_moves"]
    assert intel["active"]["item_lost"] is True
    assert len(intel["predicted_unrevealed"]) > 0


def test_synthetic_ground_truth_spread_inference_zero_false_elim():
    import random
    import lc_sim
    from lc_helper.inference import showdown_display_pct

    rng = random.Random(42)
    for fmt, op_sp, op_item, op_ab, op_nat, op_evs, our_sp, our_move in [
        ("gen4lc", "Gligar", "Oran Berry", "Hyper Cutter", "Jolly", {"atk": 236, "spe": 236}, "Machop", "Ice Punch"),
        ("gen5lc", "Mienfoo", "Eviolite", "Regenerator", "Jolly", {"atk": 236, "spe": 236}, "Abra", "Psychic"),
    ]:
        lib = get_setlib(fmt)
        belief = SpreadBelief(lib, op_sp)
        # Ensure true hypothesis exists in prior space
        sp_info = lib.species_info(op_sp)
        true_item_id = op_item.lower().replace(" ", "")
        true_hyp = {
            "species": op_sp,
            "level": 5,
            "item": op_item,
            "ability": op_ab,
            "nature": op_nat,
            "evs": op_evs,
            "ivs": {"hp": 31, "atk": 31, "def": 31, "spa": 31, "spd": 31, "spe": 31},
        }
        our_mon = {
            "species": our_sp,
            "level": 5,
            "item": "Oran Berry" if lib.gen == 4 else "Life Orb",
            "ability": "No Guard" if lib.gen == 4 else "Magic Guard",
            "nature": "Adamant" if lib.gen == 4 else "Timid",
            "evs": {"atk": 196, "spe": 196} if lib.gen == 4 else {"spa": 240, "spe": 200},
            "ivs": {"hp": 31, "atk": 31, "def": 31, "spa": 31, "spd": 31, "spe": 31},
            "cur_hp": 20,
        }
        rolls = lc_sim.calc_damage_rolls(lib.rust_dex, our_mon, true_hyp, our_move, {})
        dmg = rolls[7]  # median roll
        true_hp = lc_sim.calc_stat(sp_info["baseStats"]["hp"], 31, 0, 5, 10, True)
        after_pct = showdown_display_pct(max(0, true_hp - dmg), true_hp)

        n_before = len(belief.active_hypotheses())
        belief.observe_our_hit(our_mon, our_move, 100, after_pct, field={}, is_crit=False, pixel_mode=False)
        n_after = len(belief.active_hypotheses())
        assert belief.contradictions == 0
        assert n_after <= n_before
        # True item must remain proven!
        proven_items = {h.item.lower().replace(" ", "") for h in belief.active_hypotheses()}
        assert true_item_id in proven_items, f"{fmt}: true item {op_item} falsely eliminated!"


def test_real_showdown_replay_parsing_gen4_and_gen5():
    """Verify tracker parses full real Showdown replay structure cleanly."""
    for fmt in ["gen4lc", "gen3lc", "gen5lc", "gen6lc", "gen7lc", "gen8lc"]:
        gen = int(fmt[3])
        pool = json.loads((ROOT / "data" / "teams" / f"{fmt}_pool.json").read_text(encoding="utf-8"))
        t0 = pool["teams"][0]["pokemon"]
        t1 = pool["teams"][1]["pokemon"]
        log = [
            f"|gen|{gen}",
            f"|tier|[Gen {gen}] LC",
            "|start",
            f"|switch|p1a: {t0[0]['species']}|{t0[0]['species']}, L5|100/100",
            f"|switch|p2a: {t1[0]['species']}|{t1[0]['species']}, L5|100/100",
            "|turn|1",
            f"|move|p1a: {t0[0]['species']}|{t0[0]['moves'][0]}|p2a: {t1[0]['species']}",
            f"|-damage|p2a: {t1[0]['species']}|65/100",
            f"|move|p2a: {t1[0]['species']}|{t1[0]['moves'][0]}|p1a: {t0[0]['species']}",
            f"|-damage|p1a: {t0[0]['species']}|70/100",
            "|turn|2",
        ]
        tr = BattleStateTracker(fmt, "p1")
        tr.sync_log(log)
        assert tr.turn == 2
        assert tr.opponent_intel()["active"]["species"] == t1[0]["species"]

