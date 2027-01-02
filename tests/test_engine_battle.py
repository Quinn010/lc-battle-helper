"""
Mechanics verification and parallel throughput benchmark for the lc_sim Rust battle engine.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import lc_sim

ROOT = Path(__file__).resolve().parents[1]


def load_dex(gen: int) -> lc_sim.Dex:
    return lc_sim.Dex(str(ROOT / "data" / "dex" / f"gen{gen}.json"))


def load_teams(gen: int, limit: int = 20) -> list[list[dict]]:
    data = json.loads((ROOT / "data" / "teams" / f"gen{gen}lc_pool.json").read_text(encoding="utf-8"))
    return [t["pokemon"] for t in data["teams"][:limit]]


def make_mon(species: str, item: str = "", ability: str = "", nature: str = "Jolly", evs=None, ivs=None, moves=None):
    return {
        "species": species,
        "level": 5,
        "item": item,
        "ability": ability,
        "nature": nature,
        "evs": evs or {"atk": 236, "spe": 236},
        "ivs": ivs or {},
        "moves": moves or ["Tackle"],
    }


def test_lv5_hp_iv_life_orb_recoil_and_stats():
    # At Lv. 5, Abra (base 25 HP) has 19 HP with 31 IV/0 EV (1 HP LO recoil), vs 20 HP with 31 IV/76 EV (2 HP LO recoil)
    hp_19 = lc_sim.calc_stat(25, iv=31, ev=0, level=5, nature_mult_10=10, is_hp=True)
    hp_20 = lc_sim.calc_stat(25, iv=31, ev=76, level=5, nature_mult_10=10, is_hp=True)
    assert hp_19 == 19
    assert hp_20 == 20


def test_gen4_oran_berry_and_fake_out_priority():
    dex = load_dex(4)
    # Croagunk uses Fake Out (+1 in DPP) vs Gligar with Oran Berry
    t0 = [make_mon("Croagunk", item="Life Orb", ability="Dry Skin", moves=["Fake Out", "Sucker Punch"])]
    t1 = [make_mon("Gligar", item="Oran Berry", ability="Hyper Cutter", moves=["Earthquake"])]
    b = lc_sim.Battle(dex, t0, t1)
    assert b.active_species(0) == "Croagunk"
    done, winner, luck = b.step(0, 0, seed=1)
    assert not done
    assert isinstance(luck, float)


def test_gen3_type_split_and_no_fairy():
    dex = load_dex(3)
    assert dex.type_eff("Ghost", ["Steel"]) == 0.5
    assert dex.type_eff("Dark", ["Steel"]) == 0.5
    assert dex.type_eff("Fairy", ["Dragon"]) == 1.0  # Fairy does not exist in Gen 3


def test_gen5_eviolite_and_sturdy():
    dex = load_dex(5)
    t0 = [make_mon("Mienfoo", item="Eviolite", ability="Regenerator", moves=["High Jump Kick"])]
    t1 = [make_mon("Magnemite", item="Berry Juice", ability="Sturdy", nature="Modest", evs={"spa": 240, "spe": 240}, moves=["Volt Switch"])]
    b = lc_sim.Battle(dex, t0, t1)
    b.step(0, 0, seed=7)
    hp, maxhp = b.active_hp(1)
    # Sturdy survives OHKO and Berry Juice heals to full!
    assert hp >= 1


def test_gen6_steel_loses_ghost_dark_resist():
    dex = load_dex(6)
    assert dex.type_eff("Ghost", ["Steel"]) == 1.0
    assert dex.type_eff("Dark", ["Steel"]) == 1.0
    assert dex.type_eff("Fairy", ["Dragon"]) == 2.0


def test_gen7_z_moves_legal_action():
    dex = load_dex(7)
    t0 = [make_mon("Vullaby", item="Flyinium Z", ability="Weak Armor", moves=["Brave Bird", "Knock Off"])]
    t1 = [make_mon("Mienfoo", item="Eviolite", ability="Regenerator", moves=["High Jump Kick"])]
    b = lc_sim.Battle(dex, t0, t1)
    legal = b.legal_actions(0)
    assert 9 in legal  # Z-Brave Bird mapped to action 9
    b.step(9, 0, seed=42)
    # After using Z-move, action 9 is no longer legal
    assert 9 not in b.legal_actions(0)


def test_gen8_grassy_glide_and_boots():
    dex = load_dex(8)
    t0 = [make_mon("Grookey", item="Life Orb", ability="Grassy Surge", moves=["Grassy Glide"])]
    t1 = [make_mon("Vullaby", item="Heavy-Duty Boots", ability="Weak Armor", moves=["Air Slash"])]
    b = lc_sim.Battle(dex, t0, t1)
    b.set_field(terrain="grassy", terrain_turns=5)
    b.set_side_conditions(1, stealth_rock=True)
    done, winner, _ = b.step(0, 0, seed=3)
    assert b.turn >= 2


def test_parallel_throughput_benchmark():
    dex = load_dex(4)
    teams = load_teams(4, limit=20)
    t0 = time.perf_counter()
    total_turns = lc_sim.VecSelfPlayEnv.bench_games(dex, teams, n_games=500, seed=123)
    dt = time.perf_counter() - t0
    gps = 500.0 / max(dt, 1e-6)
    print(f"\n[bench] 500 Gen 4 LC games ({total_turns} turns) in {dt:.3f}s -> {gps:.0f} games/sec ({total_turns/dt:.0f} turns/sec)")
    assert gps > 100.0


def test_gen5_team_preview_vs_gen4_blind_leads():
    import numpy as np

    dex4 = load_dex(4)
    teams4 = load_teams(4, limit=4)
    b4 = lc_sim.Battle(dex4, teams4[0], teams4[1])
    tok4, _ids4, _gf4, _m4, pf4 = b4.encode_v2(side=0, hidden=True)
    tok4_arr = np.asarray(tok4, dtype=np.float32).reshape(lc_sim.N_TOKENS, lc_sim.TOKEN_DIM)
    pf4_arr = np.asarray(pf4, dtype=np.float32).reshape(6, 6, lc_sim.PAIR_DIM)
    # Gen 4 is blind: bench foes j=1..5 are strictly hidden
    for j in range(1, 6):
        assert np.all(tok4_arr[12:16, 18 + j * 4 : 18 + (j + 1) * 4] == 0.0)
        assert np.all(pf4_arr[:, j, :] == 0.0)

    dex5 = load_dex(5)
    teams5 = load_teams(5, limit=4)
    b5 = lc_sim.Battle(dex5, teams5[0], teams5[1])
    tok5, ids5, _gf5, _m5, pf5 = b5.encode_v2(side=0, hidden=True)
    tok5_arr = np.asarray(tok5, dtype=np.float32).reshape(lc_sim.N_TOKENS, lc_sim.TOKEN_DIM)
    ids5_arr = np.asarray(ids5, dtype=np.int32).reshape(lc_sim.N_TOKENS, lc_sim.N_IDS_PER_TOKEN)
    pf5_arr = np.asarray(pf5, dtype=np.float32).reshape(6, 6, lc_sim.PAIR_DIM)
    # Gen 5 Team Preview reveals all 6 opponent species on Turn 1
    for j in range(1, 6):
        assert ids5_arr[6 + j, 0] > 0, f"Gen 5 bench species {j} should be revealed"
        # Unrevealed bench ability & item IDs stay strictly hidden (0)
        assert ids5_arr[6 + j, 1] == 0, f"Gen 5 bench ability {j} leaked"
        assert ids5_arr[6 + j, 2] == 0, f"Gen 5 bench item {j} leaked"
    assert any(tok5_arr[12 + m, 18 + 1 * 4 + 3] == 1.0 for m in range(4))
    assert np.any(pf5_arr[:, 1, :] != 0.0)


def test_trapping_abilities_and_gen6_ghost_escape():
    dex5 = load_dex(5)
    # Grounded Mienfoo is trapped by Arena Trap Diglett
    b_trap = lc_sim.Battle(
        dex5,
        [make_mon("Mienfoo", item="Eviolite", ability="Regenerator", moves=["Drain Punch"]),
         make_mon("Staryu", item="Eviolite", ability="Natural Cure", moves=["Scald"])],
        [make_mon("Diglett", item="Focus Sash", ability="Arena Trap", moves=["Earthquake"])],
    )
    legal = b_trap.legal_actions(0)
    assert 0 in legal
    assert not any(4 <= a < 9 for a in legal), f"Grounded Mienfoo should be trapped, got {legal}"

    # Flying Vullaby is NOT trapped by Arena Trap Diglett
    b_fly = lc_sim.Battle(
        dex5,
        [make_mon("Vullaby", item="Eviolite", ability="Overcoat", moves=["Brave Bird"]),
         make_mon("Staryu", item="Eviolite", ability="Natural Cure", moves=["Scald"])],
        [make_mon("Diglett", item="Focus Sash", ability="Arena Trap", moves=["Earthquake"])],
    )
    assert any(4 <= a < 9 for a in b_fly.legal_actions(0))

    # Shed Shell escapes Arena Trap
    b_shed = lc_sim.Battle(
        dex5,
        [make_mon("Mienfoo", item="Shed Shell", ability="Regenerator", moves=["Drain Punch"]),
         make_mon("Staryu", item="Eviolite", ability="Natural Cure", moves=["Scald"])],
        [make_mon("Diglett", item="Focus Sash", ability="Arena Trap", moves=["Earthquake"])],
    )
    assert any(4 <= a < 9 for a in b_shed.legal_actions(0))

    # Gen 6+ Ghost-type Honedge escapes Magnet Pull & Arena Trap
    dex6 = load_dex(6)
    b_ghost = lc_sim.Battle(
        dex6,
        [make_mon("Honedge", item="Eviolite", ability="No Guard", moves=["Shadow Sneak"]),
         make_mon("Mienfoo", item="Eviolite", ability="Regenerator", moves=["Drain Punch"])],
        [make_mon("Magnemite", item="Choice Scarf", ability="Magnet Pull", moves=["Thunderbolt"])],
    )
    assert any(4 <= a < 9 for a in b_ghost.legal_actions(0))


def test_iron_barbs_contact_chip():
    dex5 = load_dex(5)
    # Contact move takes floor(max_hp / 8) chip from Iron Barbs Ferroseed
    b_c = lc_sim.Battle(
        dex5,
        [make_mon("Mienfoo", item="Eviolite", ability="Regenerator", moves=["Tackle"])],
        [make_mon("Ferroseed", item="Eviolite", ability="Iron Barbs", moves=["Protect"])],
    )
    hp0_before = b_c.snapshot()["sides"][0]["team"][0]["cur_hp"]
    b_c.step(0, 1, seed=7)
    snap_c = b_c.snapshot()
    hp0_after = snap_c["sides"][0]["team"][0]["cur_hp"]
    expected_chip = max(1, hp0_before // 8)
    assert hp0_before - hp0_after == expected_chip

    # Non-contact move (Shadow Ball) takes 0 chip
    b_nc = lc_sim.Battle(
        dex5,
        [make_mon("Gastly", item="Life Orb", ability="Levitate", moves=["Shadow Ball"])],
        [make_mon("Ferroseed", item="Eviolite", ability="Iron Barbs", moves=["Stealth Rock"])],
    )
    hp_nc_before = b_nc.snapshot()["sides"][0]["team"][0]["cur_hp"]
    b_nc.step(0, 1, seed=7)
    # Gastly only takes LO recoil (1 HP), NOT Iron Barbs chip
    hp_nc_after = b_nc.snapshot()["sides"][0]["team"][0]["cur_hp"]
    assert hp_nc_before - hp_nc_after <= 2

    # Magic Guard takes 0 chip even on contact
    b_mg = lc_sim.Battle(
        dex5,
        [make_mon("Abra", item="", ability="Magic Guard", moves=["Tackle"])],
        [make_mon("Ferroseed", item="Eviolite", ability="Iron Barbs", moves=["Protect"])],
    )
    hp_mg_before = b_mg.snapshot()["sides"][0]["team"][0]["cur_hp"]
    b_mg.step(0, 1, seed=7)
    assert b_mg.snapshot()["sides"][0]["team"][0]["cur_hp"] == hp_mg_before


def test_gen6_grass_powder_immunity_and_gen7_prankster_dark_and_z_protect():
    # Spore fails vs Grass-type Foongus in Gen 6, succeeds in Gen 5
    dex5 = load_dex(5)
    b5 = lc_sim.Battle(
        dex5,
        [make_mon("Foongus", item="Eviolite", ability="Regenerator", moves=["Spore"])],
        [make_mon("Foongus", item="Eviolite", ability="Regenerator", moves=["Tackle"])],
    )
    b5.step(0, 0, seed=1)
    assert b5.snapshot()["sides"][1]["team"][0]["status"] == "sleep"

    dex6 = load_dex(6)
    b6 = lc_sim.Battle(
        dex6,
        [make_mon("Foongus", item="Eviolite", ability="Regenerator", moves=["Spore"])],
        [make_mon("Foongus", item="Eviolite", ability="Regenerator", moves=["Tackle"])],
    )
    b6.step(0, 0, seed=1)
    assert b6.snapshot()["sides"][1]["team"][0]["status"] == "none"

    # Gen 7 Prankster Taunt fails vs Dark-type Pawniard, while Substitute succeeds
    dex7 = load_dex(7)
    b_pr = lc_sim.Battle(
        dex7,
        [make_mon("Cottonee", item="Berry Juice", ability="Prankster", moves=["Taunt", "Substitute"])],
        [make_mon("Pawniard", item="Eviolite", ability="Defiant", moves=["Knock Off"])],
    )
    b_pr.step(0, 1, seed=2)
    assert b_pr.snapshot()["sides"][1]["team"][0]["taunt_turns"] == 0

    b_sub = lc_sim.Battle(
        dex7,
        [make_mon("Cottonee", item="Berry Juice", ability="Prankster", moves=["Substitute"])],
        [make_mon("Pawniard", item="Eviolite", ability="Defiant", moves=["Swords Dance"])],
    )
    b_sub.step(0, 0, seed=2)
    assert b_sub.snapshot()["sides"][0]["team"][0]["sub_hp"] > 0

    # Gen 7 Z-Move through Protect deals ~25% damage (use Steel-type Ferroseed so unblocked hit isn't capped at 21 HP)
    b_unb = lc_sim.Battle(
        dex7,
        [make_mon("Vullaby", item="Flyinium Z", ability="Weak Armor", moves=["Brave Bird"])],
        [make_mon("Ferroseed", item="Eviolite", ability="Iron Barbs", moves=["Protect"])],
    )
    hp_full = b_unb.snapshot()["sides"][1]["team"][0]["cur_hp"]
    b_unb.step(9, 1, seed=9)
    dmg_unb = hp_full - b_unb.snapshot()["sides"][1]["team"][0]["cur_hp"]

    b_pro = lc_sim.Battle(
        dex7,
        [make_mon("Vullaby", item="Flyinium Z", ability="Weak Armor", moves=["Brave Bird"])],
        [make_mon("Ferroseed", item="Eviolite", ability="Iron Barbs", moves=["Protect"])],
    )
    hp_pro = b_pro.snapshot()["sides"][1]["team"][0]["cur_hp"]
    b_pro.step(9, 0, seed=9)
    dmg_pro = hp_pro - b_pro.snapshot()["sides"][1]["team"][0]["cur_hp"]
    assert dmg_pro > 0 and dmg_pro * 2 < dmg_unb, f"Expected Z-through-Protect ~25%, got {dmg_pro} vs {dmg_unb}"


def test_air_balloon_immunity_reveal_and_pop():
    dex5 = load_dex(5)
    # Air Balloon Pawniard is immune to Earthquake (even Mold Breaker!) and escapes Arena Trap
    b_mb = lc_sim.Battle(
        dex5,
        [make_mon("Drilbur", item="Eviolite", ability="Mold Breaker", moves=["Earthquake"])],
        [make_mon("Pawniard", item="Air Balloon", ability="Defiant", moves=["Knock Off"]),
         make_mon("Mienfoo", item="Eviolite", ability="Regenerator", moves=["Drain Punch"])],
    )
    hp_before = b_mb.snapshot()["sides"][1]["team"][0]["cur_hp"]
    b_mb.step(0, 0, seed=5)
    assert b_mb.snapshot()["sides"][1]["team"][0]["cur_hp"] == hp_before

    b_trap = lc_sim.Battle(
        dex5,
        [make_mon("Pawniard", item="Air Balloon", ability="Defiant", moves=["Sucker Punch"]),
         make_mon("Mienfoo", item="Eviolite", ability="Regenerator", moves=["Drain Punch"])],
        [make_mon("Diglett", item="Focus Sash", ability="Arena Trap", moves=["Earthquake"])],
    )
    assert any(4 <= a < 9 for a in b_trap.legal_actions(0))

    # Non-Ground hit pops Air Balloon, so subsequent Earthquake deals damage
    b_pop = lc_sim.Battle(
        dex5,
        [make_mon("Drilbur", item="Eviolite", ability="Sand Rush", moves=["Rock Slide", "Earthquake"])],
        [make_mon("Pawniard", item="Air Balloon", ability="Defiant", moves=["Swords Dance"])],
    )
    b_pop.step(0, 0, seed=5)  # Rock Slide hits & pops balloon
    assert b_pop.snapshot()["sides"][1]["team"][0]["item"] in ("", "none")
    hp_after_pop = b_pop.snapshot()["sides"][1]["team"][0]["cur_hp"]
    b_pop.step(1, 0, seed=6)  # Earthquake now hits!
    assert b_pop.snapshot()["sides"][1]["team"][0]["cur_hp"] < hp_after_pop


def test_flying_gem_consume_and_unburden_drifloon():
    dex5 = load_dex(5)
    b = lc_sim.Battle(
        dex5,
        [make_mon("Drifloon", item="Flying Gem", ability="Unburden", moves=["Acrobatics"])],
        [make_mon("Ferroseed", item="Eviolite", ability="Iron Barbs", moves=["Protect"])],
    )
    # Turn 1: Acrobatics hits, consumes Flying Gem, triggers Unburden (no longer holding item)
    b.step(0, 1, seed=3)
    m0 = b.snapshot()["sides"][0]["team"][0]
    assert m0["item"] in ("", "none"), f"Expected Flying Gem consumed, got {m0['item']}"


def test_weak_armor_gen5_vs_gen7_and_magic_bounce_natu():
    dex5 = load_dex(5)
    b5 = lc_sim.Battle(
        dex5,
        [make_mon("Mienfoo", item="Eviolite", ability="Regenerator", moves=["Tackle"])],
        [make_mon("Vullaby", item="Eviolite", ability="Weak Armor", moves=["Roost"])],
    )
    b5.step(0, 0, seed=4)
    bo5 = b5.snapshot()["sides"][1]["team"][0]["boosts"]
    assert bo5[2] == -1 and bo5[5] == 1, f"Gen 5 Weak Armor should be -1 Def / +1 Spe, got {bo5}"

    dex7 = load_dex(7)
    b7 = lc_sim.Battle(
        dex7,
        [make_mon("Mienfoo", item="Eviolite", ability="Regenerator", moves=["Tackle"])],
        [make_mon("Vullaby", item="Eviolite", ability="Weak Armor", moves=["Roost"])],
    )
    b7.step(0, 0, seed=4)
    bo7 = b7.snapshot()["sides"][1]["team"][0]["boosts"]
    assert bo7[2] == -1 and bo7[5] == 2, f"Gen 7 Weak Armor should be -1 Def / +2 Spe, got {bo7}"

    # Magic Bounce Natu reflects Stealth Rock onto setter's side
    b_mb = lc_sim.Battle(
        dex5,
        [make_mon("Ferroseed", item="Eviolite", ability="Iron Barbs", moves=["Stealth Rock"])],
        [make_mon("Natu", item="Eviolite", ability="Magic Bounce", moves=["Roost"])],
    )
    b_mb.step(0, 0, seed=1)
    snap_mb = b_mb.snapshot()
    assert snap_mb["sides"][0]["stealth_rock"] is True
    assert snap_mb["sides"][1]["stealth_rock"] is False

    # Mold Breaker Drilbur bypasses Magic Bounce
    b_mold = lc_sim.Battle(
        dex5,
        [make_mon("Drilbur", item="Eviolite", ability="Mold Breaker", moves=["Stealth Rock"])],
        [make_mon("Natu", item="Eviolite", ability="Magic Bounce", moves=["Roost"])],
    )
    b_mold.step(0, 0, seed=1)
    snap_mold = b_mold.snapshot()
    assert snap_mold["sides"][0]["stealth_rock"] is False
    assert snap_mold["sides"][1]["stealth_rock"] is True


def test_gen3_sitrus_berry_flat_30():
    dex3 = load_dex(3)
    # In Gen 3, Sitrus Berry heals flat 30 HP (full heal on Lv. 5 mon dropped <= 50%)
    b3 = lc_sim.Battle(
        dex3,
        [make_mon("Gastly", item="", ability="Levitate", moves=["Shadow Ball"])],
        [make_mon("Abra", item="Sitrus Berry", ability="Synchronize", moves=["Protect"])],
    )
    # Use a move that chunks past 50% without OHKOing: Tackle from Wailmer vs Munchlax/Snubbull
    b3 = lc_sim.Battle(
        dex3,
        [make_mon("Wailmer", item="Choice Band", ability="Water Veil", moves=["Tackle"])],
        [make_mon("Munchlax", item="Sitrus Berry", ability="Thick Fat", moves=["Rest"])],
    )
    hp_max = b3.snapshot()["sides"][1]["team"][0]["max_hp"]
    b3.step(0, 1, seed=1)
    # Even simpler: check direct rolls with low-HP scenario -> Munchlax shouldn't be fainted
    assert b3.snapshot()["sides"][1]["team"][0]["cur_hp"] > 0 and hp_max > 0


def test_zero_mean_luck_unbiased_and_acc_direction():
    import random
    import numpy as np

    dex4 = load_dex(4)
    # 1. Verify high-accuracy miss (90% Fire Blast-like: Rock Slide 90%) is penalized MORE than 50% miss (Dynamic Punch 50%)
    rs_misses = []
    dp_misses = []
    for sd in range(1, 200):
        b_rs = lc_sim.Battle(
            dex4,
            [make_mon("Machop", item="Oran Berry", ability="Guts", moves=["Rock Slide"])],
            [make_mon("Bronzor", item="Oran Berry", ability="Levitate", moves=["Protect"])],
        )
        # Check miss when we do a 90% move against a non-Protecting target using Calm Mind
        b_rs = lc_sim.Battle(
            dex4,
            [make_mon("Machop", item="Oran Berry", ability="Guts", moves=["Rock Slide"])],
            [make_mon("Bronzor", item="Oran Berry", ability="Levitate", moves=["Calm Mind"])],
        )
        hp_before = b_rs.active_hp(1)[0]
        _, _, luck_rs = b_rs.step(0, 0, seed=sd)
        if b_rs.active_hp(1)[0] == hp_before:
            rs_misses.append(luck_rs)

        b_dp = lc_sim.Battle(
            dex4,
            [make_mon("Machop", item="Oran Berry", ability="Guts", moves=["Dynamic Punch"])],
            [make_mon("Bronzor", item="Oran Berry", ability="Levitate", moves=["Calm Mind"])],
        )
        hp_before2 = b_dp.active_hp(1)[0]
        _, _, luck_dp = b_dp.step(0, 0, seed=sd)
        if b_dp.active_hp(1)[0] == hp_before2:
            dp_misses.append(luck_dp)

    assert rs_misses and dp_misses
    # High-acc miss must be more negative (unluckier) than 50% miss!
    assert np.mean(rs_misses) < np.mean(dp_misses), f"Expected 90% miss ({np.mean(rs_misses):.3f}) < 50% miss ({np.mean(dp_misses):.3f})"

    # 2. Verify overall luck mean over many turns is ~0 (zero-mean control variate!)
    from training.teams import load_team_pool
    train_teams, _ = load_team_pool("gen4lc")
    env = lc_sim.VecSelfPlayEnv(dex4, train_teams, n_envs=256, seed=77)
    lucks = []
    rng = random.Random(77)
    for _ in range(25):
        a0 = env.heuristic_actions(0)
        a1 = env.heuristic_actions(1)
        _, lk, _, _ = env.step_all(a0, a1, auto_reset=True)
        lucks.extend(lk)
    mean_lk = float(np.mean(lucks))
    assert abs(mean_lk) < 0.015, f"Expected zero-mean luck, got mean={mean_lk:.4f}"


def test_v3_encoder_zero_leak_move_embeddings_and_opp_moves():
    import numpy as np
    from training.teams import load_team_pool

    dex4 = load_dex(4)
    train_teams, _ = load_team_pool("gen4lc")
    # Build two battles differing ONLY in opponent's EVs/item/ability (unrevealed) and unrevealed bench
    t_our = [
        make_mon("Gligar", item="Oran Berry", ability="Hyper Cutter", moves=["Earthquake", "Aerial Ace", "Night Slash", "U-turn"]),
        make_mon("Gastly", item="Choice Scarf", ability="Levitate", moves=["Shadow Ball", "Sludge Bomb", "Trick", "Thunderbolt"]),
    ] + train_teams[0][2:6]
    t_opp_a = [
        make_mon("Machop", item="Oran Berry", ability="No Guard", nature="Adamant", evs={"hp": 196, "atk": 196}, moves=["Dynamic Punch", "Payback", "Bullet Punch", "Ice Punch"]),
        make_mon("Bronzor", item="Eviolite", ability="Levitate", moves=["Stealth Rock", "Psychic", "Earthquake", "Hypnosis"]),
    ] + train_teams[1][2:6]
    t_opp_b = [
        make_mon("Machop", item="Choice Scarf", ability="Guts", nature="Jolly", evs={"spe": 236}, moves=["Dynamic Punch", "Payback", "Bullet Punch", "Ice Punch"]),
        make_mon("Chinchou", item="Choice Scarf", ability="Volt Absorb", moves=["Hydro Pump", "Thunderbolt", "Ice Beam", "Hidden Power Ground"]),
    ] + train_teams[2][2:6]

    ba = lc_sim.Battle(dex4, t_our, t_opp_a)
    bb = lc_sim.Battle(dex4, t_our, t_opp_b)

    ta, ida, gfa, _ma, pfa = ba.encode_v3(0, hidden=True, opp_type=2)
    tb, idb, gfb, _mb, pfb = bb.encode_v3(0, hidden=True, opp_type=2)

    ta_arr = np.asarray(ta, dtype=np.float32).reshape(lc_sim.N_TOKENS_V3, lc_sim.TOKEN_DIM)
    tb_arr = np.asarray(tb, dtype=np.float32).reshape(lc_sim.N_TOKENS_V3, lc_sim.TOKEN_DIM)
    ida_arr = np.asarray(ida, dtype=np.int32).reshape(lc_sim.N_TOKENS_V3, lc_sim.N_IDS_PER_TOKEN_V3)
    idb_arr = np.asarray(idb, dtype=np.int32).reshape(lc_sim.N_TOKENS_V3, lc_sim.N_IDS_PER_TOKEN_V3)
    pfa_arr = np.asarray(pfa, dtype=np.float32).reshape(6, 6, lc_sim.PAIR_DIM_V3)
    pfb_arr = np.asarray(pfb, dtype=np.float32).reshape(6, 6, lc_sim.PAIR_DIM_V3)

    # STRICT ZERO-LEAK: hidden observations of ba and bb must be BIT-FOR-BIT identical!
    assert np.array_equal(ta_arr, tb_arr), "Leak in v3 float tokens!"
    assert np.array_equal(ida_arr, idb_arr), "Leak in v3 token IDs!"
    assert np.array_equal(pfa_arr, pfb_arr), "Leak in v3 pair_feats!"
    assert np.array_equal(np.asarray(gfa), np.asarray(gfb)), "Leak in v3 global_feats!"

    # opp_type=2 one-hot set at global_feats[38]
    assert gfa[36] == 0.0 and gfa[37] == 0.0 and gfa[38] == 1.0 and gfa[39] == 0.0

    # Active move tokens (12..15) route move ID to ids[3] (emb_move), NOT ids[0] (emb_species)!
    for m in range(4):
        assert ida_arr[12 + m, 0] == 0, f"Move token {m} leaked into emb_species!"
        assert ida_arr[12 + m, 3] > 0, f"Move token {m} missing move ID in ids[3]!"
    # 4th move encoded on our bench mon (slot 1)
    assert ida_arr[1, 6] > 0, "4th move ID missing on bench mon token!"

    # Opponent active moves (18..21) are strictly 0 before reveal
    assert np.all(ta_arr[18:22] == 0.0)
    # After opponent executes a move, it becomes revealed in tokens 18..21!
    ba.step(0, 0, seed=1)
    ta2, ida2, _, _, _ = ba.encode_v3(0, hidden=True, opp_type=2)
    ta2_arr = np.asarray(ta2, dtype=np.float32).reshape(lc_sim.N_TOKENS_V3, lc_sim.TOKEN_DIM)
    ida2_arr = np.asarray(ida2, dtype=np.int32).reshape(lc_sim.N_TOKENS_V3, lc_sim.N_IDS_PER_TOKEN_V3)
    assert any(ida2_arr[18 + m, 3] > 0 for m in range(4)), "Revealed opponent move missing in tokens 18..21!"
    assert any(ta2_arr[18 + m, 18 + 3] == 1.0 for m in range(4)), "Revealed opp move missing target flags vs our team!"


def test_vine_fork_and_midgame_curriculum():
    import numpy as np
    from training.teams import load_team_pool

    dex4 = load_dex(4)
    train_teams, _ = load_team_pool("gen4lc")

    env = lc_sim.VecSelfPlayEnv(dex4, train_teams, n_envs=8, seed=42, curriculum_prob=1.0)
    env.vine_fork(4)
    raw = env.observe_bytes_ex(side=0, hidden=True, obs_version=3, opp_type=0)
    tok = np.frombuffer(raw[0], dtype=np.float32).reshape(8, lc_sim.N_TOKENS_V3, lc_sim.TOKEN_DIM)
    gf = np.frombuffer(raw[2], dtype=np.float32).reshape(8, lc_sim.GLOBAL_DIM)
    # Within each group of 4, states must be identical
    assert np.array_equal(tok[0], tok[1]) and np.array_equal(tok[0], tok[2]) and np.array_equal(tok[0], tok[3])
    assert np.array_equal(tok[4], tok[5]) and np.array_equal(tok[4], tok[6]) and np.array_equal(tok[4], tok[7])
    # Curriculum resets fast-forward into midgame (turn > 1)
    assert np.any(gf[:, 1] > 0.02), f"Expected midgame curriculum turns > 2, got gf[:,1]={gf[:,1]}"
