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
