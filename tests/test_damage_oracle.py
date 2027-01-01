"""
Cross-verify lc_sim Rust damage rolls 100% roll-for-roll against @smogon/calc
across Gen 4 (DPP), Gen 3 (ADV), Gen 5 (BW), Gen 6 (ORAS), Gen 7 (USUM), and Gen 8 (SS) LC.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

import lc_sim

ROOT = Path(__file__).resolve().parents[1]
ORACLE_SCRIPT = ROOT / "tools" / "oracle" / "damage_oracle.mjs"

DEX_CACHE: dict[int, lc_sim.Dex] = {}


def get_dex(gen: int) -> lc_sim.Dex:
    if gen not in DEX_CACHE:
        DEX_CACHE[gen] = lc_sim.Dex(str(ROOT / "data" / "dex" / f"gen{gen}.json"))
    return DEX_CACHE[gen]


def run_node_oracle(cases: list[dict]) -> list[dict]:
    proc = subprocess.run(
        ["node", str(ORACLE_SCRIPT)],
        input=json.dumps(cases),
        text=True,
        capture_output=True,
        check=True,
    )
    return json.loads(proc.stdout)


def to_rust_mon(p: dict) -> dict:
    return {
        "species": p["name"],
        "level": p.get("level", 5),
        "item": p.get("item", ""),
        "ability": p.get("ability", ""),
        "nature": p.get("nature", "Serious"),
        "evs": p.get("evs", {}),
        "ivs": p.get("ivs", {}),
        "status": p.get("status", ""),
        "boosts": p.get("boosts", {}),
        "cur_hp": p.get("curHP", 25),
    }


def to_rust_field(f: dict, mv: dict) -> dict:
    ds = f.get("defenderSide", {})
    return {
        "weather": f.get("weather", ""),
        "terrain": f.get("terrain", ""),
        "is_crit": bool(mv.get("isCrit", False)),
        "use_z": bool(mv.get("useZ", False)),
        "def_reflect": bool(ds.get("isReflect", False)),
        "def_light_screen": bool(ds.get("isLightScreen", False)),
        "def_aurora_veil": bool(ds.get("isAuroraVeil", False)),
    }


def build_cases() -> list[dict]:
    cases: list[dict] = []

    def add(gen: int, att: dict, dfn: dict, move_name: str, field: dict | None = None, is_crit: bool = False, use_z: bool = False):
        cases.append({
            "gen": gen,
            "attacker": {"level": 5, **att},
            "defender": {"level": 5, **dfn},
            "move": {"name": move_name, "isCrit": is_crit, "useZ": use_z},
            "field": field or {},
        })

    # === GEN 4 (DPP LC) — Priority #1 ===
    gligar = {"name": "Gligar", "nature": "Jolly", "evs": {"atk": 236, "spe": 236}, "ability": "Hyper Cutter", "item": "Oran Berry"}
    munchlax = {"name": "Munchlax", "nature": "Adamant", "evs": {"hp": 156, "atk": 236, "def": 116}, "ability": "Thick Fat", "item": "Oran Berry"}
    gastly = {"name": "Gastly", "nature": "Timid", "evs": {"spa": 200, "spe": 200}, "ability": "Levitate", "item": "Life Orb"}
    carvanha = {"name": "Carvanha", "nature": "Adamant", "evs": {"atk": 196, "spe": 236}, "ability": "Rough Skin", "item": "Life Orb"}
    machop = {"name": "Machop", "nature": "Adamant", "evs": {"atk": 196, "def": 36, "spd": 36, "spe": 196}, "ability": "No Guard", "item": "Oran Berry"}
    bronzor = {"name": "Bronzor", "nature": "Relaxed", "evs": {"hp": 220, "def": 152, "spd": 68}, "ability": "Levitate", "item": "Oran Berry"}
    houndour = {"name": "Houndour", "nature": "Timid", "evs": {"spa": 200, "spe": 236}, "ability": "Flash Fire", "item": "Life Orb"}
    elekid = {"name": "Elekid", "nature": "Hasty", "evs": {"atk": 12, "spa": 236, "spe": 236}, "ability": "Static", "item": "Life Orb"}
    diglett = {"name": "Diglett", "nature": "Jolly", "evs": {"atk": 236, "spe": 236}, "ability": "Arena Trap", "item": "Choice Band"}
    chinchou = {"name": "Chinchou", "nature": "Modest", "evs": {"spa": 228, "spe": 220}, "ability": "Volt Absorb", "item": "Choice Scarf"}
    croagunk = {"name": "Croagunk", "nature": "Adamant", "evs": {"hp": 52, "atk": 188, "def": 36, "spd": 116, "spe": 116}, "ability": "Dry Skin", "item": "Life Orb"}
    dratini = {"name": "Dratini", "nature": "Adamant", "evs": {"atk": 244, "spe": 196}, "ability": "Shed Skin", "item": "Life Orb"}
    aron = {"name": "Aron", "nature": "Adamant", "evs": {"atk": 196, "def": 36, "spd": 36, "spe": 196}, "ability": "Rock Head", "item": "Life Orb"}
    voltorb = {"name": "Voltorb", "nature": "Hasty", "evs": {"atk": 196, "spa": 36, "spe": 236}, "ability": "Soundproof", "item": "Life Orb"}
    duskull = {"name": "Duskull", "nature": "Impish", "evs": {"hp": 196, "def": 196, "spd": 116}, "ability": "Levitate", "item": "Oran Berry"}
    mantyke = {"name": "Mantyke", "nature": "Modest", "evs": {"spa": 200, "spe": 200}, "ability": "Swift Swim", "item": "Life Orb"}

    dpp_pairs = [
        (gligar, munchlax, "Earthquake", {}),
        (gligar, bronzor, "Earthquake", {}),
        (gligar, gastly, "Aerial Ace", {}),
        (gligar, duskull, "Night Slash", {}),
        (gastly, munchlax, "Shadow Ball", {}),
        (gastly, bronzor, "Shadow Ball", {}),  # Steel resists Ghost in Gen 4!
        (gastly, houndour, "Sludge Bomb", {}),
        (gastly, diglett, "Energy Ball", {}),
        (carvanha, duskull, "Crunch", {}),
        (carvanha, bronzor, "Crunch", {}),     # Steel resists Dark in Gen 4!
        (carvanha, gligar, "Aqua Jet", {}),
        (carvanha, gligar, "Aqua Jet", {"weather": "Rain"}),
        (carvanha, aron, "Waterfall", {"weather": "Sun"}),
        (machop, munchlax, "Dynamic Punch", {}),
        (machop, gligar, "Ice Punch", {}),
        (machop, bronzor, "Payback", {}),
        (machop, duskull, "Dynamic Punch", {}),
        (houndour, bronzor, "Fire Blast", {}),
        (houndour, munchlax, "Fire Blast", {}), # Thick Fat halves Fire in Gen 4
        (houndour, chinchou, "Dark Pulse", {}),
        (houndour, gligar, "Fire Blast", {"weather": "Sun"}),
        (elekid, mantyke, "Thunderbolt", {}),
        (elekid, gligar, "Ice Punch", {}),
        (elekid, munchlax, "Cross Chop", {}),
        (elekid, chinchou, "Thunderbolt", {}),  # Volt Absorb
        (diglett, elekid, "Earthquake", {}),
        (diglett, houndour, "Earthquake", {}),
        (diglett, mantyke, "Rock Slide", {}),
        (chinchou, gligar, "Ice Beam", {}),
        (chinchou, aron, "Hydro Pump", {}),
        (chinchou, aron, "Hydro Pump", {"weather": "Sand"}),  # Sand +50% SpD for Rock in Gen 4!
        (chinchou, bronzor, "Surf", {}),
        (voltorb, munchlax, "Explosion", {}),   # Explosion halves Def in Gen 4!
        (voltorb, bronzor, "Explosion", {}),
        (croagunk, munchlax, "Fake Out", {}),
        (croagunk, gastly, "Sucker Punch", {}),
        (croagunk, aron, "Vacuum Wave", {}),
        (dratini, gligar, "Outrage", {}),
        (dratini, bronzor, "Outrage", {}),
        (aron, gligar, "Head Smash", {}),
        (aron, munchlax, "Head Smash", {"defenderSide": {"isReflect": True}}),
        (houndour, munchlax, "Fire Blast", {"defenderSide": {"isLightScreen": True}}),
        (gligar, munchlax, "Earthquake", {}, True), # Crit
        (gastly, aron, "Energy Ball", {}, True),    # Crit
        ({**machop, "status": "brn", "ability": "Guts"}, munchlax, "Close Combat", {}),
        ({**machop, "status": "brn", "ability": "No Guard"}, munchlax, "Close Combat", {}),
        ({**gligar, "boosts": {"atk": 2}}, munchlax, "Earthquake", {}),
        ({**gligar, "boosts": {"atk": 1}}, {**duskull, "boosts": {"def": 1}}, "Night Slash", {}),
    ]
    for row in dpp_pairs:
        add(4, *row)

    # === GEN 3 (ADV LC) — Priority #2 ===
    doduo = {"name": "Doduo", "nature": "Jolly", "evs": {"atk": 236, "spe": 236}, "ability": "Early Bird", "item": "Choice Band"}
    abra = {"name": "Abra", "nature": "Timid", "evs": {"spa": 240, "spe": 240}, "ability": "Synchronize", "item": "Twisted Spoon"}
    diglett3 = {"name": "Diglett", "nature": "Jolly", "evs": {"atk": 236, "spe": 236}, "ability": "Arena Trap", "item": "Choice Band"}
    gastly3 = {"name": "Gastly", "nature": "Timid", "evs": {"spa": 200, "spe": 200}, "ability": "Levitate", "item": "Spell Tag"}
    houndour3 = {"name": "Houndour", "nature": "Modest", "evs": {"spa": 200, "spe": 200}, "ability": "Flash Fire", "item": "Charcoal"}
    aron3 = {"name": "Aron", "nature": "Adamant", "evs": {"atk": 200, "spe": 200}, "ability": "Rock Head", "item": "Choice Band"}
    staryu3 = {"name": "Staryu", "nature": "Timid", "evs": {"spa": 200, "spe": 240}, "ability": "Natural Cure", "item": "Mystic Water"}
    chinchou3 = {"name": "Chinchou", "nature": "Modest", "evs": {"spa": 200, "spe": 200}, "ability": "Volt Absorb", "item": "Oran Berry"}
    mankey3 = {"name": "Mankey", "nature": "Jolly", "evs": {"atk": 236, "spe": 236}, "ability": "Vital Spirit", "item": "Choice Band"}
    voltorb3 = {"name": "Voltorb", "nature": "Jolly", "evs": {"atk": 236, "spe": 236}, "ability": "Soundproof", "item": "Silk Scarf"}
    duskull3 = {"name": "Duskull", "nature": "Careful", "evs": {"hp": 196, "def": 196, "spd": 116}, "ability": "Levitate", "item": "Oran Berry"}
    larvitar3 = {"name": "Larvitar", "nature": "Adamant", "evs": {"atk": 244, "spe": 196}, "ability": "Guts", "item": "Oran Berry"}

    adv_pairs = [
        (doduo, abra, "Drill Peck", {}),
        (doduo, aron3, "Drill Peck", {}),
        (doduo, duskull3, "Return", {}),
        (abra, mankey3, "Psychic", {}),
        (abra, houndour3, "Fire Punch", {}),  # Fire Punch is Special in Gen 3!
        (abra, staryu3, "Thunder Punch", {}), # Thunder Punch is Special in Gen 3!
        (abra, diglett3, "Ice Punch", {}),    # Ice Punch is Special in Gen 3!
        (gastly3, abra, "Shadow Ball", {}),   # Shadow Ball is Physical in Gen 3!
        (gastly3, aron3, "Shadow Ball", {}),  # Physical + Steel resists Ghost
        (gastly3, duskull3, "Sludge Bomb", {}), # Sludge Bomb is Physical in Gen 3!
        (diglett3, houndour3, "Earthquake", {}),
        (diglett3, chinchou3, "Earthquake", {}),
        (diglett3, aron3, "Rock Slide", {}),
        (houndour3, aron3, "Crunch", {}),     # Crunch is Special + Steel resists Dark
        (houndour3, larvitar3, "Flamethrower", {}),
        (staryu3, larvitar3, "Surf", {"weather": "Sand"}), # NO Sand Rock SpD boost in Gen 3!
        (staryu3, aron3, "Hydro Pump", {"weather": "Rain"}),
        (staryu3, chinchou3, "Ice Beam", {}),
        (mankey3, aron3, "Brick Break", {}),
        (mankey3, duskull3, "Rock Slide", {}),
        (voltorb3, staryu3, "Explosion", {}), # Explosion halves Def in Gen 3
        (aron3, duskull3, "Rock Slide", {}),
        (doduo, larvitar3, "Drill Peck", {}, True), # Crit 2x
        (chinchou3, doduo, "Thunderbolt", {"defenderSide": {"isLightScreen": True}}),
        (larvitar3, staryu3, "Earthquake", {"defenderSide": {"isReflect": True}}),
        ({**larvitar3, "status": "brn"}, doduo, "Rock Slide", {}), # Guts ignores burn
        (houndour3, staryu3, "Flamethrower", {"weather": "Sun"}),
        (staryu3, doduo, "Ice Beam", {"weather": "Sun"}),
    ]
    for row in adv_pairs:
        add(3, *row)

    # === GEN 5 (BW LC) ===
    mienfoo5 = {"name": "Mienfoo", "nature": "Jolly", "evs": {"atk": 236, "spe": 236}, "ability": "Regenerator", "item": "Eviolite"}
    scraggy5 = {"name": "Scraggy", "nature": "Jolly", "evs": {"atk": 236, "spe": 212}, "ability": "Moxie", "item": "Eviolite"}
    murkrow5 = {"name": "Murkrow", "nature": "Naive", "evs": {"atk": 240, "spa": 16, "spe": 196}, "ability": "Prankster", "item": "Life Orb"}
    misdreavus5 = {"name": "Misdreavus", "nature": "Timid", "evs": {"spa": 240, "spe": 240}, "ability": "Levitate", "item": "Eviolite"}
    ferroseed5 = {"name": "Ferroseed", "nature": "Relaxed", "evs": {"hp": 84, "atk": 36, "def": 188, "spd": 148}, "ability": "Iron Barbs", "item": "Eviolite"}
    drilbur5 = {"name": "Drilbur", "nature": "Adamant", "evs": {"atk": 236, "spe": 212}, "ability": "Sand Rush", "item": "Eviolite"}
    chinchou5 = {"name": "Chinchou", "nature": "Modest", "evs": {"spa": 228, "spe": 220}, "ability": "Volt Absorb", "item": "Choice Scarf"}
    foongus5 = {"name": "Foongus", "nature": "Bold", "evs": {"hp": 124, "def": 160, "spd": 160}, "ability": "Regenerator", "item": "Eviolite"}
    timburr5 = {"name": "Timburr", "nature": "Adamant", "evs": {"atk": 196, "def": 76, "spd": 156}, "ability": "Guts", "item": "Eviolite"}
    hippo5 = {"name": "Hippopotas", "nature": "Impish", "evs": {"hp": 212, "def": 212, "spd": 76}, "ability": "Sand Stream", "item": "Eviolite"}
    lileep5 = {"name": "Lileep", "nature": "Calm", "evs": {"hp": 228, "def": 140, "spd": 140}, "ability": "Storm Drain", "item": "Eviolite"}
    abra5 = {"name": "Abra", "nature": "Timid", "evs": {"spa": 240, "spe": 200}, "ability": "Magic Guard", "item": "Focus Sash"}

    bw_pairs = [
        (mienfoo5, scraggy5, "Hi Jump Kick", {}),
        (mienfoo5, ferroseed5, "Hi Jump Kick", {}),
        (mienfoo5, misdreavus5, "U-turn", {}),
        (mienfoo5, foongus5, "Fake Out", {}),
        (murkrow5, foongus5, "Brave Bird", {}),
        (murkrow5, ferroseed5, "Heat Wave", {}),
        (murkrow5, misdreavus5, "Sucker Punch", {}),
        (misdreavus5, mienfoo5, "Shadow Ball", {}),
        (misdreavus5, ferroseed5, "Shadow Ball", {}), # Steel resists Ghost in Gen 5
        (drilbur5, chinchou5, "Earthquake", {}),
        (drilbur5, lileep5, "Earthquake", {"weather": "Sand"}),
        (chinchou5, murkrow5, "Volt Switch", {}),
        (chinchou5, lileep5, "Ice Beam", {"weather": "Sand"}),
        (timburr5, scraggy5, "Mach Punch", {}),
        (timburr5, hippo5, "Drain Punch", {}),
        ({**timburr5, "status": "brn"}, hippo5, "Drain Punch", {}),
        (abra5, mienfoo5, "Psychic", {}),
        (abra5, ferroseed5, "Shadow Ball", {}),
        (scraggy5, misdreavus5, "Crunch", {}),
        (scraggy5, ferroseed5, "Crunch", {}),
        (mienfoo5, foongus5, "Knock Off", {}),      # 20 BP in Gen 5
        (drilbur5, abra5, "Rock Slide", {}, True),   # 2.0x crit in Gen 5
        ({**mienfoo5, "item": "Flying Gem"}, foongus5, "Acrobatics", {}),
        (murkrow5, timburr5, "Brave Bird", {"defenderSide": {"isReflect": True}}),
        (abra5, chinchou5, "Energy Ball", {"defenderSide": {"isLightScreen": True}}),
        (drilbur5, ferroseed5, "Earthquake", {}),
    ]
    for row in bw_pairs:
        add(5, *row)

    # === GEN 6 (ORAS LC) ===
    pawniard6 = {"name": "Pawniard", "nature": "Jolly", "evs": {"atk": 236, "spe": 196}, "ability": "Defiant", "item": "Eviolite"}
    spritzee6 = {"name": "Spritzee", "nature": "Bold", "evs": {"hp": 212, "def": 196, "spa": 12, "spd": 76}, "ability": "Aroma Veil", "item": "Eviolite"}
    mienfoo6 = {"name": "Mienfoo", "nature": "Jolly", "evs": {"atk": 236, "spe": 196}, "ability": "Regenerator", "item": "Eviolite"}
    vullaby6 = {"name": "Vullaby", "nature": "Impish", "evs": {"hp": 116, "def": 236, "spd": 156}, "ability": "Overcoat", "item": "Eviolite"}
    snubbull6 = {"name": "Snubbull", "nature": "Impish", "evs": {"hp": 116, "atk": 36, "def": 196, "spd": 116}, "ability": "Intimidate", "item": "Berry Juice"}
    gastly6 = {"name": "Gastly", "nature": "Timid", "evs": {"spa": 200, "spe": 200}, "ability": "Levitate", "item": "Life Orb"}
    fletchling6 = {"name": "Fletchling", "nature": "Adamant", "evs": {"hp": 156, "atk": 196, "def": 92, "spd": 40}, "ability": "Gale Wings", "item": ""}
    timburr6 = {"name": "Timburr", "nature": "Adamant", "evs": {"hp": 196, "atk": 196, "spd": 76}, "ability": "Guts", "item": "Eviolite"}
    chinchou6 = {"name": "Chinchou", "nature": "Timid", "evs": {"spa": 232, "spe": 224}, "ability": "Volt Absorb", "item": "Berry Juice"}
    ferroseed6 = {"name": "Ferroseed", "nature": "Impish", "evs": {"hp": 84, "def": 188, "spd": 148}, "ability": "Iron Barbs", "item": "Eviolite"}

    oras_pairs = [
        (pawniard6, spritzee6, "Iron Head", {}),
        (pawniard6, mienfoo6, "Knock Off", {}),      # 65 * 1.5 BP in Gen 6!
        (pawniard6, fletchling6, "Knock Off", {}),   # No item -> 65 BP
        (gastly6, ferroseed6, "Shadow Ball", {}),    # Steel NO LONGER resists Ghost in Gen 6!
        (pawniard6, ferroseed6, "Knock Off", {}),    # Steel NO LONGER resists Dark in Gen 6!
        (spritzee6, mienfoo6, "Moonblast", {}),      # Fairy introduced in Gen 6!
        (spritzee6, vullaby6, "Moonblast", {}),
        (spritzee6, pawniard6, "Moonblast", {}),
        (fletchling6, mienfoo6, "Acrobatics", {}),   # No item -> 110 BP
        (fletchling6, timburr6, "Acrobatics", {}),
        (mienfoo6, pawniard6, "High Jump Kick", {}),
        (mienfoo6, spritzee6, "Poison Jab", {}),
        (mienfoo6, vullaby6, "Knock Off", {}),
        (snubbull6, mienfoo6, "Play Rough", {}),
        (timburr6, pawniard6, "Mach Punch", {}),
        (chinchou6, fletchling6, "Scald", {}),
        (chinchou6, vullaby6, "Volt Switch", {}),
        (pawniard6, spritzee6, "Iron Head", {}, True), # 1.5x crit in Gen 6!
        (gastly6, spritzee6, "Sludge Bomb", {"defenderSide": {"isLightScreen": True}}),
        ({**timburr6, "status": "brn"}, snubbull6, "Facade", {}),
        (mienfoo6, chinchou6, "Knock Off", {}),
        (vullaby6, timburr6, "Brave Bird", {}),
    ]
    for row in oras_pairs:
        add(6, *row)

    # === GEN 7 (USUM LC) ===
    mienfoo7 = {"name": "Mienfoo", "nature": "Jolly", "evs": {"atk": 236, "spe": 236}, "ability": "Regenerator", "item": "Eviolite"}
    mareanie7 = {"name": "Mareanie", "nature": "Bold", "evs": {"hp": 116, "def": 180, "spd": 180}, "ability": "Regenerator", "item": "Eviolite"}
    vullaby7 = {"name": "Vullaby", "nature": "Adamant", "evs": {"atk": 236, "spe": 196}, "ability": "Weak Armor", "item": "Flyinium Z"}
    mudbray7 = {"name": "Mudbray", "nature": "Adamant", "evs": {"hp": 116, "atk": 196, "spd": 196}, "ability": "Stamina", "item": "Eviolite"}
    snivy7 = {"name": "Snivy", "nature": "Timid", "evs": {"spa": 240, "spe": 252}, "ability": "Contrary", "item": "Berry Juice"}
    abra7 = {"name": "Abra", "nature": "Timid", "evs": {"spa": 240, "spe": 200}, "ability": "Magic Guard", "item": "Focus Sash"}
    diglett7 = {"name": "Diglett", "nature": "Jolly", "evs": {"atk": 236, "spe": 236}, "ability": "Arena Trap", "item": "Groundium Z"}
    foongus7 = {"name": "Foongus", "nature": "Bold", "evs": {"hp": 124, "def": 160, "spd": 160}, "ability": "Regenerator", "item": "Eviolite"}
    grookey7 = {"name": "Elekid", "nature": "Naive", "evs": {"atk": 12, "spa": 236, "spe": 236}, "ability": "Vital Spirit", "item": "Life Orb"}
    vulpix_a = {"name": "Vulpix-Alola", "nature": "Timid", "evs": {"spa": 240, "spe": 240}, "ability": "Snow Warning", "item": "Light Clay"}

    usum_pairs = [
        (mienfoo7, mareanie7, "High Jump Kick", {}),
        (mienfoo7, mareanie7, "Knock Off", {}),
        (vullaby7, mienfoo7, "Brave Bird", {}, False, True),   # Z-Move!
        (vullaby7, foongus7, "Brave Bird", {}, False, True),
        (diglett7, mareanie7, "Earthquake", {}, False, True),
        (diglett7, mudbray7, "Earthquake", {"terrain": "Grassy"}), # Grassy halves EQ in Gen 7!
        (snivy7, mudbray7, "Leaf Storm", {}),
        (snivy7, mareanie7, "Leaf Storm", {"terrain": "Grassy"}),  # 1.5x Grassy Terrain in Gen 7!
        (abra7, mienfoo7, "Psychic", {"terrain": "Psychic"}),      # 1.5x Psychic Terrain in Gen 7!
        (grookey7, mareanie7, "Thunderbolt", {"terrain": "Electric"}), # 1.5x Electric Terrain in Gen 7!
        (vulpix_a, mienfoo7, "Blizzard", {"weather": "Hail"}),
        (mienfoo7, vulpix_a, "High Jump Kick", {"defenderSide": {"isAuroraVeil": True}}),
        (mudbray7, mareanie7, "Earthquake", {}),
        (mudbray7, vullaby7, "Rock Slide", {}),
        (abra7, foongus7, "Psychic", {}),
        (mareanie7, snivy7, "Sludge Bomb", {}),
        (mareanie7, mienfoo7, "Scald", {}),
        (snivy7, mareanie7, "Leaf Storm", {}, True),
        (mienfoo7, foongus7, "Fake Out", {}),
        (vulpix_a, foongus7, "Moonblast", {}),
    ]
    for row in usum_pairs:
        add(7, *row)

    # === GEN 8 (SS LC) ===
    grookey8 = {"name": "Grookey", "nature": "Jolly", "evs": {"atk": 236, "spe": 236}, "ability": "Grassy Surge", "item": "Life Orb"}
    mienfoo8 = {"name": "Mienfoo", "nature": "Jolly", "evs": {"atk": 236, "spe": 196}, "ability": "Regenerator", "item": "Eviolite"}
    mareanie8 = {"name": "Mareanie", "nature": "Bold", "evs": {"hp": 116, "def": 180, "spd": 180}, "ability": "Regenerator", "item": "Eviolite"}
    koffing8 = {"name": "Koffing", "nature": "Bold", "evs": {"hp": 36, "def": 236, "spd": 196}, "ability": "Neutralizing Gas", "item": "Eviolite"}
    vullaby8 = {"name": "Vullaby", "nature": "Timid", "evs": {"spa": 236, "spe": 196}, "ability": "Weak Armor", "item": "Heavy-Duty Boots"}
    pawniard8 = {"name": "Pawniard", "nature": "Jolly", "evs": {"atk": 236, "spe": 196}, "ability": "Defiant", "item": "Eviolite"}
    onix8 = {"name": "Onix", "nature": "Impish", "evs": {"hp": 76, "atk": 76, "def": 196, "spe": 116}, "ability": "Sturdy", "item": "Berry Juice"}
    abra8 = {"name": "Abra", "nature": "Timid", "evs": {"spa": 240, "spe": 200}, "ability": "Magic Guard", "item": "Focus Sash"}
    ponyta_g = {"name": "Ponyta-Galar", "nature": "Jolly", "evs": {"atk": 236, "spe": 196}, "ability": "Pastel Veil", "item": "Eviolite"}
    staryu8 = {"name": "Staryu", "nature": "Timid", "evs": {"spa": 200, "spe": 240}, "ability": "Analytic", "item": "Eviolite"}

    ss_pairs = [
        (grookey8, mareanie8, "Grassy Glide", {"terrain": "Grassy"}), # 1.3x Grassy Terrain in Gen 8!
        (grookey8, onix8, "Grassy Glide", {"terrain": "Grassy"}),
        (grookey8, mienfoo8, "Grassy Glide", {"terrain": "Grassy"}),
        (grookey8, koffing8, "Knock Off", {}),
        (grookey8, mareanie8, "Wood Hammer", {"terrain": "Grassy"}),
        (onix8, pawniard8, "Body Press", {}),                          # Body Press uses Def!
        ({**onix8, "boosts": {"def": 2}}, pawniard8, "Body Press", {}),
        (mienfoo8, pawniard8, "High Jump Kick", {}),
        (mienfoo8, koffing8, "Knock Off", {}),
        (mienfoo8, vullaby8, "U-turn", {}),
        (vullaby8, mienfoo8, "Air Slash", {}),
        (vullaby8, mareanie8, "Heat Wave", {}),
        (pawniard8, ponyta_g, "Iron Head", {}),
        (pawniard8, abra8, "Sucker Punch", {}),
        (abra8, mareanie8, "Psychic", {"terrain": "Psychic"}),         # 1.3x Psychic Terrain in Gen 8!
        (abra8, koffing8, "Psychic", {}),
        (staryu8, onix8, "Scald", {}),
        (staryu8, grookey8, "Ice Beam", {}),
        (staryu8, mareanie8, "Rapid Spin", {}),                        # 50 BP in Gen 8!
        (mareanie8, grookey8, "Sludge Bomb", {}),
        (koffing8, grookey8, "Sludge Bomb", {}),
        (ponyta_g, mienfoo8, "Zen Headbutt", {}),
        (grookey8, mareanie8, "Grassy Glide", {"terrain": "Grassy"}, True),
    ]
    for row in ss_pairs:
        add(8, *row)

    return cases


def test_damage_rolls_exact_vs_smogon_calc():
    cases = build_cases()
    assert len(cases) >= 150, f"Expected >= 150 cases, got {len(cases)}"

    oracle_results = run_node_oracle(cases)
    assert len(oracle_results) == len(cases)

    mismatches = []
    for idx, (tc, ores) in enumerate(zip(cases, oracle_results)):
        if "error" in ores:
            mismatches.append(f"[{idx}] ORACLE ERROR gen{tc['gen']} {ores['error']}")
            continue
        dex = get_dex(tc["gen"])
        att = to_rust_mon(tc["attacker"])
        dfn = to_rust_mon(tc["defender"])
        field = to_rust_field(tc["field"], tc["move"])
        rust_rolls = lc_sim.calc_damage_rolls(dex, att, dfn, tc["move"]["name"], field)
        exp_rolls = ores["rolls"]
        if rust_rolls != exp_rolls:
            mismatches.append(
                f"[{idx}] gen{tc['gen']} {tc['attacker']['name']} ({tc['attacker'].get('item','')}/{tc['attacker'].get('ability','')}) "
                f"{tc['move']['name']} -> {tc['defender']['name']} ({tc['defender'].get('item','')}/{tc['defender'].get('ability','')}): "
                f"rust={rust_rolls} != oracle={exp_rolls} | field={tc['field']} crit={tc['move'].get('isCrit')} z={tc['move'].get('useZ')}"
            )

    assert not mismatches, f"{len(mismatches)}/{len(cases)} damage roll mismatches:\n" + "\n".join(mismatches[:40])
