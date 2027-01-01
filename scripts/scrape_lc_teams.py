#!/usr/bin/env python3
"""
Scrape public Pokemon Showdown replays for Gen 4, 3, 5, 6, 7, 8 LC,
reconstruct complete 6-mon teams by filling unrevealed moves/items/spreads
from Smogon LC sets & usage stats, and also synthesize usage-weighted teams.

Outputs data/teams/gen{g}lc_pool.json with deterministic 14/15 train vs 1/15 val split.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from pathlib import Path
from typing import Any

import httpx

ROOT = Path(__file__).resolve().parents[1]
FORMATS = ["gen4lc", "gen3lc", "gen5lc", "gen6lc", "gen7lc", "gen8lc"]
SEARCH_URL = "https://replay.pokemonshowdown.com/search.json"
REPLAY_URL = "https://replay.pokemonshowdown.com/{rid}.json"

DEFAULT_ITEMS = {
    3: "Oran Berry",
    4: "Oran Berry",
    5: "Eviolite",
    6: "Eviolite",
    7: "Eviolite",
    8: "Eviolite",
}


def to_id(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


def parse_spread(spread_str: str) -> tuple[str, dict[str, int]]:
    # Format: "Jolly:0/236/0/0/0/236"
    parts = spread_str.split(":")
    nature = parts[0] if parts else "Serious"
    evs_list = [int(x) for x in parts[1].split("/")] if len(parts) > 1 else [0] * 6
    keys = ["hp", "atk", "def", "spa", "spd", "spe"]
    evs = {k: (evs_list[i] if i < len(evs_list) else 0) for i, k in enumerate(keys)}
    return nature, evs


def weighted_choice(d: dict[str, float], rng: random.Random, fallback: str = "") -> str:
    if not d:
        return fallback
    keys = list(d.keys())
    weights = [max(float(d[k]), 1e-6) for k in keys]
    return rng.choices(keys, weights=weights, k=1)[0]


def pick_set_for_species(
    species: str,
    gen: int,
    sets_data: dict[str, Any],
    stats_data: dict[str, Any],
    dex_data: dict[str, Any],
    rng: random.Random,
    known_moves: list[str] | None = None,
    known_item: str | None = None,
    known_ability: str | None = None,
) -> dict[str, Any]:
    sp_id = to_id(species)
    sp_info = dex_data["species"].get(sp_id)
    if not sp_info:
        # fallback lookup by name
        for k, v in dex_data["species"].items():
            if to_id(v["name"]) == sp_id or v["name"].lower() == species.lower():
                sp_info = v
                break
    canonical_name = sp_info["name"] if sp_info else species
    sp_abilities = list((sp_info or {}).get("abilities", {}).values())
    default_ability = sp_abilities[0] if sp_abilities else ""

    # Try Smogon set template first
    sp_sets = sets_data.get(canonical_name, {})
    st_info = stats_data.get("pokemon", {}).get(canonical_name, {})

    nature = "Jolly"
    evs = {"hp": 0, "atk": 0, "def": 0, "spa": 0, "spd": 0, "spe": 0}
    ivs = {"hp": 31, "atk": 31, "def": 31, "spa": 31, "spd": 31, "spe": 31}
    item = known_item or ""
    ability = known_ability or ""
    moves: list[str] = list(known_moves or [])

    if sp_sets:
        set_name = rng.choice(list(sp_sets.keys()))
        s = sp_sets[set_name]
        nat_val = s.get("nature", "Serious")
        nature = rng.choice(nat_val) if isinstance(nat_val, list) else str(nat_val)
        if isinstance(s.get("evs"), dict):
            for k, v in s["evs"].items():
                if k in evs:
                    evs[k] = int(v)
        if isinstance(s.get("ivs"), dict):
            for k, v in s["ivs"].items():
                if k in ivs:
                    ivs[k] = int(v)
        if not item:
            it_val = s.get("item")
            item = rng.choice(it_val) if isinstance(it_val, list) else (str(it_val) if it_val else "")
        if not ability:
            ab_val = s.get("ability")
            ability = rng.choice(ab_val) if isinstance(ab_val, list) else (str(ab_val) if ab_val else "")
        for mv in s.get("moves", []):
            if len(moves) >= 4:
                break
            chosen = rng.choice(mv) if isinstance(mv, list) else str(mv)
            if chosen and to_id(chosen) not in {to_id(x) for x in moves}:
                moves.append(chosen)
    elif st_info:
        if st_info.get("spreads"):
            sp_str = weighted_choice(st_info["spreads"], rng)
            nature, evs = parse_spread(sp_str)

    if not item:
        item = weighted_choice(st_info.get("items", {}), rng, DEFAULT_ITEMS.get(gen, "Oran Berry"))
    if not ability:
        ability = weighted_choice(st_info.get("abilities", {}), rng, default_ability)
        if sp_abilities and ability not in sp_abilities:
            ability = sp_abilities[0]

    # Fill missing moves from usage stats
    move_pool = {
        m: w for m, w in st_info.get("moves", {}).items()
        if m and m != "Nothing" and to_id(m) not in {to_id(x) for x in moves}
    }
    while len(moves) < 4 and move_pool:
        m = weighted_choice(move_pool, rng)
        moves.append(m)
        move_pool.pop(m, None)
    if not moves:
        moves = ["Tackle"]

    # Adjust EVs if sum == 0
    if sum(evs.values()) == 0:
        evs = {"hp": 116, "atk": 116, "def": 76, "spa": 0, "spd": 76, "spe": 116}

    return {
        "species": canonical_name,
        "level": 5,
        "item": item,
        "ability": ability,
        "nature": nature,
        "evs": evs,
        "ivs": ivs,
        "moves": moves[:4],
    }


def extract_teams_from_log(log: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Parse p1 and p2 revealed species, moves, items, abilities from a Showdown replay log."""
    sides: dict[str, dict[str, dict[str, Any]]] = {"p1": {}, "p2": {}}
    active_map: dict[str, str] = {}

    def ensure_mon(side: str, species: str) -> dict[str, Any]:
        sp_clean = species.split(",")[0].strip()
        if sp_clean not in sides[side]:
            sides[side][sp_clean] = {"species": sp_clean, "moves": [], "item": None, "ability": None}
        return sides[side][sp_clean]

    for line in log.splitlines():
        if not line.startswith("|"):
            continue
        parts = line.split("|")
        cmd = parts[1] if len(parts) > 1 else ""
        if cmd == "poke" and len(parts) >= 4:
            side = parts[2]
            if side in sides:
                ensure_mon(side, parts[3])
        elif cmd in ("switch", "drag", "replace") and len(parts) >= 4:
            slot = parts[2]
            side = slot[:2]
            if side in sides:
                mon = ensure_mon(side, parts[3])
                active_map[slot] = mon["species"]
        elif cmd == "move" and len(parts) >= 4:
            slot = parts[2]
            side = slot[:2]
            sp = active_map.get(slot)
            mv = parts[3].strip()
            if side in sides and sp and sp in sides[side]:
                if mv and mv not in ("Struggle",) and mv not in sides[side][sp]["moves"]:
                    sides[side][sp]["moves"].append(mv)
        elif cmd in ("-item", "-enditem") and len(parts) >= 4:
            slot = parts[2]
            side = slot[:2]
            sp = active_map.get(slot)
            if side in sides and sp and sp in sides[side] and not sides[side][sp]["item"]:
                sides[side][sp]["item"] = parts[3].strip()
        elif cmd == "-ability" and len(parts) >= 4:
            slot = parts[2]
            side = slot[:2]
            sp = active_map.get(slot)
            if side in sides and sp and sp in sides[side] and not sides[side][sp]["ability"]:
                sides[side][sp]["ability"] = parts[3].strip()

    return list(sides["p1"].values()), list(sides["p2"].values())


def split_label(team_key: str) -> str:
    h = int(hashlib.blake2b(team_key.encode("utf-8"), digest_size=4).hexdigest(), 16)
    return "val" if (h % 15 == 0) else "train"


def build_pool_for_format(
    client: httpx.Client,
    fmt: str,
    pages: int,
    max_replays: int,
    synth_teams: int,
    seed: int = 42,
) -> None:
    gen = int(fmt[3])
    rng = random.Random(seed + gen * 101)

    dex_data = json.loads((ROOT / "data" / "dex" / f"gen{gen}.json").read_text(encoding="utf-8"))
    sets_data = json.loads((ROOT / "data" / "sets" / f"{fmt}.json").read_text(encoding="utf-8"))
    stats_data = json.loads((ROOT / "data" / "stats" / f"{fmt}.json").read_text(encoding="utf-8"))
    st_mons = stats_data.get("pokemon", {})

    # Valid species pool ordered by usage
    usage_weights = {
        sp: max(float(info.get("usage", 0.0)), 1e-4)
        for sp, info in st_mons.items()
        if sp in sets_data or float(info.get("usage", 0.0)) >= 0.005
    }
    if not usage_weights:
        usage_weights = {sp: 1.0 for sp in list(sets_data.keys())[:40]}

    teams: list[dict[str, Any]] = []
    seen_keys: set[str] = set()
    replay_ids: list[str] = []

    for page in range(1, pages + 1):
        try:
            r = client.get(SEARCH_URL, params={"format": fmt, "page": page}, timeout=20.0)
            r.raise_for_status()
            rows = r.json()
            if not rows:
                break
            for row in rows:
                rid = row.get("id")
                if rid and rid not in replay_ids:
                    replay_ids.append(rid)
        except Exception as exc:
            print(f"[{fmt}] search page {page} warning: {exc}")
            break

    fetched_replays = 0
    for rid in replay_ids[:max_replays]:
        try:
            r = client.get(REPLAY_URL.format(rid=rid), timeout=20.0)
            if r.status_code != 200:
                continue
            payload = r.json()
            log = payload.get("log", "")
            if not log:
                continue
            fetched_replays += 1
            for side_idx, raw_mons in enumerate(extract_teams_from_log(log)):
                if len(raw_mons) < 4:
                    continue
                chosen_species = {m["species"] for m in raw_mons[:6]}
                full_team: list[dict[str, Any]] = []
                for m in raw_mons[:6]:
                    full_team.append(
                        pick_set_for_species(
                            m["species"], gen, sets_data, stats_data, dex_data, rng,
                            known_moves=m["moves"], known_item=m["item"], known_ability=m["ability"],
                        )
                    )
                # Pad partial Gen 3/4 unrevealed teams using teammate priors
                while len(full_team) < 6:
                    cand_weights: dict[str, float] = {}
                    for existing in full_team:
                        tm = st_mons.get(existing["species"], {}).get("teammates", {})
                        for k, v in tm.items():
                            if k not in chosen_species and k in usage_weights:
                                cand_weights[k] = cand_weights.get(k, 0.0) + float(v)
                    if not cand_weights:
                        cand_weights = {k: v for k, v in usage_weights.items() if k not in chosen_species}
                    if not cand_weights:
                        break
                    sp_new = weighted_choice(cand_weights, rng)
                    chosen_species.add(sp_new)
                    full_team.append(pick_set_for_species(sp_new, gen, sets_data, stats_data, dex_data, rng))
                if len(full_team) != 6:
                    continue
                key = "|".join(sorted(to_id(x["species"]) for x in full_team)) + f"#{rid}#p{side_idx+1}"
                if key in seen_keys:
                    continue
                seen_keys.add(key)
                teams.append({
                    "id": f"{fmt}_{rid}_p{side_idx+1}",
                    "source": "replay",
                    "split": split_label("|".join(sorted(to_id(x["species"]) for x in full_team))),
                    "pokemon": full_team,
                })
        except Exception as exc:
            print(f"[{fmt}] replay {rid} warning: {exc}")

    # Add usage-stat synthetic teams (teammate-coherent)
    for i in range(synth_teams):
        lead_weights = {
            sp: max(float(st_mons.get(sp, {}).get("lead", 0.0)) + 0.02 * usage_weights.get(sp, 0.0), 1e-4)
            for sp in usage_weights
        }
        chosen: list[str] = [weighted_choice(lead_weights, rng)]
        chosen_set = set(chosen)
        while len(chosen) < 6:
            cand: dict[str, float] = {}
            for sp in chosen:
                for tm, w in st_mons.get(sp, {}).get("teammates", {}).items():
                    if tm not in chosen_set and tm in usage_weights:
                        cand[tm] = cand.get(tm, 0.0) + float(w)
            if not cand:
                cand = {k: v for k, v in usage_weights.items() if k not in chosen_set}
            sp_next = weighted_choice(cand, rng)
            chosen.append(sp_next)
            chosen_set.add(sp_next)
        full_team = [pick_set_for_species(sp, gen, sets_data, stats_data, dex_data, rng) for sp in chosen]
        sig = "|".join(sorted(to_id(x["species"]) for x in full_team))
        teams.append({
            "id": f"{fmt}_synth_{i}",
            "source": "usage_synth",
            "split": split_label(sig),
            "pokemon": full_team,
        })

    out_dir = ROOT / "data" / "teams"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{fmt}_pool.json"
    out_path.write_text(json.dumps({"format": fmt, "gen": gen, "teams": teams}, separators=(",", ":")), encoding="utf-8")

    n_train = sum(1 for t in teams if t["split"] == "train")
    n_val = len(teams) - n_train
    n_rep = sum(1 for t in teams if t["source"] == "replay")
    print(
        f"[{fmt}] replays={fetched_replays} -> replay_teams={n_rep}, synth={synth_teams}, "
        f"total={len(teams)} (train={n_train}, val={n_val}) ({out_path.stat().st_size/1024:.1f} KB)"
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--formats", nargs="*", default=FORMATS)
    ap.add_argument("--pages", type=int, default=1, help="Showdown replay search pages per format")
    ap.add_argument("--max-replays", type=int, default=12, help="Max replays to fetch per format")
    ap.add_argument("--synth-teams", type=int, default=40, help="Usage-stat synthetic teams per format")
    args = ap.parse_args()

    with httpx.Client(headers={"User-Agent": "lc-battle-helper/0.1"}) as client:
        for fmt in args.formats:
            build_pool_for_format(client, fmt, args.pages, args.max_replays, args.synth_teams)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
