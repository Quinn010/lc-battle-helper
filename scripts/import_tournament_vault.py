#!/usr/bin/env python3
"""
Stream and ingest real Smogon LC tournament replays from `ps-tournament-vault.xlsx`
(stdlib zipfile + xml.etree.ElementTree.iterparse — zero heavy dependencies).

For each of Gen 3, 4, 5, 6, 7, 8 LC:
  1. Filters out non-standard sub-formats (LC UU, Doubles, NatDex, Draft, etc.) and <3-turn forfeits.
  2. Parses exact leads, team compositions, revealed items, and revealed moves.
  3. Enriches `data/stats/gen{g}lc.json` (65% tournament vault + 35% existing Smogon stats, keeping
     existing EV spreads & abilities).
  4. Reconstructs deduplicated, Lead-first 6-mon teams into `data/teams/gen{g}lc_pool.json`
     (minified JSON, deterministic 14/15 train vs 1/15 val split), validating EVERY team against
     Rust `lc_sim.Battle`.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import random
import re
import sys
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import lc_sim

NS = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
REL_NS = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"

SHEET_TO_FMT = {
    "Gen 3 LC": "gen3lc",
    "Gen 4 LC": "gen4lc",
    "Gen 5 LC": "gen5lc",
    "Gen 6 LC": "gen6lc",
    "Gen 7 LC": "gen7lc",
    "Gen 8 LC": "gen8lc",
}

DEFAULT_ITEMS = {
    3: "Oran Berry",
    4: "Oran Berry",
    5: "Eviolite",
    6: "Eviolite",
    7: "Eviolite",
    8: "Eviolite",
}

SUBFORMAT_RE = re.compile(
    r"\b(uu|ru|nu|pu|zu|ubers|draft|doubles|vgc|mono|monotype|1v1|natdex|nfe|cap|bh|aaa|stab|rand|random|blitz|anything|ag|ou|lc\s*uu|suspect\s*test)\b",
    re.I,
)

COSMETIC_PREFIXES = (
    ("shellos", "Shellos"),
    ("deerling", "Deerling"),
    ("flabebe", "Flabebe"),
    ("burmy", "Burmy"),
    ("frillish", "Frillish"),
    ("gastrodon", "Gastrodon"),
    ("sawsbuck", "Sawsbuck"),
    ("vivillon", "Vivillon"),
    ("minior", "Minior"),
    ("sinistea", "Sinistea"),
    ("polteageist", "Polteageist"),
    ("alcremie", "Alcremie"),
    ("basculin", "Basculin"),
)

SET_ENTRY_RE = re.compile(r"^([^@(]+?)(?:\s*@([^(]+?))?(?:\s*\(([^)]*)\))?$")


def to_id(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", (s or "").lower())


def col_letter(ref: str) -> str:
    return "".join(ch for ch in ref if ch.isalpha())


def parse_spread(spread_str: str) -> tuple[str, dict[str, int]]:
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


def find_lc_sheets(z: zipfile.ZipFile, wanted_fmts: set[str]) -> dict[str, str]:
    rels: dict[str, str] = {}
    rr = ET.fromstring(z.read("xl/_rels/workbook.xml.rels"))
    for rel in rr:
        rels[rel.attrib["Id"]] = rel.attrib["Target"]
    wb = ET.fromstring(z.read("xl/workbook.xml"))
    out: dict[str, str] = {}
    for sh in wb.findall(f".//{NS}sheet"):
        name = sh.attrib.get("name", "")
        fmt = SHEET_TO_FMT.get(name)
        if fmt and fmt in wanted_fmts:
            rid = sh.attrib.get(f"{REL_NS}id", "")
            tgt = rels.get(rid, "")
            if tgt:
                out[fmt] = "xl/" + tgt.lstrip("/")
    return out


def iter_sheet_rows(z: zipfile.ZipFile, xml_path: str):
    with z.open(xml_path) as f:
        n = 0
        for _ev, el in ET.iterparse(f, events=("end",)):
            if el.tag == NS + "row":
                n += 1
                if n == 1:
                    el.clear()
                    continue
                row: dict[str, str] = {}
                for c in el.findall(NS + "c"):
                    col = col_letter(c.attrib.get("r", ""))
                    if c.attrib.get("t") == "inlineStr":
                        is_el = c.find(NS + "is")
                        val = "".join(x.text or "" for x in is_el.iter(NS + "t")) if is_el is not None else ""
                    else:
                        v_el = c.find(NS + "v")
                        val = v_el.text if (v_el is not None and v_el.text is not None) else ""
                    row[col] = val
                el.clear()
                yield row


def normalize_species(raw: str, dex_species: dict[str, Any], name_by_id: dict[str, str]) -> str | None:
    s = (raw or "").split(",")[0].strip()
    if not s:
        return None
    # Preserve real regional/gender forms while stripping cosmetic suffixes
    sid = to_id(s)
    if sid in dex_species:
        return dex_species[sid]["name"]
    if sid in name_by_id:
        return name_by_id[sid]
    base_name = s.split("-")[0].strip()
    bid = to_id(base_name)
    for pref, canon in COSMETIC_PREFIXES:
        if sid.startswith(pref):
            cid = to_id(canon)
            if cid in dex_species:
                return dex_species[cid]["name"]
    if bid in dex_species and not any(x in sid for x in ("alola", "galar", "hisui", "paldea", "mega")):
        return dex_species[bid]["name"]
    return None


def parse_revealed_sets(
    raw_sets: str,
    dex_species: dict[str, Any],
    name_by_id: dict[str, str],
    item_by_id: dict[str, str],
    move_by_id: dict[str, str],
) -> dict[str, dict[str, Any]]:
    parsed: dict[str, dict[str, Any]] = {}
    if not raw_sets:
        return parsed
    for chunk in raw_sets.split("|"):
        entry = chunk.strip()
        if not entry:
            continue
        m = SET_ENTRY_RE.match(entry)
        if not m:
            continue
        sp_raw, it_raw, mv_raw = m.group(1), m.group(2), m.group(3)
        sp = normalize_species(sp_raw, dex_species, name_by_id)
        if not sp:
            continue
        item = ""
        if it_raw:
            it_id = to_id(it_raw)
            if it_id in item_by_id:
                item = item_by_id[it_id]
        moves: list[str] = []
        if mv_raw:
            for mv_part in mv_raw.split("/"):
                mp = mv_part.strip()
                if not mp or mp.lower() == "struggle":
                    continue
                if mp.lower() == "hidden power":
                    if "Hidden Power" not in moves:
                        moves.append("Hidden Power")
                    continue
                mid = to_id(mp)
                if mid in move_by_id:
                    mn = move_by_id[mid]
                    if mn not in moves:
                        moves.append(mn)
        parsed[sp] = {"item": item, "moves": moves[:4]}
    return parsed


def resolve_hidden_power(
    species: str,
    sets_data: dict[str, Any],
    st_info: dict[str, Any],
    move_by_id: dict[str, str],
    rng: random.Random,
    existing_ids: set[str],
) -> str:
    hp_weights: dict[str, float] = {}
    for mv, w in st_info.get("moves", {}).items():
        if mv.startswith("Hidden Power ") and to_id(mv) in move_by_id and to_id(mv) not in existing_ids:
            hp_weights[mv] = float(w)
    for set_d in sets_data.get(species, {}).values():
        for mv in set_d.get("moves", []):
            mvs = mv if isinstance(mv, list) else [mv]
            for m in mvs:
                if isinstance(m, str) and m.startswith("Hidden Power ") and to_id(m) in move_by_id and to_id(m) not in existing_ids:
                    hp_weights[m] = max(hp_weights.get(m, 0.0), 0.12)
    if hp_weights:
        return weighted_choice(hp_weights, rng)
    for fallback in ("Hidden Power Fire", "Hidden Power Ground", "Hidden Power Ice", "Hidden Power Grass"):
        if to_id(fallback) in move_by_id and to_id(fallback) not in existing_ids:
            return fallback
    return "Hidden Power Fire" if "hiddenpowerfire" in move_by_id else "Hidden Power"


def choose_conditioned_set(
    species: str,
    gen: int,
    known_item: str,
    known_moves: list[str],
    sets_data: dict[str, Any],
    st_info: dict[str, Any],
    dex_species: dict[str, Any],
    move_by_id: dict[str, str],
    item_by_id: dict[str, str],
    rng: random.Random,
) -> dict[str, Any]:
    sp_id = to_id(species)
    sp_info = dex_species.get(sp_id, {})
    canon = sp_info.get("name", species)
    legal_abs = [a for a in sp_info.get("abilities", {}).values() if a]
    default_ab = legal_abs[0] if legal_abs else ""

    sp_sets = sets_data.get(canon, {})
    nature = "Jolly"
    evs = {"hp": 0, "atk": 0, "def": 0, "spa": 0, "spd": 0, "spe": 0}
    ivs = {"hp": 31, "atk": 31, "def": 31, "spa": 31, "spd": 31, "spe": 31}
    item = known_item if (known_item and to_id(known_item) in item_by_id) else ""
    ability = ""

    # Resolve generic Hidden Power before set matching
    resolved_moves: list[str] = []
    seen_ids: set[str] = set()
    for mv in known_moves:
        if mv == "Hidden Power":
            hp_mv = resolve_hidden_power(canon, sets_data, st_info, move_by_id, rng, seen_ids)
            if to_id(hp_mv) not in seen_ids:
                resolved_moves.append(hp_mv)
                seen_ids.add(to_id(hp_mv))
        elif to_id(mv) in move_by_id and to_id(mv) not in seen_ids:
            resolved_moves.append(move_by_id[to_id(mv)])
            seen_ids.add(to_id(mv))

    # Score candidate Smogon sets by agreement with revealed item & moves
    chosen_set: dict[str, Any] | None = None
    if sp_sets:
        scored: list[tuple[float, dict[str, Any]]] = []
        for s in sp_sets.values():
            sc = 1.0
            it_v = s.get("item")
            it_list = it_v if isinstance(it_v, list) else ([it_v] if it_v else [])
            if item and any(to_id(x) == to_id(item) for x in it_list):
                sc += 5.0
            s_mv_ids: set[str] = set()
            for mv in s.get("moves", []):
                mvs = mv if isinstance(mv, list) else [mv]
                for x in mvs:
                    if isinstance(x, str):
                        s_mv_ids.add(to_id(x))
            sc += 1.5 * len(seen_ids & s_mv_ids)
            scored.append((sc, s))
        max_sc = max(x[0] for x in scored)
        top_sets = [x[1] for x in scored if x[0] >= max_sc - 0.5]
        chosen_set = rng.choice(top_sets)

    if chosen_set is not None:
        nat_v = chosen_set.get("nature", "Jolly")
        nature = rng.choice(nat_v) if isinstance(nat_v, list) else str(nat_v)
        raw_evs = chosen_set.get("evs", {})
        ev_d = rng.choice(raw_evs) if (isinstance(raw_evs, list) and raw_evs) else (raw_evs if isinstance(raw_evs, dict) else {})
        for k, v in ev_d.items():
            if k in evs:
                evs[k] = int(v)
        raw_ivs = chosen_set.get("ivs", {})
        iv_d = rng.choice(raw_ivs) if (isinstance(raw_ivs, list) and raw_ivs) else (raw_ivs if isinstance(raw_ivs, dict) else {})
        for k, v in iv_d.items():
            if k in ivs:
                ivs[k] = int(v)
        if not item:
            it_v = chosen_set.get("item")
            cand_it = rng.choice(it_v) if isinstance(it_v, list) else (str(it_v) if it_v else "")
            if cand_it and to_id(cand_it) in item_by_id:
                item = item_by_id[to_id(cand_it)]
        ab_v = chosen_set.get("ability")
        cand_ab = rng.choice(ab_v) if isinstance(ab_v, list) else (str(ab_v) if ab_v else "")
        if cand_ab and (not legal_abs or cand_ab in legal_abs):
            ability = cand_ab
        for mv in chosen_set.get("moves", []):
            if len(resolved_moves) >= 4:
                break
            mvs = mv if isinstance(mv, list) else [mv]
            valid = [move_by_id[to_id(x)] for x in mvs if isinstance(x, str) and to_id(x) in move_by_id and to_id(x) not in seen_ids]
            if valid:
                pick = rng.choice(valid)
                resolved_moves.append(pick)
                seen_ids.add(to_id(pick))
    elif st_info.get("spreads"):
        sp_str = weighted_choice(st_info["spreads"], rng)
        nature, evs = parse_spread(sp_str)

    if not item:
        cand_items = {k: v for k, v in st_info.get("items", {}).items() if to_id(k) in item_by_id}
        pick_it = weighted_choice(cand_items, rng, DEFAULT_ITEMS.get(gen, "Oran Berry"))
        item = item_by_id.get(to_id(pick_it), DEFAULT_ITEMS.get(gen, "Oran Berry"))

    if not ability:
        cand_abs = {k: v for k, v in st_info.get("abilities", {}).items() if not legal_abs or k in legal_abs}
        ability = weighted_choice(cand_abs, rng, default_ab)

    # Top up moves from blended usage stats
    if len(resolved_moves) < 4:
        mv_pool = {
            move_by_id[to_id(m)]: float(w)
            for m, w in st_info.get("moves", {}).items()
            if m and m != "Nothing" and to_id(m) in move_by_id and to_id(m) not in seen_ids
        }
        while len(resolved_moves) < 4 and mv_pool:
            pick = weighted_choice(mv_pool, rng)
            resolved_moves.append(pick)
            seen_ids.add(to_id(pick))
            mv_pool.pop(pick, None)

    if not resolved_moves:
        resolved_moves = ["Tackle"]

    if sum(evs.values()) == 0:
        evs = {"hp": 116, "atk": 116, "def": 76, "spa": 0, "spd": 76, "spe": 116}

    return {
        "species": canon,
        "level": 5,
        "item": item,
        "ability": ability,
        "nature": nature,
        "evs": evs,
        "ivs": ivs,
        "moves": resolved_moves[:4],
    }


def blend_dist(vault_cnt: dict[str, float], old_dist: dict[str, float], vault_w: float = 0.65, cap: int = 24) -> dict[str, float]:
    v_tot = sum(vault_cnt.values())
    o_tot = sum(old_dist.values())
    if v_tot <= 0 and o_tot <= 0:
        return {}
    if v_tot <= 0:
        keys = sorted(old_dist.items(), key=lambda kv: kv[1], reverse=True)[:cap]
        tot = sum(v for _, v in keys) or 1.0
        return {k: round(v / tot, 4) for k, v in keys}
    if o_tot <= 0:
        keys = sorted(vault_cnt.items(), key=lambda kv: kv[1], reverse=True)[:cap]
        tot = sum(v for _, v in keys) or 1.0
        return {k: round(v / tot, 4) for k, v in keys}
    merged: dict[str, float] = {}
    for k, v in vault_cnt.items():
        merged[k] = merged.get(k, 0.0) + vault_w * (v / v_tot)
    for k, v in old_dist.items():
        merged[k] = merged.get(k, 0.0) + (1.0 - vault_w) * (v / o_tot)
    top = sorted(merged.items(), key=lambda kv: kv[1], reverse=True)[:cap]
    tot = sum(v for _, v in top) or 1.0
    return {k: round(v / tot, 4) for k, v in top}


def split_label(sig: str) -> str:
    h = int(hashlib.blake2b(sig.encode("utf-8"), digest_size=4).hexdigest(), 16)
    return "val" if (h % 15 == 0) else "train"


def process_format(z: zipfile.ZipFile, fmt: str, xml_path: str, seed: int = 42) -> dict[str, Any]:
    gen = int(fmt[3])
    rng = random.Random(seed + gen * 313)

    dex_path = ROOT / "data" / "dex" / f"gen{gen}.json"
    dex_data = json.loads(dex_path.read_text(encoding="utf-8"))
    dex_species = dex_data["species"]
    name_by_id = {to_id(v["name"]): v["name"] for v in dex_species.values()}
    item_by_id = {to_id(k): v["name"] for k, v in dex_data["items"].items()}
    item_by_id.update({to_id(v["name"]): v["name"] for v in dex_data["items"].values()})
    move_by_id = {to_id(k): v["name"] for k, v in dex_data["moves"].items()}
    move_by_id.update({to_id(v["name"]): v["name"] for v in dex_data["moves"].values()})
    rust_dex = lc_sim.Dex(str(dex_path))

    sets_data = json.loads((ROOT / "data" / "sets" / f"{fmt}.json").read_text(encoding="utf-8"))
    stats_path = ROOT / "data" / "stats" / f"{fmt}.json"
    old_stats = json.loads(stats_path.read_text(encoding="utf-8")) if stats_path.exists() else {"battles": 0, "pokemon": {}}
    old_mons = old_stats.get("pokemon", {})

    raw_rows = 0
    filtered_subfmt = 0
    filtered_short = 0
    kept_games = 0
    skipped_invalid_team = 0

    # Empirical vault stats
    sp_count: collections.Counter[str] = collections.Counter()
    sp_lead: collections.Counter[str] = collections.Counter()
    sp_items: dict[str, collections.Counter[str]] = collections.defaultdict(collections.Counter)
    sp_moves: dict[str, collections.Counter[str]] = collections.defaultdict(collections.Counter)
    sp_teammates: dict[str, collections.Counter[str]] = collections.defaultdict(collections.Counter)

    raw_team_entries: list[dict[str, Any]] = []
    min_sp = 6 if gen >= 5 else 4

    for row in iter_sheet_rows(z, xml_path):
        raw_rows += 1
        tour = row.get("C", "")
        if SUBFORMAT_RE.search(tour):
            filtered_subfmt += 1
            continue
        try:
            turns = int(float(row.get("D", "0") or 0))
        except ValueError:
            turns = 0
        if turns < 3:
            filtered_short += 1
            continue

        kept_games += 1
        for side_prefix, lead_c, team_c, sets_c in (
            ("p1", "H", "I", "J"),
            ("p2", "M", "N", "O"),
        ):
            raw_team_str = row.get(team_c, "")
            if not raw_team_str:
                continue
            sp_list: list[str] = []
            invalid = False
            for part in raw_team_str.split("/"):
                sp = normalize_species(part, dex_species, name_by_id)
                if not sp:
                    invalid = True
                    break
                if sp not in sp_list:
                    sp_list.append(sp)
            if invalid or len(sp_list) < min_sp or len(sp_list) > 6:
                skipped_invalid_team += 1
                continue

            lead_sp = normalize_species(row.get(lead_c, ""), dex_species, name_by_id)
            if lead_sp and lead_sp in sp_list:
                sp_list = [lead_sp] + [x for x in sp_list if x != lead_sp]
            else:
                lead_sp = sp_list[0]

            rev_sets = parse_revealed_sets(row.get(sets_c, ""), dex_species, name_by_id, item_by_id, move_by_id)

            # Accumulate empirical stats
            sp_lead[lead_sp] += 1
            for sp in sp_list:
                sp_count[sp] += 1
                rs = rev_sets.get(sp, {})
                if rs.get("item"):
                    sp_items[sp][rs["item"]] += 1
                for mv in rs.get("moves", []):
                    if mv != "Hidden Power":
                        sp_moves[sp][mv] += 1
                for tm in sp_list:
                    if tm != sp:
                        sp_teammates[sp][tm] += 1

            raw_team_entries.append({
                "lead": lead_sp,
                "species": sp_list,
                "sets": rev_sets,
                "side": side_prefix,
                "replay": row.get("Q", ""),
            })

    # Pass 1: enrich data/stats/{fmt}.json (65% vault + 35% existing Smogon stats)
    total_team_slots = max(1, sum(sp_count.values()) / 6.0)
    total_leads = max(1, sum(sp_lead.values()))
    all_species = set(old_mons.keys()) | set(sp_count.keys())
    blended_mons: dict[str, Any] = {}

    for sp in sorted(all_species, key=lambda s: (sp_count.get(s, 0) / total_team_slots) * 0.65 + float(old_mons.get(s, {}).get("usage", 0.0)) * 0.35, reverse=True):
        om = old_mons.get(sp, {})
        v_usage = sp_count.get(sp, 0) / total_team_slots
        o_usage = float(om.get("usage", 0.0))
        if v_usage <= 0 and o_usage < 0.002:
            continue
        usage = round(0.65 * v_usage + 0.35 * o_usage, 4) if (sp_count.get(sp, 0) > 0 and om) else round(v_usage or o_usage, 4)
        v_lead = sp_lead.get(sp, 0) / total_leads
        o_lead = float(om.get("lead", 0.0))
        lead = round(0.65 * v_lead + 0.35 * o_lead, 4) if (sp_count.get(sp, 0) > 0 and om) else round(v_lead or o_lead, 4)

        sp_info = dex_species.get(to_id(sp), {})
        legal_abs = [a for a in sp_info.get("abilities", {}).values() if a]
        abilities = om.get("abilities") or ({ab: round(1.0 / len(legal_abs), 4) for ab in legal_abs} if legal_abs else {"": 1.0})
        spreads = om.get("spreads") or {"Jolly:0/236/0/0/0/236": 0.5, "Timid:0/0/0/236/0/236": 0.5}

        items = blend_dist(dict(sp_items[sp]), om.get("items", {}), vault_w=0.65, cap=16)
        moves = blend_dist(dict(sp_moves[sp]), om.get("moves", {}), vault_w=0.65, cap=24)
        teammates = blend_dist(dict(sp_teammates[sp]), om.get("teammates", {}), vault_w=0.65, cap=24)

        blended_mons[sp] = {
            "usage": usage,
            "lead": lead,
            "count": int(om.get("count", 0)) + int(sp_count.get(sp, 0)),
            "abilities": abilities,
            "items": items,
            "spreads": spreads,
            "moves": moves,
            "teammates": teammates,
        }

    new_stats = {
        "battles": int(old_stats.get("battles", 0)) + kept_games,
        "vault_games": kept_games,
        "pokemon": blended_mons,
    }
    stats_path.write_text(json.dumps(new_stats, separators=(",", ":")), encoding="utf-8")

    # Pass 2: reconstruct deduplicated 6-mon tournament teams
    dedup_teams: list[dict[str, Any]] = []
    seen_sigs: set[str] = set()
    validation_failures = 0

    for entry in raw_team_entries:
        sp_list = list(entry["species"])
        lead_sp = entry["lead"]
        rev_sets = entry["sets"]

        # Pad 4-5 mon Gen 3/4 teams to 6 using tournament teammate co-occurrence
        if len(sp_list) < 6:
            tm_scores: dict[str, float] = {}
            for s in sp_list:
                for tm, w in sp_teammates.get(s, {}).items():
                    if tm not in sp_list and to_id(tm) in dex_species:
                        tm_scores[tm] = tm_scores.get(tm, 0.0) + float(w)
            while len(sp_list) < 6 and tm_scores:
                pick = weighted_choice(tm_scores, rng)
                sp_list.append(pick)
                tm_scores.pop(pick, None)
            if len(sp_list) < 6:
                for fallback_sp in sp_count.keys():
                    if fallback_sp not in sp_list and to_id(fallback_sp) in dex_species:
                        sp_list.append(fallback_sp)
                        if len(sp_list) >= 6:
                            break
        if len(sp_list) != 6:
            continue

        # Dedup key captures lead + species core + revealed items/moves signature
        sig_parts = []
        for s in sorted(sp_list):
            rs = rev_sets.get(s, {})
            it_s = to_id(rs.get("item", ""))
            mv_s = ",".join(sorted(to_id(m) for m in rs.get("moves", [])))
            sig_parts.append(f"{to_id(s)}@{it_s}({mv_s})")
        sig = f"{to_id(lead_sp)}|" + ";".join(sig_parts)
        if sig in seen_sigs:
            continue
        seen_sigs.add(sig)

        team_mons = []
        for s in sp_list:
            rs = rev_sets.get(s, {})
            mon = choose_conditioned_set(
                s, gen, rs.get("item", ""), rs.get("moves", []),
                sets_data, blended_mons.get(s, {}), dex_species, move_by_id, item_by_id, rng,
            )
            team_mons.append(mon)

        # Validate every reconstructed team in Rust lc_sim
        try:
            _ = lc_sim.Battle(rust_dex, team_mons, team_mons)
        except Exception:
            validation_failures += 1
            continue

        dedup_teams.append({
            "source": "smogon_tournament_vault",
            "split": split_label(sig),
            "pokemon": team_mons,
        })

    # Ensure >= 30 val teams
    val_cnt = sum(1 for t in dedup_teams if t["split"] == "val")
    if val_cnt < 30 and len(dedup_teams) >= 60:
        for t in dedup_teams:
            if t["split"] != "val":
                t["split"] = "val"
                val_cnt += 1
                if val_cnt >= 30:
                    break
    train_cnt = len(dedup_teams) - val_cnt

    pool_path = ROOT / "data" / "teams" / f"{fmt}_pool.json"
    pool_payload = {
        "format": fmt,
        "gen": gen,
        "source": "smogon_tournament_vault",
        "vault_games": kept_games,
        "teams": dedup_teams,
    }
    pool_path.write_text(json.dumps(pool_payload, separators=(",", ":")), encoding="utf-8")

    # Top 10 species & top non-trivial moves/items
    top_species = sp_count.most_common(10)
    all_items: collections.Counter[str] = collections.Counter()
    all_moves: collections.Counter[str] = collections.Counter()
    for sp, ic in sp_items.items():
        all_items.update(ic)
    for sp, mc in sp_moves.items():
        all_moves.update(mc)

    return {
        "format": fmt,
        "raw_rows": raw_rows,
        "filtered_subfmt": filtered_subfmt,
        "filtered_short": filtered_short,
        "kept_games": kept_games,
        "skipped_invalid_team": skipped_invalid_team,
        "teams": len(dedup_teams),
        "train": train_cnt,
        "val": val_cnt,
        "validation_failures": validation_failures,
        "pool_mb": pool_path.stat().st_size / 1e6,
        "stats_kb": stats_path.stat().st_size / 1e3,
        "top_species": top_species,
        "top_items": all_items.most_common(8),
        "top_moves": all_moves.most_common(8),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Import Smogon Tournament Vault xlsx into LC pools & stats")
    ap.add_argument("--xlsx", required=True, help="Path to ps-tournament-vault.xlsx")
    ap.add_argument("--formats", nargs="+", default=["gen3lc", "gen4lc", "gen5lc", "gen6lc", "gen7lc", "gen8lc"])
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    xlsx_path = Path(args.xlsx)
    if not xlsx_path.exists():
        print(f"ERROR: Missing {xlsx_path}", file=sys.stderr)
        return 1

    wanted = set(args.formats)
    summaries = []
    with zipfile.ZipFile(xlsx_path) as z:
        sheet_map = find_lc_sheets(z, wanted)
        for fmt in args.formats:
            xp = sheet_map.get(fmt)
            if not xp:
                print(f"[skip] Sheet not found for {fmt}")
                continue
            print(f"[{fmt}] Parsing {xp} ...", flush=True)
            info = process_format(z, fmt, xp, seed=args.seed)
            summaries.append(info)
            print(
                f"  raw={info['raw_rows']} subfmt_drop={info['filtered_subfmt']} short_drop={info['filtered_short']} "
                f"kept_games={info['kept_games']} invalid_teams={info['skipped_invalid_team']} "
                f"-> {info['teams']} unique 6-mon teams ({info['train']} train / {info['val']} val) "
                f"val_fail={info['validation_failures']} | pool={info['pool_mb']:.2f}MB stats={info['stats_kb']:.1f}KB",
                flush=True,
            )

    print("\n=== TOP TOURNAMENT SPECIES & ITEMS BY GEN ===")
    for s in summaries:
        sp_str = ", ".join(f"{k}({v})" for k, v in s["top_species"][:8])
        it_str = ", ".join(f"{k}({v})" for k, v in s["top_items"][:6])
        print(f"{s['format'].upper()}: {sp_str}")
        print(f"   items: {it_str}")

    total_pool_mb = sum(s["pool_mb"] for s in summaries)
    total_teams = sum(s["teams"] for s in summaries)
    print(f"\nTOTAL: {total_teams:,} unique tournament teams | {total_pool_mb:.2f} MB across {len(summaries)} formats")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
