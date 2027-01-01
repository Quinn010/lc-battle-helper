"""
Load gen-accurate Dex, Smogon LC sets, and Smogon LC usage stats for Gen 3-8 LC.
Provides Lv. 5 candidate set generation and teammate co-occurrence priors
(crucial for Gen 4 DPP & Gen 3 ADV no-Team-Preview formats!).
"""

from __future__ import annotations

import json
import random
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

import lc_sim

ROOT = Path(__file__).resolve().parents[2]
STATS = ("hp", "atk", "def", "spa", "spd", "spe")

NATURES: dict[str, tuple[str | None, str | None]] = {
    "Hardy": (None, None), "Lonely": ("atk", "def"), "Brave": ("atk", "spe"),
    "Adamant": ("atk", "spa"), "Naughty": ("atk", "spd"), "Bold": ("def", "atk"),
    "Docile": (None, None), "Relaxed": ("def", "spe"), "Impish": ("def", "spa"),
    "Lax": ("def", "spd"), "Timid": ("spe", "atk"), "Hasty": ("spe", "def"),
    "Serious": (None, None), "Jolly": ("spe", "spa"), "Naive": ("spe", "spd"),
    "Modest": ("spa", "atk"), "Mild": ("spa", "def"), "Quiet": ("spa", "spe"),
    "Bashful": (None, None), "Rash": ("spa", "spd"), "Calm": ("spd", "atk"),
    "Gentle": ("spd", "def"), "Sassy": ("spd", "spe"), "Careful": ("spd", "spa"),
    "Quirky": (None, None),
}

DEFAULT_LC_ITEM = {
    3: "Oran Berry",
    4: "Oran Berry",
    5: "Eviolite",
    6: "Eviolite",
    7: "Eviolite",
    8: "Eviolite",
}


def to_id(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(s).lower())


def nature_mult_10(nature: str, stat: str) -> int:
    plus, minus = NATURES.get(nature, (None, None))
    if plus == stat:
        return 11
    if minus == stat:
        return 9
    return 10


def calc_all_stats(
    base_stats: dict[str, int],
    evs: dict[str, int],
    ivs: dict[str, int],
    nature: str,
    level: int = 5,
) -> dict[str, int]:
    out: dict[str, int] = {}
    for s in STATS:
        b = int(base_stats.get(s, 50))
        ev = int(evs.get(s, 0))
        iv = int(ivs.get(s, 31))
        out[s] = lc_sim.calc_stat(b, iv, ev, level, nature_mult_10(nature, s), s == "hp")
    return out


def parse_spread(spread_str: str) -> tuple[str, dict[str, int]]:
    parts = spread_str.split(":")
    nature = parts[0] if parts else "Serious"
    vals = [int(x) for x in parts[1].split("/")] if len(parts) > 1 else [0] * 6
    evs = {k: (vals[i] if i < len(vals) else 0) for i, k in enumerate(STATS)}
    return nature, evs


def normalize_format(fmt: str) -> str:
    fid = to_id(fmt)
    if fid in ("gen4lc", "dpplc", "gen4littlecup"):
        return "gen4lc"
    if fid in ("gen3lc", "advlc", "gen3littlecup"):
        return "gen3lc"
    if fid in ("gen5lc", "bwlc", "bw2lc", "gen5littlecup"):
        return "gen5lc"
    if fid in ("gen6lc", "oraslc", "xylc", "gen6littlecup"):
        return "gen6lc"
    if fid in ("gen7lc", "usumlc", "smlc", "gen7littlecup"):
        return "gen7lc"
    if fid in ("gen8lc", "sslc", "swshlc", "gen8littlecup"):
        return "gen8lc"
    return fid if fid.startswith("gen") and fid.endswith("lc") else "gen4lc"


class LCSetLibrary:
    def __init__(self, fmt: str):
        self.fmt = normalize_format(fmt)
        self.gen = int(self.fmt[3])
        self.dex_path = ROOT / "data" / "dex" / f"gen{self.gen}.json"
        self.dex_json = json.loads(self.dex_path.read_text(encoding="utf-8"))
        self.rust_dex = lc_sim.Dex(str(self.dex_path))

        sets_path = ROOT / "data" / "sets" / f"{self.fmt}.json"
        stats_path = ROOT / "data" / "stats" / f"{self.fmt}.json"
        self.sets: dict[str, Any] = json.loads(sets_path.read_text(encoding="utf-8")) if sets_path.exists() else {}
        self.stats: dict[str, Any] = json.loads(stats_path.read_text(encoding="utf-8")) if stats_path.exists() else {"battles": 0, "pokemon": {}}

        self._name_by_id: dict[str, str] = {}
        for sp_id, info in self.dex_json["species"].items():
            self._name_by_id[sp_id] = info["name"]
            self._name_by_id[to_id(info["name"])] = info["name"]

        self._move_name_by_id: dict[str, str] = {k: v["name"] for k, v in self.dex_json["moves"].items()}
        self._item_name_by_id: dict[str, str] = {k: v["name"] for k, v in self.dex_json["items"].items()}
        self._abil_name_by_id: dict[str, str] = {k: v["name"] for k, v in self.dex_json["abilities"].items()}

    def canonical_species(self, name: str) -> str:
        clean = name.split(",")[0].strip()
        return self._name_by_id.get(to_id(clean), clean)

    def species_info(self, name: str) -> dict[str, Any]:
        sp_id = to_id(self.canonical_species(name))
        return self.dex_json["species"].get(sp_id, {
            "id": sp_id,
            "name": name,
            "types": ["Normal"],
            "baseStats": {"hp": 50, "atk": 50, "def": 50, "spa": 50, "spd": 50, "spe": 50},
            "abilities": {"0": ""},
            "weightkg": 10.0,
            "nfe": True,
        })

    def legal_abilities(self, species: str) -> list[str]:
        info = self.species_info(species)
        abs_list = [a for a in info.get("abilities", {}).values() if a]
        return list(dict.fromkeys(abs_list)) or [""]

    def move_info(self, move_name: str) -> dict[str, Any]:
        return self.dex_json["moves"].get(to_id(move_name), {
            "name": move_name,
            "type": "Normal",
            "category": "Physical",
            "basePower": 0,
            "accuracy": 100,
            "pp": 5,
            "priority": 0,
        })

    def usage_info(self, species: str) -> dict[str, Any]:
        canon = self.canonical_species(species)
        return self.stats.get("pokemon", {}).get(canon, {})

    def item_priors(self, species: str) -> dict[str, float]:
        canon = self.canonical_species(species)
        out: dict[str, float] = {}
        st = self.usage_info(canon).get("items", {})
        for k, v in st.items():
            if k and k != "Nothing":
                out[k] = float(v)
        # Boost items appearing in curated Smogon LC analyses
        for set_data in self.sets.get(canon, {}).values():
            it = set_data.get("item")
            items = it if isinstance(it, list) else ([it] if it else [])
            for name in items:
                if name:
                    out[name] = max(out.get(name, 0.0), 0.08)
        if not out:
            out[DEFAULT_LC_ITEM.get(self.gen, "Oran Berry")] = 1.0
        # Ensure common LC items remain possible with tiny smoothing floor
        for core_item in (["Oran Berry", "Choice Scarf", "Life Orb", "Focus Sash", "Berry Juice"] if self.gen <= 4
                          else ["Eviolite", "Berry Juice", "Choice Scarf", "Life Orb", "Focus Sash"]):
            out.setdefault(core_item, 0.005)
        total = sum(out.values())
        return {k: v / total for k, v in sorted(out.items(), key=lambda kv: kv[1], reverse=True)}

    def ability_priors(self, species: str) -> dict[str, float]:
        legal = self.legal_abilities(species)
        st = self.usage_info(species).get("abilities", {})
        out: dict[str, float] = {}
        for ab in legal:
            out[ab] = max(float(st.get(ab, 0.0)), 0.02)
        total = sum(out.values()) or 1.0
        return {k: v / total for k, v in sorted(out.items(), key=lambda kv: kv[1], reverse=True)}

    def move_priors(self, species: str) -> dict[str, float]:
        canon = self.canonical_species(species)
        out: dict[str, float] = {}
        for m, w in self.usage_info(canon).get("moves", {}).items():
            if m and m != "Nothing":
                out[m] = float(w)
        for set_data in self.sets.get(canon, {}).values():
            for mv in set_data.get("moves", []):
                mvs = mv if isinstance(mv, list) else [mv]
                for m in mvs:
                    if m:
                        out[m] = max(out.get(m, 0.0), 0.12)
        return dict(sorted(out.items(), key=lambda kv: kv[1], reverse=True))

    def spread_priors(self, species: str) -> list[dict[str, Any]]:
        """Return weighted candidate Lv. 5 spreads (nature, evs, ivs, stats, weight)."""
        canon = self.canonical_species(species)
        base = self.species_info(canon)["baseStats"]
        candidates: list[dict[str, Any]] = []
        seen: set[tuple[str, tuple[int, ...], tuple[int, ...]]] = set()

        def add_cand(nature: str, evs: dict[str, int], ivs: dict[str, int], weight: float) -> None:
            ev_full = {s: int(evs.get(s, 0)) for s in STATS}
            iv_full = {s: int(ivs.get(s, 31)) for s in STATS}
            key = (nature, tuple(ev_full[s] for s in STATS), tuple(iv_full[s] for s in STATS))
            if key in seen:
                for c in candidates:
                    if c["_key"] == key:
                        c["weight"] = max(c["weight"], weight)
                        return
                return
            seen.add(key)
            stats = calc_all_stats(base, ev_full, iv_full, nature, 5)
            candidates.append({
                "_key": key,
                "nature": nature,
                "evs": ev_full,
                "ivs": iv_full,
                "stats": stats,
                "weight": float(weight),
            })

        # From usage stats
        for sp_str, w in self.usage_info(canon).get("spreads", {}).items():
            nat, evs = parse_spread(sp_str)
            add_cand(nat, evs, {}, max(float(w), 0.005))

        # From Smogon analyses (includes exact 0 HP IV / Hidden Power IVs; evs/ivs can be a dict or list of dicts!)
        for set_data in self.sets.get(canon, {}).values():
            nat_val = set_data.get("nature", "Jolly")
            nats = nat_val if isinstance(nat_val, list) else [nat_val]
            raw_evs = set_data.get("evs", {}) or {}
            evs_list = raw_evs if isinstance(raw_evs, list) else [raw_evs]
            raw_ivs = set_data.get("ivs", {}) or {}
            ivs_list = raw_ivs if isinstance(raw_ivs, list) else [raw_ivs]
            for nat in nats:
                for ev_item in evs_list:
                    if not isinstance(ev_item, dict):
                        continue
                    iv_item = ivs_list[0] if (ivs_list and isinstance(ivs_list[0], dict)) else {}
                    add_cand(str(nat), ev_item, iv_item, 0.12)

        # Ensure generic LC boundary spreads exist for safe proven inference (max Speed/Atk/Def/HP, min Speed)
        for nat, evs in [
            ("Jolly", {"atk": 236, "spe": 236}),
            ("Timid", {"spa": 236, "spe": 236}),
            ("Adamant", {"hp": 116, "atk": 236, "spe": 156}),
            ("Modest", {"hp": 116, "spa": 236, "spe": 156}),
            ("Impish", {"hp": 196, "def": 196, "spd": 116}),
            ("Calm", {"hp": 196, "def": 116, "spd": 196}),
            ("Serious", {"hp": 0, "atk": 0, "def": 0, "spa": 0, "spd": 0, "spe": 0}),
        ]:
            add_cand(nat, evs, {}, 0.005)
        # Also include 0 HP IV variant for common LO mons (19 HP threshold)
        add_cand("Jolly", {"atk": 236, "spe": 236}, {"hp": 0}, 0.003)
        add_cand("Timid", {"spa": 236, "spe": 236}, {"hp": 0}, 0.003)

        total = sum(c["weight"] for c in candidates) or 1.0
        for c in candidates:
            c["weight"] /= total
            c.pop("_key", None)
        candidates.sort(key=lambda c: c["weight"], reverse=True)
        return candidates[:24]

    def predict_unrevealed_teammates(self, revealed_species: list[str], top_k: int = 6) -> list[tuple[str, float]]:
        """Predict unrevealed opponent team members from teammate co-occurrence (Gen 3-4 DPP/ADV LC)."""
        rev_set = {self.canonical_species(s) for s in revealed_species if s}
        scores: dict[str, float] = {}
        st_all = self.stats.get("pokemon", {})
        if rev_set:
            for sp in rev_set:
                for tm, w in st_all.get(sp, {}).get("teammates", {}).items():
                    if tm not in rev_set and tm in st_all:
                        scores[tm] = scores.get(tm, 0.0) + float(w)
        if not scores:
            for sp, info in st_all.items():
                if sp not in rev_set:
                    scores[sp] = float(info.get("usage", 0.0))
        if not scores:
            for sp in self.sets.keys():
                if sp not in rev_set:
                    scores[sp] = 1.0
        total = sum(scores.values()) or 1.0
        ranked = sorted(((k, v / total) for k, v in scores.items()), key=lambda kv: kv[1], reverse=True)
        return ranked[:top_k]

    def sample_moves(self, species: str, revealed_moves: list[str], rng: random.Random) -> list[str]:
        moves = list(dict.fromkeys(m for m in revealed_moves if m))[:4]
        if len(moves) >= 4:
            return moves
        priors = self.move_priors(species)
        rev_ids = {to_id(m) for m in moves}
        pool = {m: w for m, w in priors.items() if to_id(m) not in rev_ids}
        while len(moves) < 4 and pool:
            keys = list(pool.keys())
            ws = [max(pool[k], 1e-4) for k in keys]
            pick = rng.choices(keys, weights=ws, k=1)[0]
            moves.append(pick)
            pool.pop(pick, None)
        if not moves:
            moves = ["Tackle"]
        return moves[:4]


@lru_cache(maxsize=8)
def get_setlib(fmt: str) -> LCSetLibrary:
    return LCSetLibrary(normalize_format(fmt))
