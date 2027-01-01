#!/usr/bin/env python3
"""
Fetch and compact Smogon LC sets and usage stats for:
  Gen 4 (DPP) -> Gen 3 (ADV) -> Gen 5 (BW) -> Gen 6 (ORAS) -> Gen 7 (USUM) -> Gen 8 (SS) LC.

Optionally refreshes dex JSONs by running tools/oracle/export_dex.mjs.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import httpx

ROOT = Path(__file__).resolve().parents[1]
FORMATS = ["gen4lc", "gen3lc", "gen5lc", "gen6lc", "gen7lc", "gen8lc"]
SETS_URL = "https://pkmn.github.io/smogon/data/sets/{fmt}.json"
STATS_URL = "https://pkmn.github.io/smogon/data/stats/{fmt}.json"


def _top_dict(d: dict[str, Any] | None, limit: int = 24) -> dict[str, float]:
    if not isinstance(d, dict):
        return {}
    items = []
    for k, v in d.items():
        if isinstance(v, (int, float)) and v > 0:
            items.append((k, round(float(v), 5)))
    items.sort(key=lambda kv: kv[1], reverse=True)
    return dict(items[:limit])


def compact_stats(raw: dict[str, Any]) -> dict[str, Any]:
    """Preserve all essential LC inference priors while keeping repo size compact."""
    pokemon_out: dict[str, Any] = {}
    raw_pokemon = raw.get("pokemon", {})
    for name, info in raw_pokemon.items():
        if not isinstance(info, dict):
            continue
        usage_obj = info.get("usage", {})
        raw_usage = float(usage_obj.get("weighted", usage_obj.get("raw", 0.0))) if isinstance(usage_obj, dict) else 0.0
        lead_obj = info.get("lead", {})
        raw_lead = float(lead_obj.get("weighted", lead_obj.get("raw", 0.0))) if isinstance(lead_obj, dict) else 0.0
        pokemon_out[name] = {
            "usage": round(raw_usage, 6),
            "lead": round(raw_lead, 6),
            "count": int(info.get("count", 0) or 0),
            "abilities": _top_dict(info.get("abilities"), limit=10),
            "items": _top_dict(info.get("items"), limit=20),
            "spreads": _top_dict(info.get("spreads"), limit=20),
            "moves": _top_dict(info.get("moves"), limit=24),
            "teammates": _top_dict(info.get("teammates"), limit=24),
        }
    return {
        "battles": int(raw.get("battles", 0) or 0),
        "pokemon": pokemon_out,
    }


def fetch_format(client: httpx.Client, fmt: str) -> None:
    sets_dir = ROOT / "data" / "sets"
    stats_dir = ROOT / "data" / "stats"
    sets_dir.mkdir(parents=True, exist_ok=True)
    stats_dir.mkdir(parents=True, exist_ok=True)

    # Fetch sets
    r_sets = client.get(SETS_URL.format(fmt=fmt), timeout=30.0)
    r_sets.raise_for_status()
    sets_data = r_sets.json()
    sets_path = sets_dir / f"{fmt}.json"
    sets_path.write_text(json.dumps(sets_data, separators=(",", ":")), encoding="utf-8")

    # Fetch stats
    r_stats = client.get(STATS_URL.format(fmt=fmt), timeout=30.0)
    r_stats.raise_for_status()
    stats_data = compact_stats(r_stats.json())
    stats_path = stats_dir / f"{fmt}.json"
    stats_path.write_text(json.dumps(stats_data, separators=(",", ":")), encoding="utf-8")

    print(
        f"[{fmt}] sets={len(sets_data)} species ({sets_path.stat().st_size/1024:.1f} KB) | "
        f"stats={len(stats_data['pokemon'])} species, battles={stats_data['battles']} "
        f"({stats_path.stat().st_size/1024:.1f} KB)"
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh-dex", action="store_true", help="Re-run tools/oracle/export_dex.mjs")
    ap.add_argument("--formats", nargs="*", default=FORMATS)
    args = ap.parse_args()

    if args.refresh_dex:
        subprocess.run(["node", str(ROOT / "tools" / "oracle" / "export_dex.mjs")], check=True)

    with httpx.Client(headers={"User-Agent": "lc-battle-helper/0.1"}) as client:
        for fmt in args.formats:
            fetch_format(client, fmt)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
