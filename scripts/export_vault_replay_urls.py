#!/usr/bin/env python3
"""
Export lightweight deduplicated Smogon LC tournament replay URL indexes from
`ps-tournament-vault.xlsx` into `data/replays/gen{3..8}lc_urls.json`.

Uses stdlib zipfile + xml.etree.ElementTree.iterparse (zero heavy dependencies).
"""

from __future__ import annotations

import argparse
import json
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import import_tournament_vault as iv

DEFAULT_XLSX = Path(
    "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/"
    "461fe0ea-ce9b-473d-946a-644084011053/scratch/ps-tournament-vault.xlsx"
)


def export_urls(xlsx_path: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    total = 0
    with zipfile.ZipFile(xlsx_path) as z:
        sheets = iv.find_lc_sheets(z, set(iv.SHEET_TO_FMT.values()))
        for fmt, xmlp in sorted(sheets.items()):
            seen: set[str] = set()
            replays: list[dict[str, object]] = []
            for row in iv.iter_sheet_rows(z, xmlp):
                if iv.SUBFORMAT_RE.search(row.get("B", "") + " " + row.get("C", "")):
                    continue
                try:
                    turns = int(float(row.get("D", "0") or 0))
                except Exception:
                    continue
                if turns < 3:
                    continue
                url = row.get("Q", "").strip()
                if "replay.pokemonshowdown.com/" not in url or url in seen:
                    continue
                seen.add(url)
                replays.append({
                    "url": url,
                    "turns": turns,
                    "winner": row.get("E", "").strip(),
                })
            out_file = out_dir / f"{fmt}_urls.json"
            payload = {"format": fmt, "count": len(replays), "replays": replays}
            out_file.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
            total += len(replays)
            print(f"[export_urls] {fmt}: {len(replays)} unique replay URLs -> {out_file} ({out_file.stat().st_size/1024:.1f} KB)")
    print(f"[export_urls] total exported: {total} replay URLs")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--xlsx", default=str(DEFAULT_XLSX))
    ap.add_argument("--out-dir", default=str(ROOT / "data" / "replays"))
    args = ap.parse_args()
    export_urls(Path(args.xlsx), Path(args.out_dir))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
