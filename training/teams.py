"""Team pool loading (14/15 train vs 1/15 held-out validation) and Hog Clanker-style mutation."""

from __future__ import annotations

import copy
import json
import random
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]


def load_team_pool(fmt: str, pool_path: Path | None = None) -> tuple[list[list[dict[str, Any]]], list[list[dict[str, Any]]]]:
    path = Path(pool_path) if pool_path is not None else (ROOT / "data" / "teams" / f"{fmt}_pool.json")
    data = json.loads(path.read_text(encoding="utf-8"))
    train_teams: list[list[dict[str, Any]]] = []
    val_teams: list[list[dict[str, Any]]] = []
    for t in data.get("teams", []):
        if t.get("split") == "val":
            val_teams.append(t["pokemon"])
        else:
            train_teams.append(t["pokemon"])
    if not val_teams and train_teams:
        val_teams = train_teams[-2:]
    return train_teams, val_teams


def mutate_team(team: list[dict[str, Any]], all_teams: list[list[dict[str, Any]]], rng: random.Random) -> list[dict[str, Any]]:
    """Swap 1 slot with a random mon from another team to prevent memorizing training teams."""
    out = copy.deepcopy(team)
    if not all_teams:
        return out
    donor_team = rng.choice(all_teams)
    if not donor_team:
        return out
    i_dst = rng.randrange(len(out))
    donor_mon = rng.choice(donor_team)
    existing = {m["species"] for m in out}
    if donor_mon["species"] not in existing:
        out[i_dst] = copy.deepcopy(donor_mon)
    return out
