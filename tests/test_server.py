"""Tests for FastAPI companion server (/api/status, /api/analyze, /api/rooms, /api/review, /)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "python"))

from server.app import app

client = TestClient(app)


def test_status_and_dashboard():
    r = client.get("/")
    assert r.status_code == 200
    assert "LC Battle" in r.text

    s = client.get("/api/status")
    assert s.status_code == 200
    data = s.json()
    fmts = [f["format"] for f in data["formats"]]
    assert fmts == ["gen4lc", "gen3lc", "gen5lc", "gen6lc", "gen7lc", "gen8lc"]


@pytest.mark.parametrize("fmt,sp1,mv1,sp2", [
    ("gen4lc", "Gligar", ["Earthquake", "Aerial Ace"], "Machop"),
    ("gen3lc", "Doduo", ["Drill Peck", "Return"], "Abra"),
    ("gen5lc", "Mienfoo", ["High Jump Kick", "U-turn"], "Scraggy"),
    ("gen6lc", "Pawniard", ["Knock Off", "Iron Head"], "Spritzee"),
    ("gen7lc", "Vullaby", ["Brave Bird", "Knock Off"], "Mienfoo"),
    ("gen8lc", "Grookey", ["Grassy Glide", "Knock Off"], "Mareanie"),
])
def test_analyze_all_6_formats_and_rooms(fmt: str, sp1: str, mv1: list[str], sp2: str):
    gen = int(fmt[3])
    rid = f"test-{fmt}"
    payload = {
        "roomId": rid,
        "format": fmt,
        "mySide": "p1",
        "nWorlds": 4,
        "deepen": False,
        "log": [
            f"|gen|{gen}",
            f"|tier|[Gen {gen}] LC",
            "|start",
            f"|switch|p1a: {sp1}|{sp1}, L5|22/22",
            f"|switch|p2a: {sp2}|{sp2}, L5|100/100",
            "|turn|1",
        ],
        "request": {
            "active": [{"moves": [{"move": m, "pp": 16} for m in mv1]}],
            "side": {
                "id": "p1",
                "pokemon": [{
                    "details": f"{sp1}, L5",
                    "condition": "22/22",
                    "active": True,
                    "stats": {"atk": 16, "def": 12, "spa": 11, "spd": 11, "spe": 17},
                    "moves": [m.lower().replace(" ", "") for m in mv1],
                    "item": "oranberry" if gen <= 4 else "eviolite",
                    "ability": "",
                }],
            },
        },
    }
    r = client.post("/api/analyze", json=payload)
    assert r.status_code == 200
    d = r.json()
    assert d["format"] == fmt
    assert not d["waiting"]
    assert len(d["actions"]) >= 2

    rooms = client.get("/api/rooms").json()["rooms"]
    assert any(x["roomId"] == rid for x in rooms)


def test_replay_review_raw_log():
    raw_log = "\n".join([
        "|gen|4",
        "|tier|[Gen 4] LC",
        "|start",
        "|switch|p1a: Gligar|Gligar, L5|100/100",
        "|switch|p2a: Machop|Machop, L5|100/100",
        "|turn|1",
        "|move|p1a: Gligar|Earthquake|p2a: Machop",
        "|-damage|p2a: Machop|40/100",
        "|move|p2a: Machop|Ice Punch|p1a: Gligar",
        "|-supereffective|p1a: Gligar",
        "|-damage|p1a: Gligar|10/100",
        "|turn|2",
        "|move|p1a: Gligar|Aerial Ace|p2a: Machop",
        "|faint|p2a: Machop",
        "|win|p1",
    ])
    r = client.post("/api/review", json={"rawLog": raw_log, "perspective": "p1"})
    assert r.status_code == 200
    data = r.json()
    assert data["format"] == "gen4lc"
    assert len(data["timeline"]) >= 1
    assert 0.0 <= data["accuracy"] <= 100.0


def test_arena_start_move_hint_and_search_mode():
    # Start a Play-vs-Bot Arena match in Gen 4 LC
    r_start = client.post("/api/arena/start", json={"format": "gen4lc", "botMode": "neural", "seed": 123})
    assert r_start.status_code == 200
    st = r_start.json()
    aid = st["arenaId"]
    assert st["format"] == "gen4lc"
    assert st["turn"] == 1
    assert st["legal_moves"] or st["legal_switches"]

    # Ask for a hidden-info Coach Hint
    r_hint = client.post("/api/arena/hint", json={"arenaId": aid, "searchMode": "fast"})
    assert r_hint.status_code == 200
    hint = r_hint.json()
    assert len(hint["actions"]) >= 1
    assert "opp_model_weights" in hint

    # Play one turn
    act = st["legal_moves"][0]["action"] if st["legal_moves"] else st["legal_switches"][0]["action"]
    r_move = client.post("/api/arena/move", json={"arenaId": aid, "action": act})
    assert r_move.status_code == 200
    st2 = r_move.json()
    assert st2["turn"] >= 1
    assert len(st2["log"]) >= 2

    # Check Fast vs Deep searchMode accepted on /api/analyze
    p = {
        "roomId": "test-deep",
        "format": "gen4lc",
        "mySide": "p1",
        "nWorlds": 4,
        "deepen": True,
        "searchMode": "fast",
        "log": ["|gen|4", "|tier|[Gen 4] LC", "|start", "|switch|p1a: Gligar|Gligar, L5|23/23", "|switch|p2a: Machop|Machop, L5|100/100", "|turn|1"],
        "request": {
            "active": [{"moves": [{"move": "Earthquake", "pp": 16}, {"move": "Aerial Ace", "pp": 32}]}],
            "side": {"id": "p1", "pokemon": [{"details": "Gligar, L5", "condition": "23/23", "active": True, "stats": {"atk": 17, "def": 17, "spa": 9, "spd": 13, "spe": 19}, "moves": ["earthquake", "aerialace"], "item": "oranberry", "ability": "hypercutter"}]},
        },
    }
    rf = client.post("/api/analyze", json=p)
    assert rf.status_code == 200
    assert rf.json()["searchMode"] == "fast"

