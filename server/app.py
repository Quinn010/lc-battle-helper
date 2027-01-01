#!/usr/bin/env python3
"""
FastAPI local companion server for LC Battle Helper (http://127.0.0.1:8765).

Endpoints:
  GET  /                    -> Live monitor, Play-vs-Bot Arena, & Replay Reviewer dashboard
  GET  /api/status          -> Supported formats (DPP -> ADV -> BW -> ORAS -> USUM -> SS) & checkpoint status
  POST /api/analyze         -> Live battle analysis (Bayesian spread inference + CRN/equilibrium search)
  GET  /api/rooms           -> Active live battle rooms streamed from Chrome extension / userscript
  GET  /api/rooms/{room_id} -> Latest analysis & win% timeline for a specific room
  POST /api/arena/start     -> Start an interactive Play-vs-Bot match (hidden-info Coach Hint enabled)
  POST /api/arena/move      -> Submit player move/switch and advance bot response
  POST /api/arena/hint      -> Run live LC Battle Helper analysis on the current Arena state
  POST /api/review          -> Turn-by-turn Replay Reviewer with chess-style move grades
"""

from __future__ import annotations

import random
import re
import sys
import time
import uuid
from pathlib import Path
from typing import Any

import httpx
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "python"))

import lc_sim
from lc_helper import FORMAT_LABELS, PRIORITY_FORMATS
from lc_helper.evaluator import checkpoint_path_for, get_evaluator
from lc_helper.protocol import BattleStateTracker
from lc_helper.search import _neural_crn_playouts, analyze_position
from lc_helper.setlib import get_setlib, normalize_format, to_id
from training.teams import load_team_pool

app = FastAPI(title="LC Battle Helper", version="0.2.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# In-memory live battle session cache & interactive Play-vs-Bot arenas
_SESSIONS: dict[str, dict[str, Any]] = {}
_ARENAS: dict[str, dict[str, Any]] = {}
_DEX_CACHE: dict[str, lc_sim.Dex] = {}


def _get_dex(fmt: str) -> lc_sim.Dex:
    norm = normalize_format(fmt)
    if norm not in _DEX_CACHE:
        gen = int(norm[3])
        _DEX_CACHE[norm] = lc_sim.Dex(str(ROOT / "data" / "dex" / f"gen{gen}.json"))
    return _DEX_CACHE[norm]


class AnalyzeRequest(BaseModel):
    roomId: str = "sandbox"
    format: str = "gen4lc"
    mySide: str = "p1"
    log: list[str] = Field(default_factory=list)
    request: dict[str, Any] | None = None
    nWorlds: int = 8
    deepen: bool = True
    searchMode: str = "fast"  # "fast" | "deep"


class ReviewRequest(BaseModel):
    replayUrl: str = ""
    rawLog: str = ""
    perspective: str = "p1"


class ArenaStartRequest(BaseModel):
    format: str = "gen4lc"
    botMode: str = "neural"  # "neural" | "search"
    seed: int | None = None


class ArenaMoveRequest(BaseModel):
    arenaId: str
    action: int


class ArenaHintRequest(BaseModel):
    arenaId: str
    searchMode: str = "fast"


def _grade_move(drop_pct: float) -> str:
    if drop_pct <= 2.0:
        return "Best"
    if drop_pct <= 5.0:
        return "Good"
    if drop_pct <= 10.0:
        return "Inaccuracy"
    if drop_pct <= 18.0:
        return "Mistake"
    return "Blunder"


@app.get("/")
def serve_index():
    index_path = ROOT / "server" / "static" / "index.html"
    if index_path.exists():
        return FileResponse(index_path)
    return HTMLResponse("<h1>LC Battle Helper</h1><p>Dashboard missing.</p>")


@app.get("/api/status")
def api_status():
    formats_info = []
    for fmt in PRIORITY_FORMATS:
        ckpt = checkpoint_path_for(fmt)
        has_ckpt = ckpt.exists()
        ev = get_evaluator(fmt)
        formats_info.append({
            "format": fmt,
            "label": FORMAT_LABELS.get(fmt, fmt.upper()),
            "gen": int(fmt[3]),
            "checkpoint": str(ckpt.name) if has_ckpt else None,
            "engine_mode": f"{ev.mode}+search",
            "arch_version": int(getattr(ev, "arch_version", 0)),
            "model_label": ev.summary(),
        })
    return {
        "status": "ok",
        "formats": formats_info,
        "active_rooms": len(_SESSIONS),
    }


@app.post("/api/analyze")
def api_analyze(req: AnalyzeRequest):
    fmt = normalize_format(req.format)
    for line in req.log[:40]:
        if line.startswith("|tier|"):
            fmt = normalize_format(line.split("|", 2)[2])
            break

    sess = _SESSIONS.get(req.roomId)
    if (
        sess is None
        or sess["tracker"].fmt != fmt
        or len(req.log) < sess["tracker"].last_log_count
    ):
        tracker = BattleStateTracker(fmt, req.mySide)
        sess = {
            "tracker": tracker,
            "win_history": [],
            "latest": None,
            "updated_at": time.time(),
        }
        _SESSIONS[req.roomId] = sess
    else:
        tracker = sess["tracker"]

    tracker.apply_request(req.request)
    tracker.sync_log(req.log)

    if not tracker.active_species.get(tracker.my_side) or not tracker.active_species.get(tracker.opp_side):
        return {
            "roomId": req.roomId,
            "format": fmt,
            "label": FORMAT_LABELS.get(fmt, fmt.upper()),
            "waiting": True,
            "turn": tracker.turn,
            "win_pct": 50.0,
            "actions": [],
            "damage_matrix": {"ours_vs_foe": [], "foe_vs_ours": []},
            "opponent_intel": tracker.opponent_intel(),
        }

    is_deep = (req.searchMode or "fast").lower() == "deep"
    eff_worlds = max(req.nWorlds, 8) if is_deep else req.nWorlds
    result = analyze_position(
        tracker,
        n_worlds=max(2, min(eff_worlds, 24)),
        rollouts_per_world=2,
        deepen=req.deepen,
        fast_cpu=not is_deep,
    )
    result["roomId"] = req.roomId
    result["label"] = FORMAT_LABELS.get(fmt, fmt.upper())
    result["waiting"] = False
    result["searchMode"] = "deep" if is_deep else "fast"

    wh = sess["win_history"]
    if not wh or wh[-1]["turn"] != result["turn"]:
        wh.append({"turn": result["turn"], "win_pct": result["win_pct"]})
    else:
        wh[-1]["win_pct"] = result["win_pct"]

    result["win_history"] = list(wh)
    sess["latest"] = result
    sess["updated_at"] = time.time()
    return result


@app.get("/api/rooms")
def api_rooms():
    rooms = []
    for rid, s in sorted(_SESSIONS.items(), key=lambda kv: kv[1]["updated_at"], reverse=True):
        latest = s.get("latest")
        rooms.append({
            "roomId": rid,
            "format": s["tracker"].fmt,
            "label": FORMAT_LABELS.get(s["tracker"].fmt, s["tracker"].fmt.upper()),
            "turn": s["tracker"].turn,
            "win_pct": latest["win_pct"] if latest else 50.0,
            "engine_mode": latest["engine_mode"] if latest else "heuristic+search",
            "updated_at": s["updated_at"],
        })
    return {"rooms": rooms}


@app.get("/api/rooms/{room_id}")
def api_room_detail(room_id: str):
    sess = _SESSIONS.get(room_id)
    if not sess or not sess.get("latest"):
        raise HTTPException(status_code=404, detail="Room not found")
    return sess["latest"]


# ---------------------------------------------------------------------------
# Play-vs-Bot Interactive Arena (hidden-info Coach Hint uses exact Showdown engine)
# ---------------------------------------------------------------------------

def _pretty_name(raw: str) -> str:
    s = (raw or "").replace("-", " ").replace("_", " ").strip()
    return s.title() if s else ""


def _status_short(st: str) -> str:
    return {
        "burn": "brn",
        "paralyze": "par",
        "poison": "psn",
        "toxic": "tox",
        "sleep": "slp",
        "freeze": "frz",
    }.get((st or "").lower(), "")


def _sync_arena_tracker(arena: dict[str, Any]) -> None:
    """Keep a hidden-info BattleStateTracker synced with our true team & opponent's revealed state."""
    snap = arena["battle"].snapshot()
    fmt = arena["format"]
    gen = int(fmt[3])
    s0 = snap["sides"][0]
    s1 = snap["sides"][1]
    a0_i = int(s0["active"])
    a1_i = int(s1["active"])
    m0 = s0["team"][a0_i]
    m1 = s1["team"][a1_i]

    # Mark opponent active mon revealed
    arena["opp_revealed"].add(a1_i)

    # Build Showdown-style request for our side (p1)
    def _hp_cond(mon: dict[str, Any], pixel: bool = False) -> str:
        cur = int(mon["cur_hp"])
        mx = max(1, int(mon["max_hp"]))
        if cur <= 0:
            return "0 fnt"
        st = _status_short(mon["status"])
        if pixel:
            pct = max(1, min(100, int(round(100.0 * cur / mx))))
            return f"{pct}/100" + (f" {st}" if st else "")
        return f"{cur}/{mx}" + (f" {st}" if st else "")

    p1_mons = []
    for i, mon in enumerate(s0["team"]):
        st = mon["stats"]
        p1_mons.append({
            "details": f"{mon['species']}, L{mon['level']}",
            "condition": _hp_cond(mon, pixel=False),
            "active": i == a0_i,
            "stats": {"atk": st[1], "def": st[2], "spa": st[3], "spd": st[4], "spe": st[5]},
            "moves": [mv["id"] for mv in mon["moves"][:4]],
            "item": mon["item"],
            "ability": mon["ability"],
        })
    req_moves = []
    lib = get_setlib(fmt)
    for mv in m0["moves"][:4]:
        info = lib.move_info(mv["id"])
        req_moves.append({"move": info.get("name") or _pretty_name(mv["id"]), "pp": int(mv["pp"])})
    req_dict = {
        "active": [{"moves": req_moves}],
        "forceSwitch": [True] if snap["need_switch"][0] else None,
        "side": {"id": "p1", "pokemon": p1_mons},
    }
    if not snap["need_switch"][0]:
        req_dict.pop("forceSwitch", None)

    tracker = BattleStateTracker(fmt, "p1")
    tracker.apply_request(req_dict)
    lines = [
        f"|gen|{gen}",
        f"|tier|[Gen {gen}] LC",
        "|start",
        f"|switch|p1a: {m0['species']}|{m0['species']}, L{m0['level']}|{_hp_cond(m0, pixel=False)}",
        f"|switch|p2a: {m1['species']}|{m1['species']}, L{m1['level']}|{_hp_cond(m1, pixel=True)}",
    ]
    w = snap["weather"]
    if w and w != "none":
        lines.append(f"|-weather|{w}")
    for side_id, sd in [("p1", s0), ("p2", s1)]:
        if sd["stealth_rock"]:
            lines.append(f"|-sidestart|{side_id}: Side|move: Stealth Rock")
        for _ in range(int(sd["spikes"])):
            lines.append(f"|-sidestart|{side_id}: Side|Spikes")
        for _ in range(int(sd["toxic_spikes"])):
            lines.append(f"|-sidestart|{side_id}: Side|Toxic Spikes")
        if sd["sticky_web"]:
            lines.append(f"|-sidestart|{side_id}: Side|move: Sticky Web")
    for k_b, k_name in [(1, "atk"), (2, "def"), (3, "spa"), (4, "spd"), (5, "spe")]:
        b0 = int(m0["boosts"][k_b])
        if b0 > 0:
            lines.append(f"|-boost|p1a: {m0['species']}|{k_name}|{b0}")
        elif b0 < 0:
            lines.append(f"|-unboost|p1a: {m0['species']}|{k_name}|{-b0}")
        b1 = int(m1["boosts"][k_b])
        if b1 > 0:
            lines.append(f"|-boost|p2a: {m1['species']}|{k_name}|{b1}")
        elif b1 < 0:
            lines.append(f"|-unboost|p2a: {m1['species']}|{k_name}|{-b1}")
    lines.append(f"|turn|{snap['turn']}")
    tracker.sync_log(lines)

    # Mark previously revealed opponent bench mons & items
    for ri in arena["opp_revealed"]:
        if ri != a1_i:
            rm = s1["team"][ri]
            ms = tracker._ensure_mon("p2", rm["species"])
            ms.revealed = True
            ms.fainted = int(rm["cur_hp"]) <= 0
            ms.hp_cur = max(0, min(100, int(round(100.0 * rm["cur_hp"] / max(1, rm["max_hp"])))))
            ms.hp_max = 100
            ms.pixel_mode = True
            tracker.belief.ensure(rm["species"])
    arena["tracker"] = tracker


def _arena_action_label(battle: lc_sim.Battle, snap: dict[str, Any], side: int, act: int, fmt: str) -> str:
    lib = get_setlib(fmt)
    sd = snap["sides"][side]
    am = sd["team"][int(sd["active"])]
    if act == 13:
        return "Struggle"
    if 0 <= act < 4 and act < len(am["moves"]):
        mv_id = am["moves"][act]["id"]
        return lib.move_info(mv_id).get("name") or _pretty_name(mv_id)
    if 9 <= act < 13 and (act - 9) < len(am["moves"]):
        mv_id = am["moves"][act - 9]["id"]
        return "Z-" + (lib.move_info(mv_id).get("name") or _pretty_name(mv_id))
    for a, _slot, name in battle.active_bench_slots(side):
        if a == act:
            return f"Switch: {name}"
    return f"Act {act}"


def _serialize_arena(arena: dict[str, Any]) -> dict[str, Any]:
    battle: lc_sim.Battle = arena["battle"]
    snap = battle.snapshot()
    fmt = arena["format"]
    lib = get_setlib(fmt)
    s0 = snap["sides"][0]
    s1 = snap["sides"][1]
    a0 = int(s0["active"])
    a1 = int(s1["active"])
    m0 = s0["team"][a0]
    m1 = s1["team"][a1]

    ev = get_evaluator(fmt)
    _, root_val, _ = ev.evaluate_root(battle, 0)
    win_pct = round(float(root_val) * 100.0, 1)
    if snap["winner"] == 0:
        win_pct = 100.0
    elif snap["winner"] == 1:
        win_pct = 0.0
    elif snap["winner"] == 2:
        win_pct = 50.0

    legal = battle.legal_actions(0)
    legal_moves = []
    legal_switches = []
    for act in legal:
        if 0 <= act < 4 and act < len(m0["moves"]):
            mv = m0["moves"][act]
            info = lib.move_info(mv["id"])
            legal_moves.append({
                "action": int(act),
                "label": info.get("name") or _pretty_name(mv["id"]),
                "type": info.get("type", "Normal"),
                "pp": int(mv["pp"]),
            })
        elif 4 <= act < 9:
            for a, slot, name in battle.active_bench_slots(0):
                if a == act:
                    bm = s0["team"][slot]
                    legal_switches.append({
                        "action": int(act),
                        "species": name,
                        "cur_hp": int(bm["cur_hp"]),
                        "max_hp": int(bm["max_hp"]),
                        "status": _status_short(bm["status"]),
                    })
                    break
        elif act == 13:
            legal_moves.append({"action": 13, "label": "Struggle", "type": "Normal", "pp": 1})

    def _boost_dict(bo: list[int]) -> dict[str, int]:
        names = ["atk", "def", "spa", "spd", "spe"]
        return {n: int(bo[i + 1]) for i, n in enumerate(names) if int(bo[i + 1]) != 0}

    opp_revealed_bench = []
    for ri in sorted(arena["opp_revealed"]):
        if ri != a1:
            rm = s1["team"][ri]
            opp_revealed_bench.append({
                "species": rm["species"],
                "hp_pct": int(round(100.0 * rm["cur_hp"] / max(1, rm["max_hp"]))),
                "fainted": int(rm["cur_hp"]) <= 0,
                "status": _status_short(rm["status"]),
            })

    return {
        "arenaId": arena["id"],
        "format": fmt,
        "label": FORMAT_LABELS.get(fmt, fmt.upper()),
        "botMode": arena["bot_mode"],
        "engine_label": ev.summary(),
        "turn": int(snap["turn"]),
        "winner": snap["winner"],
        "force_switch": bool(snap["need_switch"][0]),
        "win_pct": win_pct,
        "win_history": arena["win_history"],
        "my_active": {
            "species": m0["species"],
            "cur_hp": int(m0["cur_hp"]),
            "max_hp": int(m0["max_hp"]),
            "hp_pct": int(round(100.0 * m0["cur_hp"] / max(1, m0["max_hp"]))),
            "status": _status_short(m0["status"]),
            "item": _pretty_name(m0["item"]),
            "ability": _pretty_name(m0["ability"]),
            "boosts": _boost_dict(m0["boosts"]),
        },
        "my_alive": sum(1 for m in s0["team"] if int(m["cur_hp"]) > 0),
        "opp_active": {
            "species": m1["species"],
            "hp_pct": int(round(100.0 * m1["cur_hp"] / max(1, m1["max_hp"]))),
            "status": _status_short(m1["status"]),
            "boosts": _boost_dict(m1["boosts"]),
        },
        "opp_alive": sum(1 for m in s1["team"] if int(m["cur_hp"]) > 0),
        "opp_revealed_bench": opp_revealed_bench,
        "field": {
            "weather": snap["weather"],
            "our_sr": bool(s0["stealth_rock"]),
            "our_spikes": int(s0["spikes"]),
            "opp_sr": bool(s1["stealth_rock"]),
            "opp_spikes": int(s1["spikes"]),
        },
        "legal_moves": legal_moves,
        "legal_switches": legal_switches,
        "log": arena["log"][-40:],
    }


@app.post("/api/arena/start")
def api_arena_start(req: ArenaStartRequest):
    fmt = normalize_format(req.format)
    dex = _get_dex(fmt)
    train_teams, val_teams = load_team_pool(fmt)
    pool = val_teams if len(val_teams) >= 2 else (val_teams + train_teams)
    rng = random.Random(req.seed if req.seed is not None else int(time.time() * 1000))
    t0 = rng.choice(pool)
    t1 = rng.choice(pool)
    if len(pool) >= 2:
        while t1 is t0:
            t1 = rng.choice(pool)

    battle = lc_sim.Battle(dex, t0, t1)
    aid = str(uuid.uuid4())[:8]
    snap = battle.snapshot()
    m0 = snap["sides"][0]["team"][0]["species"]
    m1 = snap["sides"][1]["team"][0]["species"]
    arena: dict[str, Any] = {
        "id": aid,
        "format": fmt,
        "bot_mode": "search" if req.botMode == "search" else "neural",
        "battle": battle,
        "rng": rng,
        "opp_revealed": {0},
        "log": [f"Match started ({FORMAT_LABELS.get(fmt, fmt.upper())}) — Lead: {m0} vs {m1}"],
        "win_history": [],
    }
    _sync_arena_tracker(arena)
    out = _serialize_arena(arena)
    arena["win_history"].append({"turn": out["turn"], "win_pct": out["win_pct"]})
    out["win_history"] = arena["win_history"]
    _ARENAS[aid] = arena
    return out


@app.post("/api/arena/move")
def api_arena_move(req: ArenaMoveRequest):
    arena = _ARENAS.get(req.arenaId)
    if not arena:
        raise HTTPException(status_code=404, detail="Arena match not found")
    battle: lc_sim.Battle = arena["battle"]
    fmt = arena["format"]
    if battle.winner is not None:
        return _serialize_arena(arena)

    before = battle.snapshot()
    legal0 = battle.legal_actions(0)
    a0 = req.action if req.action in legal0 else (legal0[0] if legal0 else 13)
    lbl0 = _arena_action_label(battle, before, 0, a0, fmt)

    # Bot decision (side 1)
    legal1 = battle.legal_actions(1)
    ev = get_evaluator(fmt)
    if not legal1:
        a1 = 13
    elif len(legal1) == 1:
        a1 = int(legal1[0])
    elif arena["bot_mode"] == "search" and ev.mode == "neural" and not before["need_switch"][1]:
        p1, _, p0_est = ev.evaluate_root(battle, 1)
        cands = sorted(legal1, key=lambda a: float(p1[a]), reverse=True)[:4]
        sc = _neural_crn_playouts(ev, [battle], 1, cands, p0_est, depth=4, n_futures=4, seed=arena["rng"].getrandbits(31))
        a1 = max(cands, key=lambda a: sc[a] + 0.02 * float(p1[a]))
    else:
        p1, _, _ = ev.evaluate_root(battle, 1)
        a1 = int(max(legal1, key=lambda a: float(p1[a])))
    lbl1 = _arena_action_label(battle, before, 1, a1, fmt)

    done, winner, _luck = battle.step(a0, a1, seed=arena["rng"].getrandbits(31))
    after = battle.snapshot()
    t_num = int(before["turn"])
    if before["need_switch"][0]:
        arena["log"].append(f"T{t_num}: You sent out {lbl0.replace('Switch: ', '')}")
    else:
        arena["log"].append(f"T{t_num}: You used {lbl0} · Bot used {lbl1}")

    # Auto-resolve opponent's forced switch cleanly if needed
    if not done and after["need_switch"][1]:
        r_legal = battle.legal_actions(1)
        if r_legal:
            p1r, _, _ = ev.evaluate_root(battle, 1)
            ra1 = int(max(r_legal, key=lambda a: float(p1r[a])))
            r_lbl = _arena_action_label(battle, after, 1, ra1, fmt)
            battle.step(13, ra1, seed=arena["rng"].getrandbits(31))
            arena["log"].append(f"T{t_num}: Bot sent out {r_lbl.replace('Switch: ', '')}")

    if battle.winner is not None:
        if battle.winner == 0:
            arena["log"].append("Game over — You won!")
        elif battle.winner == 1:
            arena["log"].append("Game over — Bot won!")
        else:
            arena["log"].append("Game over — Tie!")

    _sync_arena_tracker(arena)
    out = _serialize_arena(arena)
    arena["win_history"].append({"turn": out["turn"], "win_pct": out["win_pct"]})
    out["win_history"] = arena["win_history"]
    return out


@app.post("/api/arena/hint")
def api_arena_hint(req: ArenaHintRequest):
    arena = _ARENAS.get(req.arenaId)
    if not arena:
        raise HTTPException(status_code=404, detail="Arena match not found")
    _sync_arena_tracker(arena)
    is_deep = (req.searchMode or "fast").lower() == "deep"
    return analyze_position(
        arena["tracker"],
        n_worlds=8 if is_deep else 4,
        rollouts_per_world=2,
        deepen=True,
        fast_cpu=not is_deep,
    )


@app.post("/api/review")
def api_review(req: ReviewRequest):
    log_text = req.rawLog.strip()
    replay_id = "custom"
    players = ["p1", "p2"]

    if not log_text and req.replayUrl.strip():
        url = req.replayUrl.strip()
        m = re.search(r"replay\.pokemonshowdown\.com/([a-zA-Z0-9-]+)", url)
        if not m:
            raise HTTPException(status_code=400, detail="Invalid Showdown replay URL")
        replay_id = m.group(1)
        json_url = f"https://replay.pokemonshowdown.com/{replay_id}.json"
        try:
            with httpx.Client(timeout=15.0) as client:
                r = client.get(json_url)
                r.raise_for_status()
                payload = r.json()
                log_text = payload.get("log", "")
                players = payload.get("players", players)
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"Failed to fetch replay: {exc}")

    if not log_text:
        raise HTTPException(status_code=400, detail="Provide either replayUrl or rawLog")

    lines = [ln.strip() for ln in log_text.splitlines() if ln.strip().startswith("|")]
    fmt = "gen4lc"
    for ln in lines[:50]:
        if ln.startswith("|tier|"):
            fmt = normalize_format(ln.split("|", 2)[2])
            break

    my_side = req.perspective if req.perspective in ("p1", "p2") else "p1"
    tracker = BattleStateTracker(fmt, my_side)

    turn_chunks: list[tuple[int, list[str], str]] = []
    cur_turn = 0
    cur_lines: list[str] = []
    played_move: str = ""
    fainted_me: bool = False

    for ln in lines:
        if ln.startswith("|turn|"):
            if cur_turn > 0 and cur_lines:
                turn_chunks.append((cur_turn, cur_lines, played_move))
            try:
                cur_turn = int(ln.split("|")[2])
            except ValueError:
                cur_turn += 1
            cur_lines = [ln]
            played_move = ""
            fainted_me = False
        else:
            cur_lines.append(ln)
            if ln.startswith(f"|faint|{my_side}a:"):
                fainted_me = True
            elif ln.startswith(f"|move|{my_side}a:"):
                parts = ln.split("|")
                if len(parts) >= 4:
                    played_move = parts[3].strip()
            elif ln.startswith(f"|switch|{my_side}a:") and not fainted_me and not played_move:
                parts = ln.split("|")
                if len(parts) >= 4:
                    sp = tracker.lib.canonical_species(parts[3].split(",")[0].strip())
                    played_move = f"Switch: {sp}"
    if cur_turn > 0 and cur_lines:
        turn_chunks.append((cur_turn, cur_lines, played_move))

    pre_lines = []
    for ln in lines:
        if ln.startswith("|turn|"):
            break
        pre_lines.append(ln)
    tracker.prescan_own_team_from_replay(lines)
    tracker.sync_log(pre_lines)

    timeline = []
    grades_count: dict[str, int] = {"Best": 0, "Good": 0, "Inaccuracy": 0, "Mistake": 0, "Blunder": 0}
    total_drop = 0.0
    graded_turns = 0

    for t_num, chunk, played in turn_chunks[:40]:
        if tracker.active_species.get(tracker.my_side) and tracker.active_species.get(tracker.opp_side):
            analysis = analyze_position(tracker, n_worlds=4, rollouts_per_world=1, deepen=False)
            best_act = analysis["actions"][0] if analysis["actions"] else None
            best_win = best_act["win_pct"] if best_act else analysis["win_pct"]
            played_win = best_win
            if played and analysis["actions"]:
                matched = next(
                    (a for a in analysis["actions"] if to_id(a["label"]) == to_id(played)),
                    None,
                )
                if matched:
                    played_win = matched["win_pct"]
            drop = max(0.0, best_win - played_win)
            grade = _grade_move(drop) if played else "Best"
            if played:
                grades_count[grade] = grades_count.get(grade, 0) + 1
                total_drop += drop
                graded_turns += 1
            timeline.append({
                "turn": t_num,
                "win_pct": analysis["win_pct"],
                "played": played or "—",
                "best": best_act["label"] if best_act else "—",
                "best_win_pct": best_win,
                "drop_pct": round(drop, 1),
                "grade": grade,
                "actions": analysis["actions"][:5],
                "damage_matrix": analysis["damage_matrix"],
                "opponent_intel": analysis["opponent_intel"],
            })
        tracker.sync_log(tracker._raw_log_lines + chunk)

    avg_drop = total_drop / max(graded_turns, 1)
    accuracy = round(max(0.0, min(100.0, 100.0 - avg_drop * 2.2)), 1)

    return {
        "replayId": replay_id,
        "format": fmt,
        "label": FORMAT_LABELS.get(fmt, fmt.upper()),
        "players": players,
        "perspective": my_side,
        "accuracy": accuracy,
        "grades": grades_count,
        "timeline": timeline,
    }
