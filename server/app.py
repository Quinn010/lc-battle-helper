#!/usr/bin/env python3
"""
FastAPI local companion server for LC Battle Helper (http://127.0.0.1:8765).

Endpoints:
  GET  /                    -> Live monitor & Replay Reviewer dashboard
  GET  /api/status          -> Supported formats (DPP -> ADV -> BW -> ORAS -> USUM -> SS) & checkpoint status
  POST /api/analyze         -> Live battle analysis (Bayesian spread inference + simultaneous-move search)
  GET  /api/rooms           -> Active live battle rooms streamed from Chrome extension / userscript
  GET  /api/rooms/{room_id} -> Latest analysis & win% timeline for a specific room
  POST /api/review          -> Turn-by-turn Replay Reviewer with chess-style move grades
"""

from __future__ import annotations

import re
import sys
import time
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

from lc_helper import FORMAT_LABELS, PRIORITY_FORMATS
from lc_helper.evaluator import checkpoint_path_for, get_evaluator
from lc_helper.protocol import BattleStateTracker
from lc_helper.search import analyze_position
from lc_helper.setlib import normalize_format, to_id

app = FastAPI(title="LC Battle Helper", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# In-memory live battle session cache
_SESSIONS: dict[str, dict[str, Any]] = {}


class AnalyzeRequest(BaseModel):
    roomId: str = "sandbox"
    format: str = "gen4lc"
    mySide: str = "p1"
    log: list[str] = Field(default_factory=list)
    request: dict[str, Any] | None = None
    nWorlds: int = 8
    deepen: bool = True


class ReviewRequest(BaseModel):
    replayUrl: str = ""
    rawLog: str = ""
    perspective: str = "p1"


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
        })
    return {
        "status": "ok",
        "formats": formats_info,
        "active_rooms": len(_SESSIONS),
    }


@app.post("/api/analyze")
def api_analyze(req: AnalyzeRequest):
    fmt = normalize_format(req.format)
    # Detect format from log |tier| if present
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

    result = analyze_position(
        tracker,
        n_worlds=max(2, min(req.nWorlds, 24)),
        rollouts_per_world=2,
        deepen=req.deepen,
    )
    result["roomId"] = req.roomId
    result["label"] = FORMAT_LABELS.get(fmt, fmt.upper())
    result["waiting"] = False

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

    # Split log into turns and grade each decision
    turn_chunks: list[tuple[int, list[str], str]] = []
    cur_turn = 0
    cur_lines: list[str] = []
    played_move: str = ""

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
        else:
            cur_lines.append(ln)
            if ln.startswith(f"|move|{my_side}a:"):
                parts = ln.split("|")
                if len(parts) >= 4:
                    played_move = parts[3].strip()
    if cur_turn > 0 and cur_lines:
        turn_chunks.append((cur_turn, cur_lines, played_move))

    # Sync pre-turn setup
    pre_lines = []
    for ln in lines:
        if ln.startswith("|turn|"):
            break
        pre_lines.append(ln)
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
        # Advance tracker with this turn's events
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
