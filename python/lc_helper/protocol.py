"""
Showdown protocol log & player request parser for Gen 3-8 LC battles.
Maintains exact own team state, opponent revealed state, field/side conditions,
and fires Bayesian SpreadBelief observations automatically as each turn's events arrive.
"""

from __future__ import annotations

import copy
import random
import re
from dataclasses import dataclass, field
from typing import Any

from .inference import TeamBelief
from .setlib import LCSetLibrary, STATS, get_setlib, normalize_format, to_id


def parse_hp_condition(cond: str) -> tuple[int, int, str, bool]:
    """Parse Showdown condition string (e.g. '19/19', '74/100 brn', '32/48g', '0 fnt').
    Returns (cur, max_val, status, pixel_mode).
    """
    c = (cond or "").strip()
    if not c or c.startswith("0 fnt"):
        return 0, 100, "fnt", False
    parts = c.split()
    hp_part = parts[0]
    status = parts[1] if len(parts) > 1 else ""
    pixel_mode = hp_part.endswith(("y", "g"))
    hp_clean = hp_part.rstrip("yg")
    if "/" in hp_clean:
        a, b = hp_clean.split("/", 1)
        try:
            cur = int(a)
            mx = int(b)
            if mx == 48:
                pixel_mode = True
            return cur, mx, status, pixel_mode
        except ValueError:
            pass
    return 100, 100, status, False


def _parse_details_species(details: str) -> str:
    return (details or "").split(",")[0].strip()


@dataclass
class MonState:
    species: str
    hp_cur: int = 100
    hp_max: int = 100
    pixel_mode: bool = False
    status: str = ""
    fainted: bool = False
    boosts: dict[str, int] = field(default_factory=lambda: {"atk": 0, "def": 0, "spa": 0, "spd": 0, "spe": 0})
    item: str = ""
    item_lost: bool = False
    ability: str = ""
    nature: str = "Serious"
    evs: dict[str, int] = field(default_factory=lambda: {s: 0 for s in STATS})
    ivs: dict[str, int] = field(default_factory=lambda: {s: 31 for s in STATS})
    stats: dict[str, int] = field(default_factory=dict)
    moves: list[str] = field(default_factory=list)
    pp: dict[str, int] = field(default_factory=dict)
    active: bool = False
    first_turn: bool = True
    sub_hp: int = 0
    leech_seed: bool = False
    flash_fire: bool = False
    revealed: bool = False


class BattleStateTracker:
    def __init__(self, fmt: str = "gen4lc", my_side: str = "p1"):
        self.fmt = normalize_format(fmt)
        self.lib: LCSetLibrary = get_setlib(self.fmt)
        self.gen: int = self.lib.gen
        self.my_side: str = my_side if my_side in ("p1", "p2") else "p1"
        self.opp_side: str = "p2" if self.my_side == "p1" else "p1"
        self.belief: TeamBelief = TeamBelief(self.lib)

        self.turn: int = 1
        self.winner: str | None = None
        self.weather: str = ""
        self.weather_turns: int = 0
        self.terrain: str = ""
        self.terrain_turns: int = 0
        self.trick_room_turns: int = 0

        self.sides: dict[str, dict[str, MonState]] = {"p1": {}, "p2": {}}
        self.active_species: dict[str, str] = {"p1": "", "p2": ""}
        self.side_conds: dict[str, dict[str, Any]] = {
            "p1": {"stealth_rock": False, "spikes": 0, "toxic_spikes": 0, "sticky_web": False, "reflect": 0, "light_screen": 0, "aurora_veil": 0, "tailwind": 0},
            "p2": {"stealth_rock": False, "spikes": 0, "toxic_spikes": 0, "sticky_web": False, "reflect": 0, "light_screen": 0, "aurora_veil": 0, "tailwind": 0},
        }
        self.force_switch: bool = False
        self.trapped: bool = False
        self.disabled_move_ids: set[str] = set()
        self.request: dict[str, Any] | None = None
        self.last_log_count: int = 0
        self._raw_log_lines: list[str] = []

        # Per-turn tracking for exact Bayesian inference
        self._turn_first_mover: str | None = None
        self._turn_moves: dict[str, tuple[str, int]] = {}  # side -> (move_name, priority)
        self._last_move_actor: str | None = None
        self._last_move_name: str = ""
        self._last_move_crit: bool = False
        self._last_hp_before: dict[str, tuple[int, int, bool]] = {}

        # Online-weighted opponent model mixture (ChangClef #opponents)
        self.opp_model_weights: dict[str, float] = {
            "neural": 0.50,
            "heuristic": 0.35,
            "greedy": 0.15,
        }
        self._pending_opp_preds: dict[str, dict[str, float]] | None = None

    def record_opp_predictions(self, preds_by_model: dict[str, dict[str, float]]) -> None:
        """Cache per-model predicted opponent action probabilities for next-turn Bayesian update."""
        if "human" in preds_by_model and "human" not in self.opp_model_weights:
            scaled = {k: v * 0.60 for k, v in self.opp_model_weights.items()}
            scaled["human"] = 0.40
            self.opp_model_weights = scaled
        self._pending_opp_preds = preds_by_model

    def _update_opp_model_weights(self, action_key: str) -> None:
        if not self._pending_opp_preds:
            return
        preds = self._pending_opp_preds
        key = to_id(action_key)
        new_w: dict[str, float] = {}
        for name, w in self.opp_model_weights.items():
            p = float(preds.get(name, {}).get(key, 0.0))
            new_w[name] = w * max(p, 0.05)
        tot = sum(new_w.values())
        if tot > 0:
            for name in new_w:
                new_w[name] /= tot
            # Floor on neural model so we never abandon it entirely
            if new_w.get("neural", 0.0) < 0.15:
                deficit = 0.15 - new_w["neural"]
                new_w["neural"] = 0.15
                others = [k for k in new_w if k != "neural"]
                o_sum = sum(new_w[k] for k in others)
                if o_sum > 0:
                    for k in others:
                        new_w[k] = max(0.01, new_w[k] - deficit * (new_w[k] / o_sum))
                tot2 = sum(new_w.values())
                for k in new_w:
                    new_w[k] /= tot2
            self.opp_model_weights = new_w
        self._pending_opp_preds = None

    def sync_log(self, log_lines: list[str]) -> None:
        """Incrementally parse new protocol lines (or reset if log shrank/changed)."""
        if len(log_lines) < self.last_log_count:
            self.__init__(self.fmt, self.my_side)
        new_lines = log_lines[self.last_log_count:]
        for line in new_lines:
            self._process_line(line)
        self.last_log_count = len(log_lines)
        self._raw_log_lines = list(log_lines)

    def apply_request(self, request: dict[str, Any] | None) -> None:
        if not request or not isinstance(request, dict):
            return
        self.request = request
        if request.get("forceSwitch"):
            self.force_switch = True
            self.trapped = False
            self.disabled_move_ids.clear()
        else:
            self.force_switch = False

        side_data = request.get("side", {})
        if isinstance(side_data, dict):
            rid = side_data.get("id")
            if rid in ("p1", "p2") and rid != self.my_side:
                self.my_side = rid
                self.opp_side = "p2" if rid == "p1" else "p1"
            pokes = side_data.get("pokemon", [])
            for p in pokes:
                details = p.get("details", "")
                sp = self.lib.canonical_species(_parse_details_species(details))
                mon = self._ensure_mon(self.my_side, sp)
                cur, mx, st, pix = parse_hp_condition(p.get("condition", "100/100"))
                mon.hp_cur = cur
                mon.hp_max = mx
                mon.pixel_mode = pix
                mon.status = "" if st == "fnt" else st
                mon.fainted = st == "fnt" or cur == 0
                mon.active = bool(p.get("active", False))
                mon.revealed = True
                if "item" in p:
                    if p.get("item"):
                        mon.item = self.lib._item_name_by_id.get(to_id(p["item"]), p["item"])
                        mon.item_lost = False
                    else:
                        mon.item = ""
                        mon.item_lost = True
                if p.get("ability") or p.get("baseAbility"):
                    ab = p.get("ability") or p.get("baseAbility")
                    mon.ability = self.lib._abil_name_by_id.get(to_id(ab), ab)
                raw_stats = p.get("stats", {})
                if isinstance(raw_stats, dict) and raw_stats:
                    mon.stats = {
                        "hp": mx if not pix and mx <= 45 else mon.stats.get("hp", 20),
                        "atk": int(raw_stats.get("atk", 10)),
                        "def": int(raw_stats.get("def", 10)),
                        "spa": int(raw_stats.get("spa", 10)),
                        "spd": int(raw_stats.get("spd", 10)),
                        "spe": int(raw_stats.get("spe", 10)),
                    }
                    # Solve exact Lv. 5 nature/EVs/IVs matching request stats lazily when building Battle
                moves = p.get("moves", [])
                if moves:
                    mon.moves = [self.lib._move_name_by_id.get(to_id(m), m) for m in moves[:4]]
                if mon.active:
                    self.active_species[self.my_side] = sp

        # Read active move PP, disabled flags, and trapped flag from request.active[0]
        act_list = request.get("active")
        if isinstance(act_list, list) and act_list:
            act0 = act_list[0] or {}
            self.disabled_move_ids.clear()
            self.trapped = bool(act0.get("trapped", False))
            my_sp = self.active_species[self.my_side]
            if my_sp and my_sp in self.sides[self.my_side]:
                mon = self.sides[self.my_side][my_sp]
                for mv_obj in act0.get("moves", []):
                    mn = mv_obj.get("move")
                    mid = to_id(mv_obj.get("id") or mn or "")
                    if mn and "pp" in mv_obj:
                        mon.pp[mid] = int(mv_obj["pp"])
                    if mid and (mv_obj.get("disabled") or ("pp" in mv_obj and int(mv_obj["pp"]) <= 0)):
                        self.disabled_move_ids.add(mid)

    def prescan_own_team_from_replay(self, lines: list[str]) -> None:
        """Populate ONLY self.my_side team/moves/items/abilities/spreads from a full replay log.

        Used exclusively for offline replay review & human-replay agreement benchmarks where no
        Showdown `request` object exists. Never inspects or populates `self.opp_side`.
        """
        side = self.my_side
        discovered: list[str] = []
        seen_sp: set[str] = set()
        revealed_moves: dict[str, list[str]] = {}
        revealed_item: dict[str, str] = {}
        revealed_abil: dict[str, str] = {}
        cur_active = ""

        def _register_sp(raw_details: str) -> str:
            sp = self.lib.canonical_species(_parse_details_species(raw_details))
            if sp and sp not in seen_sp and len(discovered) < 6:
                seen_sp.add(sp)
                discovered.append(sp)
            return sp

        for raw in lines:
            line = raw.strip()
            if not line.startswith("|"):
                continue
            parts = line.split("|")
            cmd = parts[1] if len(parts) > 1 else ""

            if cmd == "poke" and len(parts) >= 4 and parts[2] == side:
                _register_sp(parts[3])
            elif cmd in ("switch", "drag", "replace") and len(parts) >= 4 and parts[2].startswith(f"{side}a:"):
                cur_active = _register_sp(parts[3])
            elif cmd == "move" and len(parts) >= 4 and parts[2].startswith(f"{side}a:") and cur_active:
                mv_raw = parts[3].strip()
                mv_name = self.lib._move_name_by_id.get(to_id(mv_raw), mv_raw)
                mvs = revealed_moves.setdefault(cur_active, [])
                if mv_name and to_id(mv_name) not in {to_id(x) for x in mvs}:
                    mvs.append(mv_name)
            elif cmd in ("-item", "-enditem") and len(parts) >= 4 and parts[2].startswith(f"{side}a:") and cur_active:
                if cur_active not in revealed_item:
                    it_raw = parts[3].strip()
                    revealed_item[cur_active] = self.lib._item_name_by_id.get(to_id(it_raw), it_raw)
            elif cmd == "-ability" and len(parts) >= 4 and parts[2].startswith(f"{side}a:") and cur_active:
                if cur_active not in revealed_abil:
                    ab_raw = parts[3].strip()
                    revealed_abil[cur_active] = self.lib._abil_name_by_id.get(to_id(ab_raw), ab_raw)

            # Check [from] item:/ability: tags attributed to our active mon
            if cur_active and len(parts) >= 3 and parts[2].startswith(f"{side}a:"):
                for p in parts[3:]:
                    pl = p.strip()
                    if pl.startswith("[from] item:") and cur_active not in revealed_item:
                        it_raw = pl.split("item:", 1)[1].strip()
                        revealed_item[cur_active] = self.lib._item_name_by_id.get(to_id(it_raw), it_raw)
                    elif pl.startswith("[from] ability:") and cur_active not in revealed_abil:
                        ab_raw = pl.split("ability:", 1)[1].strip()
                        revealed_abil[cur_active] = self.lib._abil_name_by_id.get(to_id(ab_raw), ab_raw)

        # Pad remaining slots up to 6 with co-occurrence priors if fewer than 6 appeared
        if len(discovered) < 6:
            preds = self.lib.predict_unrevealed_teammates(discovered, top_k=10)
            for sp_pred, _ in preds:
                if len(discovered) >= 6:
                    break
                if sp_pred not in seen_sp:
                    seen_sp.add(sp_pred)
                    discovered.append(sp_pred)

        for sp in discovered[:6]:
            mon = self._ensure_mon(side, sp)
            mon.hp_cur = 100
            mon.hp_max = 100
            mon.pixel_mode = True
            mon.revealed = True

            # Moves: revealed first, topped up to 4 from move_priors
            mvs = list(dict.fromkeys(revealed_moves.get(sp, [])))[:4]
            rev_ids = {to_id(m) for m in mvs}
            if len(mvs) < 4:
                for mv_name in self.lib.move_priors(sp).keys():
                    if len(mvs) >= 4:
                        break
                    if to_id(mv_name) not in rev_ids:
                        mvs.append(mv_name)
                        rev_ids.add(to_id(mv_name))
            mon.moves = mvs or ["Tackle"]

            if not mon.item:
                if sp in revealed_item:
                    mon.item = revealed_item[sp]
                else:
                    it_priors = self.lib.item_priors(sp)
                    mon.item = next(iter(it_priors.keys()), "")
            if not mon.ability:
                if sp in revealed_abil:
                    mon.ability = revealed_abil[sp]
                else:
                    ab_priors = self.lib.ability_priors(sp)
                    mon.ability = next(iter(ab_priors.keys()), "")
            sp_cands = self.lib.spread_priors(sp)
            if sp_cands:
                top_sp = sp_cands[0]
                mon.nature = top_sp["nature"]
                mon.evs = dict(top_sp["evs"])
                mon.ivs = dict(top_sp["ivs"])
                mon.stats = dict(top_sp["stats"])

    def _ensure_mon(self, side: str, species: str) -> MonState:
        canon = self.lib.canonical_species(species)
        if canon not in self.sides[side]:
            self.sides[side][canon] = MonState(species=canon)
        return self.sides[side][canon]

    def _mon_for_slot(self, slot: str) -> tuple[str, MonState | None]:
        side = slot[:2] if len(slot) >= 2 else ""
        if side not in ("p1", "p2"):
            return side, None
        sp = self.active_species.get(side, "")
        if sp and sp in self.sides[side]:
            return side, self.sides[side][sp]
        return side, None

    def _my_active_dict(self) -> dict[str, Any] | None:
        sp = self.active_species.get(self.my_side, "")
        mon = self.sides[self.my_side].get(sp)
        if not mon:
            return None
        return self._mon_state_to_spec(mon, is_ours=True)

    def _mon_state_to_spec(self, mon: MonState, is_ours: bool = True) -> dict[str, Any]:
        info = self.lib.species_info(mon.species)
        base = info["baseStats"]
        evs = dict(mon.evs)
        ivs = dict(mon.ivs)
        nature = mon.nature
        # Estimate EVs/nature for exact request stats if we have exact own stats
        if is_ours and mon.stats:
            sp_cands = self.lib.spread_priors(mon.species)
            if sp_cands:
                # Pick closest spread to observed request stats
                def dist(c: dict[str, Any]) -> int:
                    return sum(abs(c["stats"][s] - mon.stats.get(s, c["stats"][s])) for s in STATS)
                best = min(sp_cands, key=dist)
                nature = best["nature"]
                evs = dict(best["evs"])
                ivs = dict(best["ivs"])
        spec: dict[str, Any] = {
            "species": mon.species,
            "level": 5,
            "item": "" if mon.item_lost else mon.item,
            "ability": mon.ability,
            "nature": nature,
            "evs": evs,
            "ivs": ivs,
            "status": mon.status,
            "boosts": dict(mon.boosts),
            "hp_frac": (mon.hp_cur / max(mon.hp_max, 1)) if mon.hp_max > 0 else 0.0,
            "moves": mon.moves[:4] if mon.moves else ["Tackle"],
            "revealed": mon.revealed,
            "first_turn": mon.first_turn,
            "sub_hp": mon.sub_hp,
            "leech_seed": mon.leech_seed,
            "flash_fire": mon.flash_fire,
            "item_revealed": bool(mon.item or mon.item_lost),
            "ability_revealed": bool(mon.ability),
        }
        if not mon.pixel_mode and mon.hp_max <= 45:
            spec["cur_hp"] = max(0, mon.hp_cur)
        return spec

    def _current_field_dict(self, def_side: str) -> dict[str, Any]:
        sc = self.side_conds[def_side]
        return {
            "weather": self.weather,
            "terrain": self.terrain,
            "def_reflect": sc["reflect"] > 0,
            "def_light_screen": sc["light_screen"] > 0,
            "def_aurora_veil": sc["aurora_veil"] > 0,
        }

    def _process_line(self, line: str) -> None:
        if not line.startswith("|"):
            return
        parts = line.split("|")
        cmd = parts[1] if len(parts) > 1 else ""

        if cmd == "turn" and len(parts) >= 3:
            # Evaluate same-priority move order observation from finished turn
            if self._turn_first_mover and len(self._turn_moves) == 2:
                mv_me, pr_me = self._turn_moves.get(self.my_side, ("", 0))
                mv_op, pr_op = self._turn_moves.get(self.opp_side, ("", 0))
                if pr_me == pr_op and mv_me and mv_op:
                    opp_sp = self.active_species.get(self.opp_side, "")
                    my_sp = self.active_species.get(self.my_side, "")
                    opp_mon = self.sides[self.opp_side].get(opp_sp)
                    my_mon = self.sides[self.my_side].get(my_sp)
                    if opp_mon and my_mon:
                        our_spe = my_mon.stats.get("spe", 14)
                        if my_mon.boosts["spe"] > 0:
                            our_spe = (our_spe * (2 + my_mon.boosts["spe"])) // 2
                        elif my_mon.boosts["spe"] < 0:
                            our_spe = (our_spe * 2) // (2 - my_mon.boosts["spe"])
                        if to_id(my_mon.item) == "choicescarf":
                            our_spe = (our_spe * 3) // 2
                        if my_mon.status == "par":
                            our_spe = our_spe // 2 if self.gen >= 7 else our_spe // 4
                        self.belief.ensure(opp_sp).observe_move_order(
                            opp_first=(self._turn_first_mover == self.opp_side),
                            our_effective_speed=our_spe,
                            weather=self.weather,
                            terrain=self.terrain,
                            trick_room=(self.trick_room_turns > 0),
                            opp_boost_spe=opp_mon.boosts["spe"],
                            opp_status=opp_mon.status,
                        )
            # Clear turn counters
            self._turn_first_mover = None
            self._turn_moves.clear()
            self._last_move_actor = None
            self._last_move_name = ""
            self._last_move_crit = False
            for s in ("p1", "p2"):
                sp = self.active_species.get(s, "")
                if sp and sp in self.sides[s]:
                    self.sides[s][sp].first_turn = False
                for k in ("reflect", "light_screen", "aurora_veil", "tailwind"):
                    if self.side_conds[s][k] > 0:
                        self.side_conds[s][k] -= 1
            if self.trick_room_turns > 0:
                self.trick_room_turns -= 1
            if self.weather_turns > 0 and self.weather_turns < 255:
                self.weather_turns -= 1
                if self.weather_turns == 0:
                    self.weather = ""
            if self.terrain_turns > 0:
                self.terrain_turns -= 1
                if self.terrain_turns == 0:
                    self.terrain = ""
            try:
                self.turn = int(parts[2])
            except ValueError:
                pass

        elif cmd == "tier" and len(parts) >= 3:
            fmt = normalize_format(parts[2])
            if fmt != self.fmt:
                self.fmt = fmt
                self.lib = get_setlib(fmt)
                self.gen = self.lib.gen
                self.belief = TeamBelief(self.lib)

        elif cmd == "poke" and len(parts) >= 4:
            side = parts[2]
            if side in ("p1", "p2"):
                sp = self.lib.canonical_species(_parse_details_species(parts[3]))
                mon = self._ensure_mon(side, sp)
                mon.revealed = True
                if side == self.opp_side:
                    self.belief.ensure(sp)

        elif cmd in ("switch", "drag", "replace") and len(parts) >= 5:
            slot = parts[2]
            side = slot[:2]
            if side not in ("p1", "p2"):
                return
            # Reset old active volatiles
            old_sp = self.active_species.get(side, "")
            if old_sp and old_sp in self.sides[side]:
                old = self.sides[side][old_sp]
                old.active = False
                old.boosts = {k: 0 for k in old.boosts}
                old.sub_hp = 0
                old.leech_seed = False
            sp = self.lib.canonical_species(_parse_details_species(parts[3]))
            mon = self._ensure_mon(side, sp)
            cur, mx, st, pix = parse_hp_condition(parts[4])
            mon.hp_cur = cur
            mon.hp_max = mx
            mon.pixel_mode = pix
            mon.status = "" if st == "fnt" else st
            mon.fainted = st == "fnt" or cur == 0
            mon.active = True
            mon.first_turn = True
            mon.revealed = True
            self.active_species[side] = sp
            if side == self.opp_side:
                if old_sp and old_sp in self.sides[side] and not self.sides[side][old_sp].fainted:
                    self._update_opp_model_weights(f"switch{sp}")
                self.belief.ensure(sp)

        elif cmd == "move" and len(parts) >= 4:
            side, mon = self._mon_for_slot(parts[2])
            if not mon:
                return
            mv_name = parts[3].strip()
            mv_info = self.lib.move_info(mv_name)
            prio = int(mv_info.get("priority", 0))
            if to_id(mv_name) == "fakeout" and self.gen <= 4:
                prio = 1
            elif to_id(mv_name) == "extremespeed" and self.gen <= 4:
                prio = 1
            if self._turn_first_mover is None:
                self._turn_first_mover = side
            self._turn_moves[side] = (mv_name, prio)
            self._last_move_actor = side
            self._last_move_name = mv_name
            self._last_move_crit = False
            if mv_name and to_id(mv_name) not in {to_id(m) for m in mon.moves}:
                mon.moves.append(mv_name)
            if side == self.opp_side:
                self._update_opp_model_weights(mv_name)
                self.belief.ensure(mon.species).observe_move(mv_name)
            # Snapshot defender HP before damage line
            def_side = "p2" if side == "p1" else "p1"
            def_sp = self.active_species.get(def_side, "")
            if def_sp and def_sp in self.sides[def_side]:
                dm = self.sides[def_side][def_sp]
                self._last_hp_before[def_side] = (dm.hp_cur, dm.hp_max, dm.pixel_mode)
            self._last_hp_before[side] = (mon.hp_cur, mon.hp_max, mon.pixel_mode)

        elif cmd == "-crit":
            self._last_move_crit = True

        elif cmd in ("-damage", "-heal") and len(parts) >= 4:
            side, mon = self._mon_for_slot(parts[2])
            if not mon:
                return
            before_cur, before_max, before_pix = mon.hp_cur, mon.hp_max, mon.pixel_mode
            cur, mx, st, pix = parse_hp_condition(parts[3])
            mon.hp_cur = cur
            mon.hp_max = mx
            mon.pixel_mode = pix
            mon.status = "" if st == "fnt" else st
            mon.fainted = st == "fnt" or cur == 0
            extra = "|".join(parts[4:])

            # Check Life Orb recoil observation on opponent!
            if cmd == "-damage" and "[from] item: Life Orb" in extra and side == self.opp_side:
                self.belief.ensure(mon.species).observe_life_orb_recoil(before_cur, cur, pixel_mode=pix)
            # Check berry / item reveal from damage/heal source
            elif "[from] item:" in extra:
                m_it = re.search(r"\[from\] item:\s*([^|\]]+)", extra)
                if m_it:
                    item_name = m_it.group(1).strip()
                    mon.item = item_name
                    if side == self.opp_side:
                        self.belief.ensure(mon.species).observe_item(item_name, lost=False)
            # Direct hit damage inference
            elif cmd == "-damage" and "[from]" not in extra and self._last_move_actor and self._last_move_actor != side:
                if side == self.opp_side:
                    our_dict = self._my_active_dict()
                    if our_dict and self._last_move_name and before_cur > cur:
                        self.belief.ensure(mon.species).observe_our_hit(
                            our_dict,
                            self._last_move_name,
                            before_cur,
                            cur,
                            field=self._current_field_dict(self.opp_side),
                            is_crit=self._last_move_crit,
                            pixel_mode=pix,
                            opp_boosts=dict(mon.boosts),
                            opp_status=mon.status,
                        )
                elif side == self.my_side and before_max <= 45 and not pix:
                    opp_sp = self.active_species.get(self.opp_side, "")
                    opp_mon = self.sides[self.opp_side].get(opp_sp)
                    our_dict = self._my_active_dict()
                    exact_dmg = before_cur - cur
                    if opp_mon and our_dict and self._last_move_name and exact_dmg > 0:
                        self.belief.ensure(opp_sp).observe_their_hit(
                            our_dict,
                            self._last_move_name,
                            exact_dmg,
                            field=self._current_field_dict(self.my_side),
                            is_crit=self._last_move_crit,
                            opp_boosts=dict(opp_mon.boosts),
                            opp_status=opp_mon.status,
                        )

        elif cmd == "faint" and len(parts) >= 3:
            side, mon = self._mon_for_slot(parts[2])
            if mon:
                mon.hp_cur = 0
                mon.fainted = True
                mon.status = "fnt"

        elif cmd == "-status" and len(parts) >= 4:
            _, mon = self._mon_for_slot(parts[2])
            if mon:
                mon.status = parts[3].strip()

        elif cmd == "-curestatus" and len(parts) >= 4:
            _, mon = self._mon_for_slot(parts[2])
            if mon:
                mon.status = ""

        elif cmd in ("-boost", "-unboost") and len(parts) >= 5:
            _, mon = self._mon_for_slot(parts[2])
            if mon:
                stat = parts[3].strip()
                try:
                    amt = int(parts[4]) * (1 if cmd == "-boost" else -1)
                except ValueError:
                    amt = 0
                if stat in mon.boosts:
                    mon.boosts[stat] = max(-6, min(6, mon.boosts[stat] + amt))

        elif cmd == "-clearallboost":
            for s in ("p1", "p2"):
                sp = self.active_species.get(s, "")
                if sp and sp in self.sides[s]:
                    self.sides[s][sp].boosts = {k: 0 for k in self.sides[s][sp].boosts}

        elif cmd == "-item" and len(parts) >= 4:
            side, mon = self._mon_for_slot(parts[2])
            if mon:
                item_name = parts[3].strip()
                mon.item = item_name
                mon.item_lost = False
                if side == self.opp_side:
                    self.belief.ensure(mon.species).observe_item(item_name, lost=False)

        elif cmd == "-enditem" and len(parts) >= 4:
            side, mon = self._mon_for_slot(parts[2])
            if mon:
                item_name = parts[3].strip()
                mon.item = item_name
                mon.item_lost = True
                if side == self.opp_side:
                    self.belief.ensure(mon.species).observe_item(item_name, lost=True)

        elif cmd == "-ability" and len(parts) >= 4:
            side, mon = self._mon_for_slot(parts[2])
            if mon:
                ab_name = parts[3].strip()
                mon.ability = ab_name
                if side == self.opp_side:
                    self.belief.ensure(mon.species).observe_ability(ab_name)

        elif cmd == "-weather" and len(parts) >= 3:
            w = to_id(parts[2])
            if w in ("none", ""):
                self.weather = ""
                self.weather_turns = 0
            elif "sand" in w:
                self.weather = "sand"
                if self.weather_turns == 0:
                    self.weather_turns = 5 if self.gen >= 6 else 255
            elif "rain" in w:
                self.weather = "rain"
                if self.weather_turns == 0:
                    self.weather_turns = 5 if self.gen >= 6 else 255
            elif "sun" in w:
                self.weather = "sun"
                if self.weather_turns == 0:
                    self.weather_turns = 5 if self.gen >= 6 else 255
            elif "hail" in w or "snow" in w:
                self.weather = "hail"
                if self.weather_turns == 0:
                    self.weather_turns = 5 if self.gen >= 6 else 255

        elif cmd == "-fieldstart" and len(parts) >= 3:
            txt = to_id(parts[2])
            if "electricterrain" in txt:
                self.terrain, self.terrain_turns = "electric", 5
            elif "grassyterrain" in txt:
                self.terrain, self.terrain_turns = "grassy", 5
            elif "mistyterrain" in txt:
                self.terrain, self.terrain_turns = "misty", 5
            elif "psychicterrain" in txt:
                self.terrain, self.terrain_turns = "psychic", 5
            elif "trickroom" in txt:
                self.trick_room_turns = 5

        elif cmd == "-fieldend" and len(parts) >= 3:
            txt = to_id(parts[2])
            if "terrain" in txt:
                self.terrain, self.terrain_turns = "", 0
            elif "trickroom" in txt:
                self.trick_room_turns = 0

        elif cmd == "-sidestart" and len(parts) >= 4:
            side = parts[2][:2]
            if side in self.side_conds:
                txt = to_id(parts[3])
                sc = self.side_conds[side]
                if "stealthrock" in txt:
                    sc["stealth_rock"] = True
                elif "toxicspikes" in txt:
                    sc["toxic_spikes"] = min(2, sc["toxic_spikes"] + 1)
                elif "spikes" in txt:
                    sc["spikes"] = min(3, sc["spikes"] + 1)
                elif "stickyweb" in txt:
                    sc["sticky_web"] = True
                elif "reflect" in txt:
                    sc["reflect"] = 5
                elif "lightscreen" in txt:
                    sc["light_screen"] = 5
                elif "auroraveil" in txt:
                    sc["aurora_veil"] = 5
                elif "tailwind" in txt:
                    sc["tailwind"] = 4

        elif cmd == "-sideend" and len(parts) >= 4:
            side = parts[2][:2]
            if side in self.side_conds:
                txt = to_id(parts[3])
                sc = self.side_conds[side]
                if "stealthrock" in txt:
                    sc["stealth_rock"] = False
                elif "toxicspikes" in txt:
                    sc["toxic_spikes"] = 0
                elif "spikes" in txt:
                    sc["spikes"] = 0
                elif "stickyweb" in txt:
                    sc["sticky_web"] = False
                elif "reflect" in txt:
                    sc["reflect"] = 0
                elif "lightscreen" in txt:
                    sc["light_screen"] = 0
                elif "auroraveil" in txt:
                    sc["aurora_veil"] = 0
                elif "tailwind" in txt:
                    sc["tailwind"] = 0

        elif cmd == "-start" and len(parts) >= 4:
            _, mon = self._mon_for_slot(parts[2])
            if mon:
                v = to_id(parts[3])
                if "substitute" in v:
                    mon.sub_hp = max(1, (mon.stats.get("hp", 20)) // 4)
                elif "leechseed" in v:
                    mon.leech_seed = True
                elif "flashfire" in v:
                    mon.flash_fire = True

        elif cmd == "-end" and len(parts) >= 4:
            _, mon = self._mon_for_slot(parts[2])
            if mon:
                v = to_id(parts[3])
                if "substitute" in v:
                    mon.sub_hp = 0
                elif "leechseed" in v:
                    mon.leech_seed = False

        elif cmd == "win" and len(parts) >= 3:
            self.winner = parts[2].strip()

    def build_world_battle(self, rng: random.Random) -> Any:
        """Build a Rust lc_sim.Battle sampled from our exact state + opponent Bayesian TeamBelief."""
        import lc_sim

        def build_team(side: str, is_ours: bool) -> tuple[list[dict[str, Any]], int]:
            mons_dict = self.sides[side]
            active_sp = self.active_species.get(side, "")
            ordered: list[MonState] = []
            if active_sp and active_sp in mons_dict:
                ordered.append(mons_dict[active_sp])
            for sp, m in mons_dict.items():
                if sp != active_sp:
                    ordered.append(m)

            specs: list[dict[str, Any]] = []
            for m in ordered[:6]:
                if is_ours:
                    spec = self._mon_state_to_spec(m, is_ours=True)
                else:
                    sampled = self.belief.ensure(m.species).sample_spec(rng)
                    spec = {
                        **sampled,
                        "status": m.status,
                        "boosts": dict(m.boosts),
                        "hp_frac": 0.0 if m.fainted else (m.hp_cur / max(m.hp_max, 1)),
                        "revealed": True,
                        "first_turn": m.first_turn,
                        "sub_hp": m.sub_hp,
                        "leech_seed": m.leech_seed,
                        "flash_fire": m.flash_fire,
                        "item_revealed": bool(m.item or m.item_lost),
                        "ability_revealed": bool(m.ability),
                    }
                specs.append(spec)

            # Pad unrevealed bench slots (DPP/ADV LC no-Team-Preview!)
            if len(specs) < 6 and not is_ours:
                rev_sp = [m.species for m in ordered]
                preds = self.lib.predict_unrevealed_teammates(rev_sp, top_k=10)
                for _ in range(6 - len(specs)):
                    if preds:
                        names = [x[0] for x in preds]
                        ws = [max(x[1], 1e-4) for x in preds]
                        sp_pick = rng.choices(names, weights=ws, k=1)[0]
                        preds = [x for x in preds if x[0] != sp_pick]
                    else:
                        sp_pick = "Gligar" if self.gen == 4 else "Mienfoo"
                    sampled = self.belief.ensure(sp_pick).sample_spec(rng)
                    specs.append({**sampled, "hp_frac": 1.0, "revealed": False})
            return specs, 0

        my_team, my_act = build_team(self.my_side, is_ours=True)
        op_team, op_act = build_team(self.opp_side, is_ours=False)
        t0, t1 = (my_team, op_team) if self.my_side == "p1" else (op_team, my_team)
        b = lc_sim.Battle(self.lib.rust_dex, t0, t1)
        b.set_active(0 if self.my_side == "p1" else 1, my_act)
        b.set_active(1 if self.my_side == "p1" else 0, op_act)
        b.set_field(
            weather=self.weather,
            weather_turns=self.weather_turns,
            terrain=self.terrain,
            terrain_turns=self.terrain_turns,
            trick_room_turns=self.trick_room_turns,
            turn=self.turn,
        )
        for s_idx, s_key in enumerate(("p1", "p2")):
            sc = self.side_conds[s_key]
            b.set_side_conditions(
                s_idx,
                stealth_rock=sc["stealth_rock"],
                spikes=sc["spikes"],
                toxic_spikes=sc["toxic_spikes"],
                sticky_web=sc["sticky_web"],
                reflect=sc["reflect"],
                light_screen=sc["light_screen"],
                aurora_veil=sc["aurora_veil"],
                tailwind=sc["tailwind"],
            )
        if self.force_switch:
            b.set_need_switch(0 if self.my_side == "p1" else 1, True)
        return b

    def opponent_intel(self) -> dict[str, Any]:
        opp_sp = self.active_species.get(self.opp_side, "")
        active_info = self.belief.ensure(opp_sp).summary() if opp_sp else None
        rev_sp = list(self.sides[self.opp_side].keys())
        unrev = self.belief.predict_unrevealed_bench(rev_sp, top_k=4)
        return {
            "active": active_info,
            "revealed_count": len(rev_sp),
            "revealed_species": rev_sp,
            "predicted_unrevealed": unrev,
        }
