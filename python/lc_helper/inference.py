"""
Bayesian Lv. 5 LC spread, item, ability, and move inference (inspired by Hog Clanker & Wolfe_Alt6767).

Strictly separates:
  * PROVEN hypotheses: discrete (spread x item x ability) combinations consistent with ALL observed
    damage rolls, move order, Life Orb recoil, and berry heals in THIS game.
  * POSTERIOR weights: Smogon LC prior * observation likelihood, normalized inside the proven set.

If an observation matches NO hypothesis (e.g. unmodeled volatile/partner effect), it is recorded in
`contradictions` rather than wiping out the belief state.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Any

import lc_sim

from .setlib import LCSetLibrary, STATS, nature_mult_10, to_id


def showdown_display_pct(hp: int, maxhp: int) -> int:
    """Exact Showdown HP Percentage Mod (from sim/pokemon.ts:1987): ceil(hp/maxhp*100), capped at 99 if hp < maxhp."""
    if hp <= 0:
        return 0
    if hp >= maxhp:
        return 100
    pct = math.ceil((hp / maxhp) * 100)
    if pct == 100:
        pct = 99
    return max(1, pct)


def showdown_display_pixels(hp: int, maxhp: int) -> int:
    """Exact Showdown 48-pixel HP bar formula (from sim/pokemon.ts:1994): floor(hp/maxhp*48) || 1."""
    if hp <= 0:
        return 0
    return max(1, int((hp / maxhp) * 48))


@dataclass
class Hypothesis:
    nature: str
    evs: dict[str, int]
    ivs: dict[str, int]
    stats: dict[str, int]
    item: str
    ability: str
    prior: float
    log_lik: float = 0.0
    proven: bool = True


@dataclass
class SpreadBelief:
    lib: LCSetLibrary
    species: str
    hypotheses: list[Hypothesis] = field(default_factory=list)
    revealed_item: str | None = None
    item_lost: bool = False
    revealed_ability: str | None = None
    revealed_moves: list[str] = field(default_factory=list)
    contradictions: int = 0
    observations: int = 0

    def __post_init__(self) -> None:
        self.species = self.lib.canonical_species(self.species)
        if not self.hypotheses:
            self._init_hypotheses()

    def _init_hypotheses(self) -> None:
        spreads = self.lib.spread_priors(self.species)[:10]
        items = list(self.lib.item_priors(self.species).items())[:8]
        abils = list(self.lib.ability_priors(self.species).items())[:4]

        hyps: list[Hypothesis] = []
        for sp in spreads:
            for item_name, iw in items:
                for ab_name, aw in abils:
                    p = max(sp["weight"] * iw * aw, 1e-8)
                    hyps.append(
                        Hypothesis(
                            nature=sp["nature"],
                            evs=dict(sp["evs"]),
                            ivs=dict(sp["ivs"]),
                            stats=dict(sp["stats"]),
                            item=item_name,
                            ability=ab_name,
                            prior=p,
                        )
                    )
        total = sum(h.prior for h in hyps) or 1.0
        for h in hyps:
            h.prior /= total
        self.hypotheses = hyps

    def active_hypotheses(self) -> list[Hypothesis]:
        p = [h for h in self.hypotheses if h.proven]
        return p if p else self.hypotheses

    def posterior_weights(self) -> list[float]:
        active = self.active_hypotheses()
        raw = [h.prior * math.exp(max(min(h.log_lik, 30.0), -30.0)) for h in active]
        total = sum(raw)
        if total <= 0.0:
            return [1.0 / len(active)] * len(active)
        return [w / total for w in raw]

    def observe_move(self, move_name: str) -> None:
        if move_name and move_name != "Struggle" and to_id(move_name) not in {to_id(m) for m in self.revealed_moves}:
            self.revealed_moves.append(move_name)

    def observe_item(self, item_name: str, lost: bool = False) -> None:
        item_clean = item_name.strip()
        if not item_clean:
            return
        self.revealed_item = item_clean
        if lost:
            self.item_lost = True
        self.observations += 1
        target_id = to_id(item_clean)
        matches = [h for h in self.hypotheses if h.proven and to_id(h.item) == target_id]
        if matches:
            for h in self.hypotheses:
                if to_id(h.item) != target_id:
                    h.proven = False
        else:
            # Item wasn't in our top-8 prior list; clone top spreads with this proven item
            spreads = self.lib.spread_priors(self.species)[:8]
            abils = list(self.lib.ability_priors(self.species).items())[:4]
            new_hyps: list[Hypothesis] = []
            for sp in spreads:
                for ab_name, aw in abils:
                    new_hyps.append(
                        Hypothesis(
                            nature=sp["nature"],
                            evs=dict(sp["evs"]),
                            ivs=dict(sp["ivs"]),
                            stats=dict(sp["stats"]),
                            item=item_clean,
                            ability=ab_name,
                            prior=max(sp["weight"] * aw, 1e-6),
                        )
                    )
            tot = sum(h.prior for h in new_hyps) or 1.0
            for h in new_hyps:
                h.prior /= tot
            self.hypotheses = new_hyps

    def observe_ability(self, ability_name: str) -> None:
        ab_clean = ability_name.strip()
        if not ab_clean:
            return
        self.revealed_ability = ab_clean
        self.observations += 1
        target_id = to_id(ab_clean)
        if any(h.proven and to_id(h.ability) == target_id for h in self.hypotheses):
            for h in self.hypotheses:
                if to_id(h.ability) != target_id:
                    h.proven = False
        else:
            self.contradictions += 1

    def observe_life_orb_recoil(self, before_pct: int, after_pct: int, pixel_mode: bool = False) -> None:
        """In LC, 19 HP takes 1 HP recoil (5.3%), while 20+ HP takes 2 HP recoil (9-10%)!"""
        self.observe_item("Life Orb", lost=False)
        drop = before_pct - after_pct
        if drop <= 0:
            return
        self.observations += 1
        compatible = []
        for h in self.active_hypotheses():
            maxhp = h.stats["hp"]
            lo_dmg = max(1, maxhp // 10)
            # Check if any integer starting HP displaying before_pct yields after_pct after lo_dmg
            ok = False
            for start_hp in range(1, maxhp + 1):
                disp_b = showdown_display_pixels(start_hp, maxhp) if pixel_mode else showdown_display_pct(start_hp, maxhp)
                if disp_b != before_pct:
                    continue
                end_hp = max(0, start_hp - lo_dmg)
                disp_a = showdown_display_pixels(end_hp, maxhp) if pixel_mode else showdown_display_pct(end_hp, maxhp)
                if disp_a == after_pct:
                    ok = True
                    break
            if ok:
                compatible.append(h)
        if compatible:
            compat_ids = {id(h) for h in compatible}
            for h in self.hypotheses:
                if id(h) not in compat_ids:
                    h.proven = False
        else:
            self.contradictions += 1

    def observe_move_order(
        self,
        opp_first: bool,
        our_effective_speed: int,
        weather: str = "",
        terrain: str = "",
        trick_room: bool = False,
        opp_boost_spe: int = 0,
        opp_status: str = "",
    ) -> None:
        """Eliminate/reweight Speed & Choice Scarf hypotheses from observed same-priority move order."""
        self.observations += 1
        gen = self.lib.gen
        lik_map: dict[int, float] = {}
        any_compat = False
        for h in self.active_hypotheses():
            spe = h.stats["spe"]
            if opp_boost_spe > 0:
                spe = (spe * (2 + opp_boost_spe)) // 2
            elif opp_boost_spe < 0:
                spe = (spe * 2) // (2 - opp_boost_spe)
            it_id = to_id(h.item)
            ab_id = to_id(h.ability)
            if not self.item_lost and it_id == "choicescarf":
                spe = (spe * 3) // 2
            elif not self.item_lost and it_id in ("ironball", "machobrace"):
                spe //= 2
            if (ab_id == "chlorophyll" and weather == "sun") or (ab_id == "swiftswim" and weather == "rain") \
               or (ab_id == "sandrush" and weather == "sand") or (ab_id == "slushrush" and weather == "hail") \
               or (ab_id == "surgesurfer" and terrain == "electric"):
                spe *= 2
            if opp_status == "par":
                spe = spe // 2 if gen >= 7 else spe // 4
            if trick_room:
                if opp_first:
                    ok = spe <= our_effective_speed
                    prob = 1.0 if spe < our_effective_speed else (0.5 if spe == our_effective_speed else 0.0)
                else:
                    ok = spe >= our_effective_speed
                    prob = 1.0 if spe > our_effective_speed else (0.5 if spe == our_effective_speed else 0.0)
            else:
                if opp_first:
                    ok = spe >= our_effective_speed
                    prob = 1.0 if spe > our_effective_speed else (0.5 if spe == our_effective_speed else 0.0)
                else:
                    ok = spe <= our_effective_speed
                    prob = 1.0 if spe < our_effective_speed else (0.5 if spe == our_effective_speed else 0.0)
            if ok:
                any_compat = True
            lik_map[id(h)] = prob

        if any_compat:
            for h in self.active_hypotheses():
                p = lik_map[id(h)]
                if p <= 0.0:
                    h.proven = False
                else:
                    h.log_lik += math.log(p)
        else:
            self.contradictions += 1

    def observe_our_hit(
        self,
        our_mon: dict[str, Any],
        move_name: str,
        before_disp: int,
        after_disp: int,
        field: dict[str, Any] | None = None,
        is_crit: bool = False,
        pixel_mode: bool = False,
        opp_boosts: dict[str, int] | None = None,
        opp_status: str = "",
    ) -> None:
        """Eliminate opponent HP/Def/SpD/Eviolite/item/ability hypotheses inconsistent with observed HP% drop."""
        if is_crit or before_disp <= after_disp:
            return
        self.observations += 1
        f = dict(field or {})
        f["is_crit"] = False
        lik_map: dict[int, float] = {}
        any_compat = False

        for h in self.active_hypotheses():
            opp_dict = {
                "species": self.species,
                "level": 5,
                "item": "" if self.item_lost else h.item,
                "ability": h.ability,
                "nature": h.nature,
                "evs": h.evs,
                "ivs": h.ivs,
                "status": opp_status,
                "boosts": opp_boosts or {},
                "cur_hp": h.stats["hp"],
            }
            rolls = lc_sim.calc_damage_rolls(self.lib.rust_dex, our_mon, opp_dict, move_name, f)
            maxhp = h.stats["hp"]
            start_hps = [
                hp for hp in range(1, maxhp + 1)
                if (showdown_display_pixels(hp, maxhp) if pixel_mode else showdown_display_pct(hp, maxhp)) == before_disp
            ]
            if not start_hps:
                lik_map[id(h)] = 0.0
                continue
            hits = 0
            total = len(start_hps) * 16
            for shp in start_hps:
                for dmg in rolls:
                    ehp = max(0, shp - dmg)
                    da = showdown_display_pixels(ehp, maxhp) if pixel_mode else showdown_display_pct(ehp, maxhp)
                    if da == after_disp:
                        hits += 1
            prob = hits / max(total, 1)
            if prob > 0.0:
                any_compat = True
            lik_map[id(h)] = prob

        if any_compat:
            for h in self.active_hypotheses():
                p = lik_map[id(h)]
                if p <= 0.0:
                    h.proven = False
                else:
                    h.log_lik += math.log(max(p, 1e-4))
        else:
            self.contradictions += 1

    def observe_their_hit(
        self,
        our_mon: dict[str, Any],
        move_name: str,
        exact_damage: int,
        field: dict[str, Any] | None = None,
        is_crit: bool = False,
        opp_boosts: dict[str, int] | None = None,
        opp_status: str = "",
    ) -> None:
        """Eliminate opponent Atk/SpA/LO/CB/CSpecs/ability hypotheses inconsistent with exact damage dealt to us."""
        self.observe_move(move_name)
        if is_crit or exact_damage <= 0:
            return
        self.observations += 1
        f = dict(field or {})
        f["is_crit"] = False
        lik_map: dict[int, float] = {}
        any_compat = False

        for h in self.active_hypotheses():
            opp_dict = {
                "species": self.species,
                "level": 5,
                "item": "" if self.item_lost else h.item,
                "ability": h.ability,
                "nature": h.nature,
                "evs": h.evs,
                "ivs": h.ivs,
                "status": opp_status,
                "boosts": opp_boosts or {},
                "cur_hp": h.stats["hp"],
            }
            rolls = lc_sim.calc_damage_rolls(self.lib.rust_dex, opp_dict, our_mon, move_name, f)
            hits = sum(1 for r in rolls if r == exact_damage)
            prob = hits / 16.0
            if prob > 0.0:
                any_compat = True
            lik_map[id(h)] = prob

        if any_compat:
            for h in self.active_hypotheses():
                p = lik_map[id(h)]
                if p <= 0.0:
                    h.proven = False
                else:
                    h.log_lik += math.log(max(p, 1e-4))
        else:
            self.contradictions += 1

    def sample_spec(self, rng: random.Random) -> dict[str, Any]:
        active = self.active_hypotheses()
        ws = self.posterior_weights()
        h = rng.choices(active, weights=ws, k=1)[0]
        moves = self.lib.sample_moves(self.species, self.revealed_moves, rng)
        return {
            "species": self.species,
            "level": 5,
            "item": "" if self.item_lost else h.item,
            "ability": h.ability,
            "nature": h.nature,
            "evs": dict(h.evs),
            "ivs": dict(h.ivs),
            "stats": dict(h.stats),
            "moves": moves,
        }

    def best_spec(self) -> dict[str, Any]:
        active = self.active_hypotheses()
        ws = self.posterior_weights()
        idx = max(range(len(active)), key=lambda i: ws[i])
        h = active[idx]
        # Fill top moves by prior after revealed moves
        moves = list(self.revealed_moves)
        rev_ids = {to_id(m) for m in moves}
        for m in self.lib.move_priors(self.species).keys():
            if len(moves) >= 4:
                break
            if to_id(m) not in rev_ids:
                moves.append(m)
                rev_ids.add(to_id(m))
        return {
            "species": self.species,
            "level": 5,
            "item": "" if self.item_lost else h.item,
            "ability": h.ability,
            "nature": h.nature,
            "evs": dict(h.evs),
            "ivs": dict(h.ivs),
            "stats": dict(h.stats),
            "moves": (moves or ["Tackle"])[:4],
        }

    def summary(self) -> dict[str, Any]:
        active = self.active_hypotheses()
        ws = self.posterior_weights()

        item_probs: dict[str, float] = {}
        abil_probs: dict[str, float] = {}
        eff_speeds: list[int] = []
        raw_speeds: list[int] = []
        hps: list[int] = []

        for h, w in zip(active, ws):
            item_key = "(lost)" if self.item_lost else (h.item or "None")
            item_probs[item_key] = item_probs.get(item_key, 0.0) + w
            abil_probs[h.ability or "None"] = abil_probs.get(h.ability or "None", 0.0) + w
            raw_speeds.append(h.stats["spe"])
            es = (h.stats["spe"] * 3) // 2 if (not self.item_lost and to_id(h.item) == "choicescarf") else h.stats["spe"]
            eff_speeds.append(es)
            hps.append(h.stats["hp"])

        # Top predicted unrevealed moves
        rev_ids = {to_id(m) for m in self.revealed_moves}
        pred_moves = [
            {"name": m, "prob": round(min(1.0, float(p)), 3)}
            for m, p in list(self.lib.move_priors(self.species).items())[:8]
            if to_id(m) not in rev_ids
        ][:4]

        return {
            "species": self.species,
            "proven_count": sum(1 for h in self.hypotheses if h.proven),
            "total_hypotheses": len(self.hypotheses),
            "contradictions": self.contradictions,
            "observations": self.observations,
            "raw_speed_range": [min(raw_speeds), max(raw_speeds)] if raw_speeds else [0, 0],
            "effective_speed_range": [min(eff_speeds), max(eff_speeds)] if eff_speeds else [0, 0],
            "hp_range": [min(hps), max(hps)] if hps else [0, 0],
            "items": [
                {"name": k, "prob": round(v, 3)}
                for k, v in sorted(item_probs.items(), key=lambda kv: kv[1], reverse=True)[:5]
            ],
            "abilities": [
                {"name": k, "prob": round(v, 3)}
                for k, v in sorted(abil_probs.items(), key=lambda kv: kv[1], reverse=True)[:3]
            ],
            "revealed_moves": list(self.revealed_moves),
            "predicted_moves": pred_moves,
            "revealed_item": self.revealed_item,
            "item_lost": self.item_lost,
        }

    def to_uncertainty_vector(self) -> list[float]:
        """Compact 64-dim vector encoding proven spread ranges & key item probs (Hog Clanker input!)."""
        s = self.summary()
        vec = [0.0] * 64
        vec[0] = s["raw_speed_range"][0] / 30.0
        vec[1] = s["raw_speed_range"][1] / 30.0
        vec[2] = s["effective_speed_range"][0] / 35.0
        vec[3] = s["effective_speed_range"][1] / 35.0
        vec[4] = s["hp_range"][0] / 35.0
        vec[5] = s["hp_range"][1] / 35.0
        vec[6] = s["proven_count"] / max(s["total_hypotheses"], 1)
        vec[7] = min(s["observations"], 20) / 20.0
        item_map = {to_id(x["name"]): x["prob"] for x in s["items"]}
        vec[8] = item_map.get("eviolite", 0.0)
        vec[9] = item_map.get("berryjuice", 0.0)
        vec[10] = item_map.get("oranberry", 0.0)
        vec[11] = item_map.get("choicescarf", 0.0)
        vec[12] = item_map.get("lifeorb", 0.0)
        vec[13] = item_map.get("focussash", 0.0)
        vec[14] = item_map.get("choiceband", 0.0)
        vec[15] = item_map.get("choicespecs", 0.0)
        vec[16] = 1.0 if self.item_lost else 0.0
        vec[17] = len(self.revealed_moves) / 4.0
        return vec


class TeamBelief:
    def __init__(self, lib: LCSetLibrary):
        self.lib = lib
        self.beliefs: dict[str, SpreadBelief] = {}

    def ensure(self, species: str) -> SpreadBelief:
        canon = self.lib.canonical_species(species)
        if canon not in self.beliefs:
            self.beliefs[canon] = SpreadBelief(self.lib, canon)
        return self.beliefs[canon]

    def predict_unrevealed_bench(self, revealed_species: list[str], top_k: int = 4) -> list[dict[str, Any]]:
        needed = max(0, 6 - len(revealed_species))
        if needed == 0:
            return []
        preds = self.lib.predict_unrevealed_teammates(revealed_species, top_k=top_k)
        return [{"species": sp, "prob": round(p, 3)} for sp, p in preds]
