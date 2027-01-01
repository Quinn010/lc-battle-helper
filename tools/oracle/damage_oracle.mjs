#!/usr/bin/env node
/**
 * Ground-truth Lv. 5 LC damage roll oracle using @smogon/calc.
 *
 * Reads a JSON array of test cases from stdin:
 * [{
 *   "gen": 4,
 *   "attacker": {"name": "Mienfoo", "level": 5, "evs": {...}, "ivs": {...}, "nature": "Jolly", "item": "Life Orb", "ability": "Regenerator", "status": "", "boosts": {...}, "curHP": 21},
 *   "defender": {"name": "Timburr", ...},
 *   "move": {"name": "High Jump Kick", "isCrit": false, "useZ": false, "hits": 1},
 *   "field": {"weather": "Sand", "terrain": "", "defenderSide": {"isSR": false, "spikes": 0, "isReflect": false, "isLightScreen": false, "isAuroraVeil": false}, "attackerSide": {"isHelpingHand": false}}
 * }, ...]
 *
 * Outputs JSON array of results:
 * [{ "rolls": [..16 ints..], "raw": ..., "desc": "..." }, ...]
 */

import {calculate, Generations, Pokemon, Move, Field} from '@smogon/calc';

let input = '';
process.stdin.setEncoding('utf8');
process.stdin.on('data', chunk => { input += chunk; });
process.stdin.on('end', () => {
  const cases = JSON.parse(input);
  const results = cases.map(tc => {
    try {
      const gen = Generations.get(tc.gen);
      const mkPoke = (p) => {
        const opts = {
          level: p.level ?? 5,
        };
        if (p.evs) opts.evs = p.evs;
        if (p.ivs) opts.ivs = p.ivs;
        if (p.nature) opts.nature = p.nature;
        if (p.item) opts.item = p.item;
        if (p.ability) opts.ability = p.ability;
        if (p.status) opts.status = p.status;
        if (p.boosts) opts.boosts = p.boosts;
        if (p.curHP !== undefined) opts.curHP = p.curHP;
        if (p.gender) opts.gender = p.gender;
        return new Pokemon(gen, p.name, opts);
      };
      const attacker = mkPoke(tc.attacker);
      const defender = mkPoke(tc.defender);
      const moveOpts = {};
      if (tc.move.isCrit) moveOpts.isCrit = true;
      if (tc.move.useZ) moveOpts.useZ = true;
      if (tc.move.hits) moveOpts.hits = tc.move.hits;
      if (tc.move.overrides) moveOpts.overrides = tc.move.overrides;
      const move = new Move(gen, tc.move.name, moveOpts);
      const field = new Field(tc.field || {});
      const res = calculate(gen, attacker, defender, move, field);
      const raw = res.damage;
      let rolls;
      if (typeof raw === 'number') {
        rolls = Array(16).fill(raw);
      } else if (Array.isArray(raw)) {
        if (Array.isArray(raw[0])) {
          // Parental Bond or multi-array: flatten first array for standard cases
          rolls = raw[0];
        } else {
          rolls = raw;
        }
      } else {
        rolls = Array(16).fill(0);
      }
      let desc = '';
      try {
        desc = res.desc();
      } catch {
        desc = '0 damage (immune)';
      }
      return {
        rolls,
        attackerStats: attacker.stats,
        defenderStats: defender.stats,
        desc,
      };
    } catch (err) {
      return {error: String(err), tc};
    }
  });
  process.stdout.write(JSON.stringify(results));
});
