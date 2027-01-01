#!/usr/bin/env node
/**
 * Export gen-accurate compact dex JSON files for Gen 4, 3, 5, 6, 7, 8 LC
 * directly from @pkmn/dex into ../../data/dex/gen{g}.json.
 *
 * Includes:
 * - Species (LC-eligible + common formes/nfe/lc-tier mons, stats, types, abilities, weightkg, nfe)
 * - Moves (basePower, accuracy, type, category, priority, flags, secondary, drain, recoil, multihit, target, zMovePower)
 * - Abilities (id, name)
 * - Items (id, name, fling, megaStone, zMove)
 * - Type chart (damage taken matrix per attacking/defending type, accurate per gen!)
 * - Gen-specific type physical/special map for Gen 3
 */

import fs from 'node:fs';
import path from 'node:path';
import {fileURLToPath} from 'node:url';
import {Dex} from '@pkmn/dex';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const OUT_DIR = path.resolve(__dirname, '../../data/dex');
fs.mkdirSync(OUT_DIR, {recursive: true});

const GENS = [4, 3, 5, 6, 7, 8];

const GEN3_SPECIAL_TYPES = new Set([
  'Fire', 'Water', 'Electric', 'Grass', 'Ice', 'Psychic', 'Dragon', 'Dark',
]);

// Z-Move base power conversion for Gen 7 status-less damaging moves (standard SM table)
function calcZPower(move) {
  if (move.category === 'Status') return 0;
  if (move.zMove && move.zMove.basePower) return move.zMove.basePower;
  const bp = move.basePower || 0;
  if (bp <= 0) return 100;
  if (bp <= 55) return 100;
  if (bp <= 65) return 120;
  if (bp <= 75) return 140;
  if (bp <= 85) return 160;
  if (bp <= 95) return 175;
  if (bp <= 100) return 180;
  if (bp <= 110) return 185;
  if (bp <= 125) return 190;
  if (bp <= 130) return 195;
  return 200;
}

function exportGen(gen) {
  const gDex = Dex.forGen(gen);

  // Types present in this gen
  const types = [];
  for (const t of gDex.types.all()) {
    if (t.exists && t.name !== 'Stellar' && t.name !== '???') {
      if (gen < 6 && t.name === 'Fairy') continue;
      types.push(t.name);
    }
  }
  types.sort();

  // Type effectiveness matrix: chart[atkType][defType] = multiplier (0, 0.5, 1, 2)
  const chart = {};
  for (const atk of types) {
    chart[atk] = {};
    for (const def of types) {
      const defData = gDex.types.get(def);
      const dt = defData.damageTaken ? defData.damageTaken[atk] : 0;
      let mult = 1;
      if (dt === 1) mult = 2;
      else if (dt === 2) mult = 0.5;
      else if (dt === 3) mult = 0;
      chart[atk][def] = mult;
    }
  }

  // Species: include all non-nonstandard/valid base/regional formes (especially NFE/LC/single-stage)
  const species = {};
  for (const s of gDex.species.all()) {
    if (!s.exists || s.isNonstandard === 'CAP' || s.isNonstandard === 'Custom') continue;
    if (s.gen > gen) continue;
    // Skip pure Gigantamax / Totem / cosmetic clutter
    if (s.forme && (s.forme.includes('Gmax') || s.forme.includes('Totem'))) continue;
    const abils = {};
    if (s.abilities) {
      for (const [k, v] of Object.entries(s.abilities)) {
        if (v) abils[k] = v;
      }
    }
    species[s.id] = {
      id: s.id,
      name: s.name,
      num: s.num,
      types: s.types,
      baseStats: s.baseStats,
      abilities: abils,
      weightkg: s.weightkg || 10,
      nfe: Boolean(s.nfe || (s.evos && s.evos.length > 0)),
      prevo: s.prevo || null,
      evos: s.evos || [],
      tier: s.tier || '',
    };
  }

  // Moves
  const moves = {};
  for (const m of gDex.moves.all()) {
    if (!m.exists || m.isNonstandard === 'CAP' || m.isNonstandard === 'Custom') continue;
    if (m.gen > gen) continue;
    let category = m.category;
    if (gen <= 3 && category !== 'Status') {
      category = GEN3_SPECIAL_TYPES.has(m.type) ? 'Special' : 'Physical';
    }
    const multihit = m.multihit ?? null;
    const secondary = m.secondary ? {
      chance: m.secondary.chance ?? 100,
      status: m.secondary.status ?? null,
      volatileStatus: m.secondary.volatileStatus ?? null,
      boosts: m.secondary.boosts ?? null,
      self: m.secondary.self ? {boosts: m.secondary.self.boosts ?? null} : null,
    } : null;
    moves[m.id] = {
      id: m.id,
      name: m.name,
      num: m.num,
      type: m.type,
      category,
      basePower: m.basePower || 0,
      accuracy: m.accuracy === true ? 0 : (m.accuracy || 100), // 0 = never miss
      pp: m.pp || 5,
      priority: m.priority || 0,
      target: m.target || 'normal',
      flags: m.flags || {},
      drain: m.drain || null,
      recoil: m.recoil || null,
      multihit,
      willCrit: Boolean(m.willCrit),
      critRatio: m.critRatio || 1,
      status: m.status || null,
      volatileStatus: m.volatileStatus || null,
      boosts: m.boosts || null,
      self: m.self ? {
        boosts: m.self.boosts || null,
        volatileStatus: m.self.volatileStatus || null,
      } : null,
      secondary,
      selfdestruct: m.selfdestruct || null,
      selfSwitch: m.selfSwitch || null,
      forceSwitch: Boolean(m.forceSwitch),
      ignoreDefensive: Boolean(m.ignoreDefensive),
      ignoreAbility: Boolean(m.ignoreAbility),
      overrideOffensiveStat: m.overrideOffensiveStat || null,
      overrideDefensiveStat: m.overrideDefensiveStat || null,
      weather: m.weather || null,
      terrain: m.terrain || null,
      sideCondition: m.sideCondition || null,
      heal: m.heal || null,
      damage: (typeof m.damage === 'number' || typeof m.damage === 'string') ? m.damage : null,
      zPower: gen === 7 ? calcZPower(m) : 0,
    };
  }

  // Abilities
  const abilities = {};
  for (const a of gDex.abilities.all()) {
    if (!a.exists || a.isNonstandard === 'CAP' || a.isNonstandard === 'Custom') continue;
    if (a.gen > gen) continue;
    abilities[a.id] = {id: a.id, name: a.name, num: a.num};
  }

  // Items
  const items = {};
  for (const it of gDex.items.all()) {
    if (!it.exists || it.isNonstandard === 'CAP' || it.isNonstandard === 'Custom') continue;
    if (it.gen > gen) continue;
    items[it.id] = {
      id: it.id,
      name: it.name,
      num: it.num,
      fling: it.fling ? {basePower: it.fling.basePower || 0} : null,
      isBerry: Boolean(it.isBerry),
      isGem: Boolean(it.isGem),
      zMove: Boolean(it.zMove),
      naturalGift: it.naturalGift ? {basePower: it.naturalGift.basePower, type: it.naturalGift.type} : null,
    };
  }

  const out = {
    gen,
    format: `gen${gen}lc`,
    types,
    typeChart: chart,
    species,
    moves,
    abilities,
    items,
  };

  const outPath = path.join(OUT_DIR, `gen${gen}.json`);
  fs.writeFileSync(outPath, JSON.stringify(out));
  const kb = (fs.statSync(outPath).size / 1024).toFixed(1);
  console.log(`Exported gen${gen}: ${Object.keys(species).length} species, ${Object.keys(moves).length} moves, ${Object.keys(items).length} items, ${Object.keys(abilities).length} abilities (${kb} KB)`);
}

for (const g of GENS) {
  exportGen(g);
}
