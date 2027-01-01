#!/usr/bin/env node
/**
 * Team legality validator & quick sim oracle using @pkmn/sim.
 *
 * Modes:
 *   node sim_oracle.mjs validate <format>   (reads Showdown team text on stdin)
 *   node sim_oracle.mjs check               (prints supported LC format info)
 */

import {Dex, TeamValidator, Teams} from '@pkmn/sim';

const mode = process.argv[2] || 'check';
const formatId = process.argv[3] || 'gen4lc';

if (mode === 'check') {
  const formats = ['gen4lc', 'gen3lc', 'gen5lc', 'gen6lc', 'gen7lc', 'gen8lc'];
  const out = formats.map(id => {
    const f = Dex.formats.get(id);
    return {id, name: f.name, exists: f.exists, gen: f.mod ? parseInt(f.mod.replace('gen', ''), 10) : 9};
  });
  console.log(JSON.stringify(out, null, 2));
} else if (mode === 'validate') {
  let input = '';
  process.stdin.setEncoding('utf8');
  process.stdin.on('data', c => { input += c; });
  process.stdin.on('end', () => {
    const validator = new TeamValidator(formatId);
    const team = Teams.import(input);
    if (!team) {
      console.log(JSON.stringify({valid: false, problems: ['Failed to parse team']}));
      return;
    }
    const problems = validator.validateTeam(team);
    console.log(JSON.stringify({valid: !problems || problems.length === 0, problems: problems || []}));
  });
}
