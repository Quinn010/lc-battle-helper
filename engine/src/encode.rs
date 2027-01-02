use crate::battle::{Battle, Pokemon, N_ACTIONS};
use crate::damage::{calc_damage_rolls, calc_stat, DamageField, DamageMon};
use crate::dex::{Category, Dex, ATK, DEF, HP, SPA, SPD, SPE};

pub const N_TOKENS: usize = 18;
pub const TOKEN_DIM: usize = 64;
pub const GLOBAL_DIM: usize = 48;
pub const N_IDS_PER_TOKEN: usize = 6;
pub const PAIR_DIM: usize = 4;
pub const PAIR_LEN: usize = 36 * PAIR_DIM;

// ChangClef v3 constants (leak-free, all 4 moves, 18-dim types, opp active moves, 6x6x8 pair table)
pub const N_TOKENS_V3: usize = 22;
pub const N_IDS_PER_TOKEN_V3: usize = 7;
pub const PAIR_DIM_V3: usize = 8;
pub const PAIR_LEN_V3: usize = 36 * PAIR_DIM_V3;

pub struct EncodedObs {
    pub tokens: [f32; N_TOKENS * TOKEN_DIM],
    pub token_ids: [i32; N_TOKENS * N_IDS_PER_TOKEN],
    pub global_feats: [f32; GLOBAL_DIM],
    pub action_mask: [bool; N_ACTIONS],
}

pub struct EncodedObsV2 {
    pub tokens: [f32; N_TOKENS * TOKEN_DIM],
    pub token_ids: [i32; N_TOKENS * N_IDS_PER_TOKEN],
    pub global_feats: [f32; GLOBAL_DIM],
    pub action_mask: [bool; N_ACTIONS],
    pub pair_feats: [f32; PAIR_LEN],
}

pub struct EncodedObsAny {
    pub tokens: [f32; N_TOKENS_V3 * TOKEN_DIM],
    pub token_ids: [i32; N_TOKENS_V3 * N_IDS_PER_TOKEN_V3],
    pub global_feats: [f32; GLOBAL_DIM],
    pub action_mask: [bool; N_ACTIONS],
    pub pair_feats: [f32; PAIR_LEN_V3],
    pub n_tokens: usize,
    pub n_ids: usize,
    pub pair_len: usize,
}

fn write_mon_token(
    out: &mut [f32],
    ids: &mut [i32],
    mon: &Pokemon,
    is_active: bool,
    is_ours: bool,
    dex: &Dex,
    hidden: bool,
) {
    let maxhp = mon.stats[HP].max(1) as f32;
    let hp_frac = mon.cur_hp as f32 / maxhp;
    out[0] = hp_frac;
    out[1] = if mon.is_fainted() { 1.0 } else { 0.0 };
    out[2] = if is_active { 1.0 } else { 0.0 };
    out[3] = if is_ours { 1.0 } else { -1.0 };
    out[4] = if mon.nfe { 1.0 } else { 0.0 };

    // Status one-hot (6)
    if mon.status > 0 && mon.status <= 6 {
        out[4 + mon.status as usize] = 1.0;
    }
    // Stats (normalized for LC Lv. 5: typical range 8..28)
    for i in 0..6 {
        out[11 + i] = (mon.stats[i] as f32) / 30.0;
    }
    // Boosts (5)
    for i in 0..5 {
        out[17 + i] = (mon.boosts[i + 1] as f32) / 6.0;
    }
    // Key LC item indicators (Eviolite, Oran, Berry Juice, Scarf, LO, Sash)
    let item_vis = is_ours || !hidden || mon.item_revealed || (is_active && dex.item_key(mon.item_id) == "airballoon");
    if item_vis {
        let fl = dex.item_flag(mon.item_id);
        out[22] = if (fl & 1) != 0 { 1.0 } else { 0.0 };  // eviolite
        out[23] = if (fl & 2) != 0 { 1.0 } else { 0.0 };  // oranberry
        out[24] = if (fl & 4) != 0 { 1.0 } else { 0.0 };  // berryjuice
        out[25] = if (fl & 8) != 0 { 1.0 } else { 0.0 };  // choicescarf
        out[26] = if (fl & 16) != 0 { 1.0 } else { 0.0 }; // lifeorb
        out[27] = if (fl & 32) != 0 { 1.0 } else { 0.0 }; // focussash
        out[28] = if (fl & 64) != 0 { 1.0 } else { 0.0 }; // choiceband | choicespecs
    }
    // Volatiles
    out[29] = if mon.sub_hp > 0 { 1.0 } else { 0.0 };
    out[30] = if mon.leech_seed { 1.0 } else { 0.0 };
    out[31] = if mon.taunt_turns > 0 { 1.0 } else { 0.0 };
    out[32] = if mon.encore_turns > 0 { 1.0 } else { 0.0 };
    out[33] = if mon.confused_turns > 0 { 1.0 } else { 0.0 };
    out[34] = if mon.first_turn { 1.0 } else { 0.0 };
    out[35] = if mon.choice_lock != 255 { 1.0 } else { 0.0 };
    out[36] = if mon.unburden { 1.0 } else { 0.0 };
    // Types encoded compactly
    if mon.types[0] != 255 { out[37] = (mon.types[0] as f32 + 1.0) / 20.0; }
    if mon.types[1] != 255 { out[38] = (mon.types[1] as f32 + 1.0) / 20.0; }
    out[39] = (mon.status_turns as f32) / 6.0;
    out[40] = if mon.revealed || is_ours || !hidden { 1.0 } else { 0.0 };

    // Categorical token IDs: [species, ability, item, move0, move1, move2]
    ids[0] = if is_ours || !hidden || mon.revealed { mon.species_id as i32 } else { 0 };
    ids[1] = if is_ours || !hidden || mon.ability_revealed { mon.ability_id as i32 } else { 0 };
    ids[2] = if item_vis { mon.item_id as i32 } else { 0 };
    for m in 0..3 {
        ids[3 + m] = if is_ours || !hidden || mon.revealed_moves[m] { mon.moves[m] as i32 } else { 0 };
    }
}

/// Encode Battle from `side`'s perspective into 18 tokens x 64 features + IDs + 48 global features.
/// Tokens 0..6: our 6 mons, 6..12: opp 6 mons, 12..16: our active 4 moves with precomputed damage/KO,
/// Token 16: field summary, Token 17: opponent inferred spread uncertainty ranges (Hog Clanker!).
pub fn encode_observation(
    battle: &Battle,
    side: usize,
    dex: &Dex,
    spread_uncertainty: Option<&[f32]>,
    hidden: bool,
) -> EncodedObs {
    let mut tokens = [0.0f32; N_TOKENS * TOKEN_DIM];
    let mut token_ids = [0i32; N_TOKENS * N_IDS_PER_TOKEN];
    let mut global_feats = [0.0f32; GLOBAL_DIM];

    let opp = 1 - side;
    for i in 0..6 {
        let base = i * TOKEN_DIM;
        let ib = i * N_IDS_PER_TOKEN;
        write_mon_token(
            &mut tokens[base..base + TOKEN_DIM],
            &mut token_ids[ib..ib + N_IDS_PER_TOKEN],
            &battle.sides[side].team[i],
            i == battle.sides[side].active,
            true,
            dex,
            false,
        );
        let obase = (6 + i) * TOKEN_DIM;
        let oib = (6 + i) * N_IDS_PER_TOKEN;
        write_mon_token(
            &mut tokens[obase..obase + TOKEN_DIM],
            &mut token_ids[oib..oib + N_IDS_PER_TOKEN],
            &battle.sides[opp].team[i],
            i == battle.sides[opp].active,
            false,
            dex,
            hidden,
        );
    }

    // Tokens 12..16: our active 4 moves with exact precomputed damage/KO fraction vs opp active
    let my_mon = battle.sides[side].active_mon();
    let opp_mon = battle.sides[opp].active_mon();
    let my_dm = my_mon.to_damage_mon(dex);
    let opp_dm = opp_mon.to_damage_mon(dex);
    let field = battle.damage_field(side, false, false);
    let opp_maxhp = opp_mon.stats[HP].max(1) as f32;
    let opp_curhp = opp_mon.cur_hp as f32;

    for m in 0..4 {
        let base = (12 + m) * TOKEN_DIM;
        let ib = (12 + m) * N_IDS_PER_TOKEN;
        let mid = my_mon.moves[m];
        token_ids[ib] = mid as i32;
        if mid == 0 { continue; }
        let mv = &dex.moves[mid as usize];
        tokens[base] = 1.0;
        tokens[base + 1] = (mv.base_power as f32) / 150.0;
        tokens[base + 2] = if mv.accuracy == 0 { 1.0 } else { (mv.accuracy as f32) / 100.0 };
        tokens[base + 3] = (mv.priority as f32) / 6.0;
        tokens[base + 4] = (my_mon.pp[m] as f32) / (my_mon.max_pp[m].max(1) as f32);
        tokens[base + 5] = match mv.category { Category::Physical => 1.0, Category::Special => 0.5, Category::Status => 0.0 };
        if mv.category != Category::Status && !opp_mon.is_fainted() {
            let rolls = calc_damage_rolls(dex, &my_dm, &opp_dm, mid, &field);
            let min_d = rolls[0] as f32;
            let max_d = rolls[15] as f32;
            let avg_d = rolls.iter().map(|&x| x as f32).sum::<f32>() / 16.0;
            let ko_cnt = rolls.iter().filter(|&&x| x as f32 >= opp_curhp).count() as f32 / 16.0;
            tokens[base + 6] = (min_d / opp_maxhp).min(2.0);
            tokens[base + 7] = (avg_d / opp_maxhp).min(2.0);
            tokens[base + 8] = (max_d / opp_maxhp).min(2.0);
            tokens[base + 9] = ko_cnt;
            tokens[base + 10] = dex.type_eff(mv.move_type, opp_mon.types).min(4.0) / 4.0;
        }
        tokens[base + 11] = if mv.self_switch { 1.0 } else { 0.0 };
        tokens[base + 12] = if mv.drain_den > 0 { 1.0 } else { 0.0 };
        tokens[base + 13] = if mv.recoil_den > 0 { 1.0 } else { 0.0 };
        tokens[base + 14] = if mv.key == "knockoff" { 1.0 } else { 0.0 };
        tokens[base + 15] = if mv.key == "rapidspin" || mv.key == "defog" { 1.0 } else { 0.0 };
        tokens[base + 16] = if mv.key == "pursuit" { 1.0 } else { 0.0 };
        tokens[base + 17] = if mv.key == "fakeout" && my_mon.first_turn { 1.0 } else { 0.0 };
    }

    // Token 17: Opponent inferred spread/item/speed uncertainty vector
    if let Some(unc) = spread_uncertainty {
        let base = 17 * TOKEN_DIM;
        for (i, &v) in unc.iter().take(TOKEN_DIM).enumerate() {
            tokens[base + i] = v;
        }
    }

    // Global features
    let s0 = &battle.sides[side];
    let s1 = &battle.sides[opp];
    global_feats[0] = (battle.gen as f32) / 9.0;
    global_feats[1] = (battle.turn as f32).min(100.0) / 100.0;
    if battle.weather > 0 && battle.weather <= 4 {
        global_feats[1 + battle.weather as usize] = 1.0;
    }
    global_feats[6] = (battle.weather_turns.min(8) as f32) / 8.0;
    if battle.terrain > 0 && battle.terrain <= 4 {
        global_feats[6 + battle.terrain as usize] = 1.0;
    }
    global_feats[11] = (battle.terrain_turns.min(8) as f32) / 8.0;
    global_feats[12] = (battle.trick_room_turns.min(5) as f32) / 5.0;
    global_feats[13] = if s0.stealth_rock { 1.0 } else { 0.0 };
    global_feats[14] = (s0.spikes as f32) / 3.0;
    global_feats[15] = (s0.toxic_spikes as f32) / 2.0;
    global_feats[16] = if s0.sticky_web { 1.0 } else { 0.0 };
    global_feats[17] = (s0.reflect_turns.min(8) as f32) / 8.0;
    global_feats[18] = (s0.light_screen_turns.min(8) as f32) / 8.0;
    global_feats[19] = (s0.aurora_veil_turns.min(8) as f32) / 8.0;
    global_feats[20] = (s0.tailwind_turns.min(4) as f32) / 4.0;
    global_feats[21] = if s1.stealth_rock { 1.0 } else { 0.0 };
    global_feats[22] = (s1.spikes as f32) / 3.0;
    global_feats[23] = (s1.toxic_spikes as f32) / 2.0;
    global_feats[24] = if s1.sticky_web { 1.0 } else { 0.0 };
    global_feats[25] = (s1.reflect_turns.min(8) as f32) / 8.0;
    global_feats[26] = (s1.light_screen_turns.min(8) as f32) / 8.0;
    global_feats[27] = (s1.aurora_veil_turns.min(8) as f32) / 8.0;
    global_feats[28] = (s1.tailwind_turns.min(4) as f32) / 4.0;
    let my_spe = battle.effective_speed(side, dex) as f32;
    let op_spe = battle.effective_speed(opp, dex) as f32;
    global_feats[29] = (my_spe - op_spe).clamp(-20.0, 20.0) / 20.0;
    global_feats[30] = if my_spe > op_spe { 1.0 } else if my_spe < op_spe { -1.0 } else { 0.0 };
    global_feats[31] = (s0.alive_count() as f32) / 6.0;
    global_feats[32] = (s1.alive_count() as f32) / 6.0;
    global_feats[33] = if battle.need_switch[side] { 1.0 } else { 0.0 };
    global_feats[34] = if s0.z_used { 1.0 } else { 0.0 };
    global_feats[35] = if s1.z_used { 1.0 } else { 0.0 };

    // Copy global feats into token 16 as well
    let t16 = 16 * TOKEN_DIM;
    tokens[t16..t16 + GLOBAL_DIM].copy_from_slice(&global_feats);

    let action_mask = battle.legal_action_mask(side, dex);
    EncodedObs {
        tokens,
        token_ids,
        global_feats,
        action_mask,
    }
}

/// Canonical slot order matching `Side::bench_slot_for_action(4..9)`:
/// index 0 = active mon, indices 1..6 = bench mons in ascending team-slot order.
#[inline]
pub fn canonical_slot_order(side: &crate::battle::Side) -> [usize; 6] {
    let mut order = [0usize; 6];
    order[0] = side.active;
    let mut k = 1usize;
    for i in 0..6 {
        if i == side.active {
            continue;
        }
        order[k] = i;
        k += 1;
    }
    order
}

/// V2 observation encoder (ChangClef-inspired):
/// - Tokens 0..6: our [active, bench0..bench4] in canonical switch-action order
/// - Tokens 6..12: opp [active, bench0..bench4] in canonical switch-action order
/// - Tokens 12..16: our active 4 moves with exact damage/KO vs active opp (indices 0..18)
///   AND vs ALL 6 opposing mons (indices 18..42, 4 floats per opp token j, strictly 0 if hidden/fainted)
/// - `pair_feats`: fast O(1) 6x6x4 pairwise matchup tensor for attention bias
pub fn encode_observation_v2(
    battle: &Battle,
    side: usize,
    dex: &Dex,
    spread_uncertainty: Option<&[f32]>,
    hidden: bool,
) -> EncodedObsV2 {
    let mut tokens = [0.0f32; N_TOKENS * TOKEN_DIM];
    let mut token_ids = [0i32; N_TOKENS * N_IDS_PER_TOKEN];
    let mut global_feats = [0.0f32; GLOBAL_DIM];
    let mut pair_feats = [0.0f32; PAIR_LEN];

    let opp = 1 - side;
    let our_order = canonical_slot_order(&battle.sides[side]);
    let opp_order = canonical_slot_order(&battle.sides[opp]);

    for k in 0..6 {
        let base = k * TOKEN_DIM;
        let ib = k * N_IDS_PER_TOKEN;
        write_mon_token(
            &mut tokens[base..base + TOKEN_DIM],
            &mut token_ids[ib..ib + N_IDS_PER_TOKEN],
            &battle.sides[side].team[our_order[k]],
            k == 0,
            true,
            dex,
            false,
        );
        let obase = (6 + k) * TOKEN_DIM;
        let oib = (6 + k) * N_IDS_PER_TOKEN;
        write_mon_token(
            &mut tokens[obase..obase + TOKEN_DIM],
            &mut token_ids[oib..oib + N_IDS_PER_TOKEN],
            &battle.sides[opp].team[opp_order[k]],
            k == 0,
            false,
            dex,
            hidden,
        );
    }

    // Tokens 12..16: active 4 moves vs active opp (0..18) + vs ALL 6 opposing mons (18..42)
    let my_mon = &battle.sides[side].team[our_order[0]];
    let opp_mon = &battle.sides[opp].team[opp_order[0]];
    let my_dm = my_mon.to_damage_mon(dex);
    let opp_dm = opp_mon.to_damage_mon(dex);
    let field = battle.damage_field(side, false, false);
    let opp_maxhp = opp_mon.stats[HP].max(1) as f32;
    let opp_curhp = opp_mon.cur_hp as f32;

    // Precompute DamageMon for visible, non-fainted opposing slots once
    let mut opp_dms: [Option<crate::damage::DamageMon>; 6] = [None, None, None, None, None, None];
    for j in 0..6 {
        let om = &battle.sides[opp].team[opp_order[j]];
        let visible = !hidden || om.revealed;
        if visible && !om.is_fainted() {
            let mut dm = om.to_damage_mon(dex);
            if hidden && j > 0 {
                if !om.item_revealed {
                    dm.item_id = 0;
                }
                if !om.ability_revealed {
                    dm.ability_id = 0;
                }
            }
            opp_dms[j] = Some(dm);
        }
    }

    for m in 0..4 {
        let base = (12 + m) * TOKEN_DIM;
        let ib = (12 + m) * N_IDS_PER_TOKEN;
        let mid = my_mon.moves[m];
        token_ids[ib] = mid as i32;
        if mid == 0 {
            continue;
        }
        let mv = &dex.moves[mid as usize];
        tokens[base] = 1.0;
        tokens[base + 1] = (mv.base_power as f32) / 150.0;
        tokens[base + 2] = if mv.accuracy == 0 { 1.0 } else { (mv.accuracy as f32) / 100.0 };
        tokens[base + 3] = (mv.priority as f32) / 6.0;
        tokens[base + 4] = (my_mon.pp[m] as f32) / (my_mon.max_pp[m].max(1) as f32);
        tokens[base + 5] = match mv.category {
            Category::Physical => 1.0,
            Category::Special => 0.5,
            Category::Status => 0.0,
        };
        if mv.category != Category::Status && !opp_mon.is_fainted() {
            let rolls = calc_damage_rolls(dex, &my_dm, &opp_dm, mid, &field);
            let min_d = rolls[0] as f32;
            let max_d = rolls[15] as f32;
            let avg_d = rolls.iter().map(|&x| x as f32).sum::<f32>() / 16.0;
            let ko_cnt = rolls.iter().filter(|&&x| x as f32 >= opp_curhp).count() as f32 / 16.0;
            tokens[base + 6] = (min_d / opp_maxhp).min(2.0);
            tokens[base + 7] = (avg_d / opp_maxhp).min(2.0);
            tokens[base + 8] = (max_d / opp_maxhp).min(2.0);
            tokens[base + 9] = ko_cnt;
            tokens[base + 10] = dex.type_eff(mv.move_type, opp_mon.types).min(4.0) / 4.0;
        }
        tokens[base + 11] = if mv.self_switch { 1.0 } else { 0.0 };
        tokens[base + 12] = if mv.drain_den > 0 { 1.0 } else { 0.0 };
        tokens[base + 13] = if mv.recoil_den > 0 { 1.0 } else { 0.0 };
        tokens[base + 14] = if mv.key == "knockoff" { 1.0 } else { 0.0 };
        tokens[base + 15] = if mv.key == "rapidspin" || mv.key == "defog" { 1.0 } else { 0.0 };
        tokens[base + 16] = if mv.key == "pursuit" { 1.0 } else { 0.0 };
        tokens[base + 17] = if mv.key == "fakeout" && my_mon.first_turn { 1.0 } else { 0.0 };

        // Active move vs ALL 6 opposing mons (indices 18..42, strictly 0 if hidden or fainted)
        for j in 0..6 {
            let Some(ref odm) = opp_dms[j] else { continue; };
            let om = &battle.sides[opp].team[opp_order[j]];
            let obase = base + 18 + j * 4;
            tokens[obase + 3] = 1.0; // alive & visible
            if mv.category != Category::Status {
                let rolls = calc_damage_rolls(dex, &my_dm, odm, mid, &field);
                let avg_d = rolls.iter().map(|&x| x as f32).sum::<f32>() / 16.0;
                let om_maxhp = om.stats[HP].max(1) as f32;
                let om_curhp = om.cur_hp as f32;
                let ko_cnt = rolls.iter().filter(|&&x| x as f32 >= om_curhp).count() as f32 / 16.0;
                tokens[obase] = (avg_d / om_maxhp).min(2.0);
                tokens[obase + 1] = ko_cnt;
                tokens[obase + 2] = dex.type_eff(mv.move_type, om.types).min(4.0) / 4.0;
            }
        }
    }

    // Fast O(1) 6x6x4 pairwise matchup table
    for i in 0..6 {
        let mi = &battle.sides[side].team[our_order[i]];
        if mi.is_fainted() {
            continue;
        }
        let mut spe_i = mi.stats[SPE] as f32;
        if mi.status == 2 {
            spe_i *= 0.5;
        }
        if (dex.item_flag(mi.item_id) & 8) != 0 {
            spe_i *= 1.5;
        }
        for j in 0..6 {
            let mj = &battle.sides[opp].team[opp_order[j]];
            if mj.is_fainted() || (hidden && !mj.revealed) {
                continue;
            }
            let pbase = (i * 6 + j) * PAIR_DIM;

            // f0: best type effectiveness (our -> opp), f1: analytical STAB/stat-ratio threat
            let mut best_eff = 0.0f32;
            let mut best_threat = 0.0f32;
            for m in 0..4 {
                let mid = mi.moves[m];
                if mid == 0 {
                    continue;
                }
                let mv = &dex.moves[mid as usize];
                if mv.category == Category::Status {
                    continue;
                }
                let eff = dex.type_eff(mv.move_type, mj.types);
                if eff > best_eff {
                    best_eff = eff;
                }
                let stab = if mi.types[0] == mv.move_type || mi.types[1] == mv.move_type { 1.5 } else { 1.0 };
                let (off_s, mut def_s) = if mv.category == Category::Physical {
                    (mi.stats[ATK] as f32, mj.stats[DEF].max(1) as f32)
                } else {
                    (mi.stats[SPA] as f32, mj.stats[SPD].max(1) as f32)
                };
                if (!hidden || mj.item_revealed) && (dex.item_flag(mj.item_id) & 1) != 0 && mj.nfe {
                    def_s *= 1.5;
                }
                let threat = ((mv.base_power as f32) / 120.0) * stab * eff * (off_s / def_s);
                if threat > best_threat {
                    best_threat = threat;
                }
            }
            pair_feats[pbase] = best_eff.min(4.0) / 4.0;
            pair_feats[pbase + 1] = best_threat.clamp(0.0, 2.0) / 2.0;

            // f2: speed differential (apply Scarf only if revealed or unhidden)
            let mut spe_j = mj.stats[SPE] as f32;
            if mj.status == 2 {
                spe_j *= 0.5;
            }
            if (!hidden || mj.item_revealed) && (dex.item_flag(mj.item_id) & 8) != 0 {
                spe_j *= 1.5;
            }
            pair_feats[pbase + 2] = (spe_i - spe_j).clamp(-20.0, 20.0) / 20.0;

            // f3: incoming threat (opp -> our) from revealed non-Status moves or STAB types
            let mut best_in = 0.0f32;
            let mut any_rev_atk = false;
            for m in 0..4 {
                let mid = mj.moves[m];
                if mid == 0 || (hidden && !mj.revealed_moves[m]) {
                    continue;
                }
                let mv = &dex.moves[mid as usize];
                if mv.category == Category::Status {
                    continue;
                }
                any_rev_atk = true;
                let eff = dex.type_eff(mv.move_type, mi.types);
                if eff > best_in {
                    best_in = eff;
                }
            }
            if !any_rev_atk {
                for &t in &mj.types {
                    if t != 255 {
                        let eff = dex.type_eff(t, mi.types);
                        if eff > best_in {
                            best_in = eff;
                        }
                    }
                }
            }
            pair_feats[pbase + 3] = best_in.min(4.0) / 4.0;
        }
    }

    // Token 17: Opponent inferred spread/item/speed uncertainty vector
    if let Some(unc) = spread_uncertainty {
        let base = 17 * TOKEN_DIM;
        for (i, &v) in unc.iter().take(TOKEN_DIM).enumerate() {
            tokens[base + i] = v;
        }
    }

    // Global features (identical to v1)
    let s0 = &battle.sides[side];
    let s1 = &battle.sides[opp];
    global_feats[0] = (battle.gen as f32) / 9.0;
    global_feats[1] = (battle.turn as f32).min(100.0) / 100.0;
    if battle.weather > 0 && battle.weather <= 4 {
        global_feats[1 + battle.weather as usize] = 1.0;
    }
    global_feats[6] = (battle.weather_turns.min(8) as f32) / 8.0;
    if battle.terrain > 0 && battle.terrain <= 4 {
        global_feats[6 + battle.terrain as usize] = 1.0;
    }
    global_feats[11] = (battle.terrain_turns.min(8) as f32) / 8.0;
    global_feats[12] = (battle.trick_room_turns.min(5) as f32) / 5.0;
    global_feats[13] = if s0.stealth_rock { 1.0 } else { 0.0 };
    global_feats[14] = (s0.spikes as f32) / 3.0;
    global_feats[15] = (s0.toxic_spikes as f32) / 2.0;
    global_feats[16] = if s0.sticky_web { 1.0 } else { 0.0 };
    global_feats[17] = (s0.reflect_turns.min(8) as f32) / 8.0;
    global_feats[18] = (s0.light_screen_turns.min(8) as f32) / 8.0;
    global_feats[19] = (s0.aurora_veil_turns.min(8) as f32) / 8.0;
    global_feats[20] = (s0.tailwind_turns.min(4) as f32) / 4.0;
    global_feats[21] = if s1.stealth_rock { 1.0 } else { 0.0 };
    global_feats[22] = (s1.spikes as f32) / 3.0;
    global_feats[23] = (s1.toxic_spikes as f32) / 2.0;
    global_feats[24] = if s1.sticky_web { 1.0 } else { 0.0 };
    global_feats[25] = (s1.reflect_turns.min(8) as f32) / 8.0;
    global_feats[26] = (s1.light_screen_turns.min(8) as f32) / 8.0;
    global_feats[27] = (s1.aurora_veil_turns.min(8) as f32) / 8.0;
    global_feats[28] = (s1.tailwind_turns.min(4) as f32) / 4.0;
    let my_spe = battle.effective_speed(side, dex) as f32;
    let op_spe = battle.effective_speed(opp, dex) as f32;
    global_feats[29] = (my_spe - op_spe).clamp(-20.0, 20.0) / 20.0;
    global_feats[30] = if my_spe > op_spe { 1.0 } else if my_spe < op_spe { -1.0 } else { 0.0 };
    global_feats[31] = (s0.alive_count() as f32) / 6.0;
    global_feats[32] = (s1.alive_count() as f32) / 6.0;
    global_feats[33] = if battle.need_switch[side] { 1.0 } else { 0.0 };
    global_feats[34] = if s0.z_used { 1.0 } else { 0.0 };
    global_feats[35] = if s1.z_used { 1.0 } else { 0.0 };

    let t16 = 16 * TOKEN_DIM;
    tokens[t16..t16 + GLOBAL_DIM].copy_from_slice(&global_feats);

    let action_mask = battle.legal_action_mask(side, dex);
    EncodedObsV2 {
        tokens,
        token_ids,
        global_feats,
        action_mask,
        pair_feats,
    }
}

/// Deterministic neutral Lv. 5 stats (31 IV, 0 EV, neutral nature) for zero-leak hidden opponent encoding.
#[inline]
pub fn neutral_lv5_stats(dex: &Dex, species_id: u16) -> [u16; 6] {
    if let Some(sp) = dex.species.get(species_id as usize) {
        let mut s = [10u16; 6];
        for i in 0..6 {
            s[i] = calc_stat(sp.base_stats[i], 31, 0, 5, 10, i == HP);
        }
        s
    } else {
        [20, 10, 10, 10, 10, 10]
    }
}

/// Public DamageMon view that strips unrevealed item/ability/EV/nature info when `!is_ours && hidden`.
#[inline]
pub fn to_public_damage_mon(mon: &Pokemon, dex: &Dex, hidden: bool, is_ours: bool, is_active: bool) -> DamageMon {
    let mut dm = mon.to_damage_mon(dex);
    if !is_ours && hidden {
        let ns = neutral_lv5_stats(dex, mon.species_id);
        let max_real = mon.stats[HP].max(1) as f32;
        let hp_frac = (mon.cur_hp as f32 / max_real).clamp(0.0, 1.0);
        dm.stats = ns;
        dm.cur_hp = if mon.is_fainted() {
            0
        } else {
            ((hp_frac * ns[HP].max(1) as f32).round() as u16).max(1)
        };
        let item_vis = mon.item_revealed || (is_active && dex.item_key(mon.item_id) == "airballoon");
        if !item_vis {
            dm.item_id = 0;
        }
        if !mon.ability_revealed {
            dm.ability_id = 0;
        }
    }
    dm
}

#[allow(clippy::too_many_arguments)]
fn write_mon_token_v3(
    out: &mut [f32],
    ids: &mut [i32],
    mon: &Pokemon,
    is_active: bool,
    is_ours: bool,
    is_trapped: bool,
    dex: &Dex,
    hidden: bool,
) {
    // STRICT ZERO-LEAK early return for unrevealed opposing Pokemon
    if !is_ours && hidden && !mon.revealed {
        out[0] = if mon.is_fainted() { 0.0 } else { 1.0 };
        out[1] = if mon.is_fainted() { 1.0 } else { 0.0 };
        out[3] = -1.0;
        out[38] = 0.0;
        return;
    }

    let maxhp = mon.stats[HP].max(1) as f32;
    let hp_frac = mon.cur_hp as f32 / maxhp;
    let item_vis = is_ours || !hidden || mon.item_revealed || (is_active && dex.item_key(mon.item_id) == "airballoon");
    let ab_vis = is_ours || !hidden || mon.ability_revealed;

    out[0] = hp_frac;
    out[1] = if mon.is_fainted() { 1.0 } else { 0.0 };
    out[2] = if is_active { 1.0 } else { 0.0 };
    out[3] = if is_ours { 1.0 } else { -1.0 };
    out[4] = if mon.nfe { 1.0 } else { 0.0 };

    // Status one-hot (5..11)
    if mon.status > 0 && mon.status <= 6 {
        out[4 + mon.status as usize] = 1.0;
    }

    // Stats (11..17): exact for ours or unhidden; neutral Lv. 5 stats for hidden opponent (zero EV/nature leak!)
    let shown_stats = if is_ours || !hidden {
        mon.stats
    } else {
        neutral_lv5_stats(dex, mon.species_id)
    };
    for i in 0..6 {
        out[11 + i] = (shown_stats[i] as f32) / 30.0;
    }

    // Boosts (17..22)
    for i in 0..5 {
        out[17 + i] = (mon.boosts[i + 1] as f32) / 6.0;
    }

    // Key LC item flags (22..29), strictly gated by item_vis
    if item_vis {
        let fl = dex.item_flag(mon.item_id);
        out[22] = if (fl & 1) != 0 { 1.0 } else { 0.0 };  // eviolite
        out[23] = if (fl & 2) != 0 { 1.0 } else { 0.0 };  // oranberry
        out[24] = if (fl & 4) != 0 { 1.0 } else { 0.0 };  // berryjuice
        out[25] = if (fl & 8) != 0 { 1.0 } else { 0.0 };  // choicescarf
        out[26] = if (fl & 16) != 0 { 1.0 } else { 0.0 }; // lifeorb
        out[27] = if (fl & 32) != 0 { 1.0 } else { 0.0 }; // focussash
        out[28] = if (fl & 64) != 0 { 1.0 } else { 0.0 }; // choiceband | choicespecs
    }

    // Volatiles (29..37)
    out[29] = if mon.sub_hp > 0 { 1.0 } else { 0.0 };
    out[30] = if mon.leech_seed { 1.0 } else { 0.0 };
    out[31] = if mon.taunt_turns > 0 { 1.0 } else { 0.0 };
    out[32] = if mon.encore_turns > 0 { 1.0 } else { 0.0 };
    out[33] = if mon.confused_turns > 0 { 1.0 } else { 0.0 };
    out[34] = if mon.first_turn { 1.0 } else { 0.0 };
    out[35] = if mon.choice_lock != 255 { 1.0 } else { 0.0 };
    out[36] = if mon.unburden { 1.0 } else { 0.0 };

    // Visibility & status turns (37..41)
    out[37] = (mon.status_turns as f32) / 6.0;
    out[38] = 1.0; // revealed
    out[39] = if item_vis { 1.0 } else { 0.0 };
    out[40] = if ab_vis { 1.0 } else { 0.0 };

    // 18-dim multi-hot types (41..59)
    for &tid in &mon.types {
        if (tid as usize) < 18 {
            out[41 + tid as usize] = 1.0;
        }
    }

    // Per-move PP fraction (ours) or revealed indicator (opp) (59..63)
    for m in 0..4 {
        if is_ours {
            if mon.moves[m] != 0 {
                out[59 + m] = (mon.pp[m] as f32) / (mon.max_pp[m].max(1) as f32);
            }
        } else if mon.moves[m] != 0 && (!hidden || mon.revealed_moves[m]) {
            out[59 + m] = 1.0;
        }
    }

    // Trapped flag (63)
    out[63] = if is_active && is_trapped { 1.0 } else { 0.0 };

    // Categorical IDs (7): [species, ability, item, move0, move1, move2, move3]
    ids[0] = mon.species_id as i32;
    ids[1] = if ab_vis { mon.ability_id as i32 } else { 0 };
    ids[2] = if item_vis { mon.item_id as i32 } else { 0 };
    for m in 0..4 {
        ids[3 + m] = if is_ours || !hidden || mon.revealed_moves[m] {
            mon.moves[m] as i32
        } else {
            0
        };
    }
}

#[allow(clippy::too_many_arguments)]
fn write_move_token_v3(
    tok: &mut [f32],
    ids: &mut [i32],
    mid: u16,
    pp_cur: u8,
    pp_max: u8,
    is_ours_move: bool,
    first_turn: bool,
    hidden: bool,
    att_dm: &DamageMon,
    tgt_dms: &[Option<DamageMon>; 6],
    tgt_max_hps: &[f32; 6],
    tgt_cur_hps: &[f32; 6],
    tgt_types: &[[u8; 2]; 6],
    field: &DamageField,
    dex: &Dex,
) {
    if mid == 0 {
        return;
    }
    let mv = &dex.moves[mid as usize];
    // BUG FIX: put move ID into ids[3] (emb_move slot), NOT ids[0] (emb_species slot)!
    ids[3] = mid as i32;

    tok[0] = 1.0;
    tok[1] = (mv.base_power as f32) / 150.0;
    tok[2] = if mv.accuracy == 0 { 1.0 } else { (mv.accuracy as f32) / 100.0 };
    tok[3] = (mv.priority as f32) / 6.0;
    tok[4] = if is_ours_move || !hidden {
        (pp_cur as f32) / (pp_max.max(1) as f32)
    } else {
        1.0
    };
    tok[5] = match mv.category {
        Category::Physical => 1.0,
        Category::Special => 0.5,
        Category::Status => 0.0,
    };

    // Exact damage/KO/type_eff vs active target (slot 0)
    if mv.category != Category::Status {
        if let Some(ref td0) = tgt_dms[0] {
            let rolls = calc_damage_rolls(dex, att_dm, td0, mid, field);
            let min_d = rolls[0] as f32;
            let max_d = rolls[15] as f32;
            let avg_d = rolls.iter().map(|&x| x as f32).sum::<f32>() / 16.0;
            let ko_cnt = rolls.iter().filter(|&&x| x as f32 >= tgt_cur_hps[0]).count() as f32 / 16.0;
            let mx = tgt_max_hps[0].max(1.0);
            tok[6] = (min_d / mx).min(2.0);
            tok[7] = (avg_d / mx).min(2.0);
            tok[8] = (max_d / mx).min(2.0);
            tok[9] = ko_cnt;
            tok[10] = dex.type_eff(mv.move_type, tgt_types[0]).min(4.0) / 4.0;
        }
    }
    tok[11] = if mv.self_switch { 1.0 } else { 0.0 };
    tok[12] = if mv.drain_den > 0 { 1.0 } else { 0.0 };
    tok[13] = if mv.recoil_den > 0 { 1.0 } else { 0.0 };
    tok[14] = if mv.key == "knockoff" { 1.0 } else { 0.0 };
    tok[15] = if mv.key == "rapidspin" || mv.key == "defog" { 1.0 } else { 0.0 };
    tok[16] = if mv.key == "pursuit" { 1.0 } else { 0.0 };
    tok[17] = if mv.key == "fakeout" && first_turn { 1.0 } else { 0.0 };

    // Damage/KO/type_eff/alive vs ALL 6 target Pokemon (indices 18..42)
    for j in 0..6 {
        let Some(ref tdm) = tgt_dms[j] else { continue; };
        let obase = 18 + j * 4;
        tok[obase + 3] = 1.0; // alive & visible
        if mv.category != Category::Status {
            let rolls = calc_damage_rolls(dex, att_dm, tdm, mid, field);
            let avg_d = rolls.iter().map(|&x| x as f32).sum::<f32>() / 16.0;
            let ko_cnt = rolls.iter().filter(|&&x| x as f32 >= tgt_cur_hps[j]).count() as f32 / 16.0;
            tok[obase] = (avg_d / tgt_max_hps[j].max(1.0)).min(2.0);
            tok[obase + 1] = ko_cnt;
            tok[obase + 2] = dex.type_eff(mv.move_type, tgt_types[j]).min(4.0) / 4.0;
        }
    }

    // 18-dim one-hot move type (42..60)
    if (mv.move_type as usize) < 18 {
        tok[42 + mv.move_type as usize] = 1.0;
    }

    // Semantic status/heal/setup/hazard flags (60..64)
    tok[60] = if mv.status != 0 || mv.sec_status != 0 { 1.0 } else { 0.0 };
    tok[61] = if mv.heal_den > 0 { 1.0 } else { 0.0 };
    tok[62] = if mv.self_boosts.iter().any(|&b| b > 0) { 1.0 } else { 0.0 };
    tok[63] = if mv.side_cond != 0 { 1.0 } else { 0.0 };
}

/// V3 observation encoder (ChangClef-optimal & strictly leak-free):
/// - 22 tokens x 64 floats, 7 IDs/token ([species, ability, item, m0, m1, m2, m3])
/// - Tokens 0..6: our [active, bench0..4] with ALL 4 moves & 18-dim multi-hot types
/// - Tokens 6..12: opp [active, bench0..4], zero-leak for unrevealed mons/items/abilities/EVs
/// - Tokens 12..16: our active 4 moves (ids[3] -> emb_move!) vs ALL 6 opposing mons
/// - Token 16: global feats including opp_type one-hot at [36..40]
/// - Token 17: spread uncertainty vector
/// - Tokens 18..22: opponent revealed active 4 moves vs ALL 6 of our mons (+17 Elo gain!)
/// - `pair_feats`: asymmetric 6x6x8 matchup table (288 floats)
pub fn encode_observation_v3(
    battle: &Battle,
    side: usize,
    dex: &Dex,
    spread_uncertainty: Option<&[f32]>,
    hidden: bool,
    opp_type: u8,
) -> EncodedObsAny {
    let mut tokens = [0.0f32; N_TOKENS_V3 * TOKEN_DIM];
    let mut token_ids = [0i32; N_TOKENS_V3 * N_IDS_PER_TOKEN_V3];
    let mut global_feats = [0.0f32; GLOBAL_DIM];
    let mut pair_feats = [0.0f32; PAIR_LEN_V3];

    let opp = 1 - side;
    let our_order = canonical_slot_order(&battle.sides[side]);
    let opp_order = canonical_slot_order(&battle.sides[opp]);
    let our_trapped = battle.is_trapped(side, dex);
    let opp_trapped = battle.is_trapped(opp, dex);

    for k in 0..6 {
        let base = k * TOKEN_DIM;
        let ib = k * N_IDS_PER_TOKEN_V3;
        write_mon_token_v3(
            &mut tokens[base..base + TOKEN_DIM],
            &mut token_ids[ib..ib + N_IDS_PER_TOKEN_V3],
            &battle.sides[side].team[our_order[k]],
            k == 0,
            true,
            our_trapped,
            dex,
            false,
        );
        let obase = (6 + k) * TOKEN_DIM;
        let oib = (6 + k) * N_IDS_PER_TOKEN_V3;
        write_mon_token_v3(
            &mut tokens[obase..obase + TOKEN_DIM],
            &mut token_ids[oib..oib + N_IDS_PER_TOKEN_V3],
            &battle.sides[opp].team[opp_order[k]],
            k == 0,
            false,
            opp_trapped,
            dex,
            hidden,
        );
    }

    // Precompute leak-free public DamageMon views for both sides
    let my_mon = &battle.sides[side].team[our_order[0]];
    let opp_mon = &battle.sides[opp].team[opp_order[0]];
    let my_dm = to_public_damage_mon(my_mon, dex, hidden, true, true);
    let opp_dm_pub = to_public_damage_mon(opp_mon, dex, hidden, false, true);
    let field_ours = battle.damage_field(side, false, false);
    let field_opp = battle.damage_field(opp, false, false);

    let mut opp_dms: [Option<DamageMon>; 6] = [None, None, None, None, None, None];
    let mut opp_max_hps = [1.0f32; 6];
    let mut opp_cur_hps = [0.0f32; 6];
    let mut opp_types = [[255u8; 2]; 6];
    for j in 0..6 {
        let om = &battle.sides[opp].team[opp_order[j]];
        let visible = !hidden || om.revealed;
        if visible && !om.is_fainted() {
            let dm = to_public_damage_mon(om, dex, hidden, false, j == 0);
            opp_max_hps[j] = dm.stats[HP].max(1) as f32;
            opp_cur_hps[j] = dm.cur_hp as f32;
            opp_types[j] = om.types;
            opp_dms[j] = Some(dm);
        }
    }

    let mut our_dms: [Option<DamageMon>; 6] = [None, None, None, None, None, None];
    let mut our_max_hps = [1.0f32; 6];
    let mut our_cur_hps = [0.0f32; 6];
    let mut our_types = [[255u8; 2]; 6];
    for i in 0..6 {
        let mm = &battle.sides[side].team[our_order[i]];
        if !mm.is_fainted() {
            let dm = to_public_damage_mon(mm, dex, hidden, true, i == 0);
            our_max_hps[i] = dm.stats[HP].max(1) as f32;
            our_cur_hps[i] = dm.cur_hp as f32;
            our_types[i] = mm.types;
            our_dms[i] = Some(dm);
        }
    }

    // Tokens 12..16: our active 4 moves vs ALL 6 opposing mons (leak-free!)
    if !my_mon.is_fainted() {
        for m in 0..4 {
            let base = (12 + m) * TOKEN_DIM;
            let ib = (12 + m) * N_IDS_PER_TOKEN_V3;
            write_move_token_v3(
                &mut tokens[base..base + TOKEN_DIM],
                &mut token_ids[ib..ib + N_IDS_PER_TOKEN_V3],
                my_mon.moves[m],
                my_mon.pp[m],
                my_mon.max_pp[m],
                true,
                my_mon.first_turn,
                hidden,
                &my_dm,
                &opp_dms,
                &opp_max_hps,
                &opp_cur_hps,
                &opp_types,
                &field_ours,
                dex,
            );
        }
    }

    // Tokens 18..22: opponent's revealed active 4 moves vs ALL 6 of our mons (ChangClef +17 Elo!)
    if !opp_mon.is_fainted() && (!hidden || opp_mon.revealed) {
        for m in 0..4 {
            let mid = opp_mon.moves[m];
            if mid == 0 || (hidden && !opp_mon.revealed_moves[m]) {
                continue;
            }
            let base = (18 + m) * TOKEN_DIM;
            let ib = (18 + m) * N_IDS_PER_TOKEN_V3;
            write_move_token_v3(
                &mut tokens[base..base + TOKEN_DIM],
                &mut token_ids[ib..ib + N_IDS_PER_TOKEN_V3],
                mid,
                opp_mon.pp[m],
                opp_mon.max_pp[m],
                false,
                opp_mon.first_turn,
                hidden,
                &opp_dm_pub,
                &our_dms,
                &our_max_hps,
                &our_cur_hps,
                &our_types,
                &field_opp,
                dex,
            );
        }
    }

    // Asymmetric 6x6x8 pairwise matchup table (leak-free!)
    for i in 0..6 {
        let mi = &battle.sides[side].team[our_order[i]];
        if mi.is_fainted() {
            continue;
        }
        let mi_hp_frac = (mi.cur_hp as f32 / mi.stats[HP].max(1) as f32).max(0.05);
        let mut spe_i = mi.stats[SPE] as f32;
        if mi.status == 2 {
            spe_i *= 0.5;
        }
        if (dex.item_flag(mi.item_id) & 8) != 0 {
            spe_i *= 1.5;
        }
        let our_eviolite = (dex.item_flag(mi.item_id) & 1) != 0 && mi.nfe;

        for j in 0..6 {
            let mj = &battle.sides[opp].team[opp_order[j]];
            if mj.is_fainted() || (hidden && !mj.revealed) {
                continue;
            }
            let pbase = (i * 6 + j) * PAIR_DIM_V3;
            let mj_stats = if hidden {
                neutral_lv5_stats(dex, mj.species_id)
            } else {
                mj.stats
            };
            let mj_item_vis = !hidden || mj.item_revealed || (j == 0 && dex.item_key(mj.item_id) == "airballoon");
            let mj_hp_frac = (mj.cur_hp as f32 / mj.stats[HP].max(1) as f32).max(0.05);

            // f0: best type eff (our -> opp), f1: best threat (our -> opp), f2: est KO frac
            let mut best_eff = 0.0f32;
            let mut best_threat = 0.0f32;
            for m in 0..4 {
                let mid = mi.moves[m];
                if mid == 0 {
                    continue;
                }
                let mv = &dex.moves[mid as usize];
                if mv.category == Category::Status {
                    continue;
                }
                let eff = dex.type_eff(mv.move_type, mj.types);
                if eff > best_eff {
                    best_eff = eff;
                }
                let stab = if mi.types[0] == mv.move_type || mi.types[1] == mv.move_type { 1.5 } else { 1.0 };
                let (off_s, mut def_s) = if mv.category == Category::Physical {
                    (mi.stats[ATK] as f32, mj_stats[DEF].max(1) as f32)
                } else {
                    (mi.stats[SPA] as f32, mj_stats[SPD].max(1) as f32)
                };
                if mj_item_vis && (dex.item_flag(mj.item_id) & 1) != 0 && mj.nfe {
                    def_s *= 1.5;
                }
                let threat = ((mv.base_power as f32) / 120.0) * stab * eff * (off_s / def_s);
                if threat > best_threat {
                    best_threat = threat;
                }
            }
            pair_feats[pbase] = best_eff.min(4.0) / 4.0;
            pair_feats[pbase + 1] = best_threat.clamp(0.0, 2.0) / 2.0;
            pair_feats[pbase + 2] = (best_threat / mj_hp_frac).clamp(0.0, 1.0);

            // f3: speed differential (leak-free!)
            let mut spe_j = mj_stats[SPE] as f32;
            if mj.status == 2 {
                spe_j *= 0.5;
            }
            if mj_item_vis && (dex.item_flag(mj.item_id) & 8) != 0 {
                spe_j *= 1.5;
            }
            pair_feats[pbase + 3] = (spe_i - spe_j).clamp(-20.0, 20.0) / 20.0;

            // f4: opp best type eff (opp -> our), f5: opp best incoming threat, f6: opp est KO frac
            let mut best_in_eff = 0.0f32;
            let mut best_in_threat = 0.0f32;
            let mut any_rev_atk = false;
            for m in 0..4 {
                let mid = mj.moves[m];
                if mid == 0 || (hidden && !mj.revealed_moves[m]) {
                    continue;
                }
                let mv = &dex.moves[mid as usize];
                if mv.category == Category::Status {
                    continue;
                }
                any_rev_atk = true;
                let eff = dex.type_eff(mv.move_type, mi.types);
                if eff > best_in_eff {
                    best_in_eff = eff;
                }
                let stab = if mj.types[0] == mv.move_type || mj.types[1] == mv.move_type { 1.5 } else { 1.0 };
                let (off_s, mut def_s) = if mv.category == Category::Physical {
                    (mj_stats[ATK] as f32, mi.stats[DEF].max(1) as f32)
                } else {
                    (mj_stats[SPA] as f32, mi.stats[SPD].max(1) as f32)
                };
                if our_eviolite {
                    def_s *= 1.5;
                }
                let thr = ((mv.base_power as f32) / 120.0) * stab * eff * (off_s / def_s);
                if thr > best_in_threat {
                    best_in_threat = thr;
                }
            }
            if !any_rev_atk {
                let off_est = mj_stats[ATK].max(mj_stats[SPA]) as f32;
                let mut def_est = mi.stats[DEF].min(mi.stats[SPD]).max(1) as f32;
                if our_eviolite {
                    def_est *= 1.5;
                }
                for &t in &mj.types {
                    if t != 255 {
                        let eff = dex.type_eff(t, mi.types);
                        if eff > best_in_eff {
                            best_in_eff = eff;
                        }
                        let thr = (85.0 / 120.0) * 1.5 * eff * (off_est / def_est);
                        if thr > best_in_threat {
                            best_in_threat = thr;
                        }
                    }
                }
            }
            pair_feats[pbase + 4] = best_in_eff.min(4.0) / 4.0;
            pair_feats[pbase + 5] = best_in_threat.clamp(0.0, 2.0) / 2.0;
            pair_feats[pbase + 6] = (best_in_threat / mi_hp_frac).clamp(0.0, 1.0);
            pair_feats[pbase + 7] = 1.0; // alive & visible pair flag
        }
    }

    // Token 17: Opponent inferred spread/item/speed uncertainty vector
    if let Some(unc) = spread_uncertainty {
        let base = 17 * TOKEN_DIM;
        for (i, &v) in unc.iter().take(TOKEN_DIM).enumerate() {
            tokens[base + i] = v;
        }
    }

    // Global features (0..35 identical to v1/v2; 36..40 = opp_type one-hot!)
    let s0 = &battle.sides[side];
    let s1 = &battle.sides[opp];
    global_feats[0] = (battle.gen as f32) / 9.0;
    global_feats[1] = (battle.turn as f32).min(100.0) / 100.0;
    if battle.weather > 0 && battle.weather <= 4 {
        global_feats[1 + battle.weather as usize] = 1.0;
    }
    global_feats[6] = (battle.weather_turns.min(8) as f32) / 8.0;
    if battle.terrain > 0 && battle.terrain <= 4 {
        global_feats[6 + battle.terrain as usize] = 1.0;
    }
    global_feats[11] = (battle.terrain_turns.min(8) as f32) / 8.0;
    global_feats[12] = (battle.trick_room_turns.min(5) as f32) / 5.0;
    global_feats[13] = if s0.stealth_rock { 1.0 } else { 0.0 };
    global_feats[14] = (s0.spikes as f32) / 3.0;
    global_feats[15] = (s0.toxic_spikes as f32) / 2.0;
    global_feats[16] = if s0.sticky_web { 1.0 } else { 0.0 };
    global_feats[17] = (s0.reflect_turns.min(8) as f32) / 8.0;
    global_feats[18] = (s0.light_screen_turns.min(8) as f32) / 8.0;
    global_feats[19] = (s0.aurora_veil_turns.min(8) as f32) / 8.0;
    global_feats[20] = (s0.tailwind_turns.min(4) as f32) / 4.0;
    global_feats[21] = if s1.stealth_rock { 1.0 } else { 0.0 };
    global_feats[22] = (s1.spikes as f32) / 3.0;
    global_feats[23] = (s1.toxic_spikes as f32) / 2.0;
    global_feats[24] = if s1.sticky_web { 1.0 } else { 0.0 };
    global_feats[25] = (s1.reflect_turns.min(8) as f32) / 8.0;
    global_feats[26] = (s1.light_screen_turns.min(8) as f32) / 8.0;
    global_feats[27] = (s1.aurora_veil_turns.min(8) as f32) / 8.0;
    global_feats[28] = (s1.tailwind_turns.min(4) as f32) / 4.0;
    let my_spe = battle.effective_speed(side, dex) as f32;
    let op_spe = if hidden {
        let ns = neutral_lv5_stats(dex, opp_mon.species_id);
        let mut s = ns[SPE] as f32;
        if opp_mon.status == 2 { s *= 0.5; }
        if (opp_mon.item_revealed || dex.item_key(opp_mon.item_id) == "airballoon") && (dex.item_flag(opp_mon.item_id) & 8) != 0 {
            s *= 1.5;
        }
        s
    } else {
        battle.effective_speed(opp, dex) as f32
    };
    global_feats[29] = (my_spe - op_spe).clamp(-20.0, 20.0) / 20.0;
    global_feats[30] = if my_spe > op_spe { 1.0 } else if my_spe < op_spe { -1.0 } else { 0.0 };
    global_feats[31] = (s0.alive_count() as f32) / 6.0;
    global_feats[32] = (s1.alive_count() as f32) / 6.0;
    global_feats[33] = if battle.need_switch[side] { 1.0 } else { 0.0 };
    global_feats[34] = if s0.z_used { 1.0 } else { 0.0 };
    global_feats[35] = if s1.z_used { 1.0 } else { 0.0 };
    // Opponent-type one-hot: 0=self/Nash, 1=past/HoF, 2=human, 3=search/FoulPlay
    if (opp_type as usize) < 4 {
        global_feats[36 + opp_type as usize] = 1.0;
    }

    let t16 = 16 * TOKEN_DIM;
    tokens[t16..t16 + GLOBAL_DIM].copy_from_slice(&global_feats);

    let action_mask = battle.legal_action_mask(side, dex);
    EncodedObsAny {
        tokens,
        token_ids,
        global_feats,
        action_mask,
        pair_feats,
        n_tokens: N_TOKENS_V3,
        n_ids: N_IDS_PER_TOKEN_V3,
        pair_len: PAIR_LEN_V3,
    }
}

/// Dispatch observation encoding by `obs_version` (1 = v1, 2 = v2, 3 = ChangClef v3).
#[inline]
pub fn encode_obs_any(
    battle: &Battle,
    side: usize,
    dex: &Dex,
    spread_uncertainty: Option<&[f32]>,
    hidden: bool,
    obs_version: u8,
    opp_type: u8,
) -> EncodedObsAny {
    if obs_version >= 3 {
        encode_observation_v3(battle, side, dex, spread_uncertainty, hidden, opp_type)
    } else if obs_version == 2 {
        let o = encode_observation_v2(battle, side, dex, spread_uncertainty, hidden);
        let mut tokens = [0.0f32; N_TOKENS_V3 * TOKEN_DIM];
        let mut token_ids = [0i32; N_TOKENS_V3 * N_IDS_PER_TOKEN_V3];
        let mut pair_feats = [0.0f32; PAIR_LEN_V3];
        tokens[..o.tokens.len()].copy_from_slice(&o.tokens);
        token_ids[..o.token_ids.len()].copy_from_slice(&o.token_ids);
        pair_feats[..o.pair_feats.len()].copy_from_slice(&o.pair_feats);
        EncodedObsAny {
            tokens,
            token_ids,
            global_feats: o.global_feats,
            action_mask: o.action_mask,
            pair_feats,
            n_tokens: N_TOKENS,
            n_ids: N_IDS_PER_TOKEN,
            pair_len: PAIR_LEN,
        }
    } else {
        let o = encode_observation(battle, side, dex, spread_uncertainty, hidden);
        let mut tokens = [0.0f32; N_TOKENS_V3 * TOKEN_DIM];
        let mut token_ids = [0i32; N_TOKENS_V3 * N_IDS_PER_TOKEN_V3];
        tokens[..o.tokens.len()].copy_from_slice(&o.tokens);
        token_ids[..o.token_ids.len()].copy_from_slice(&o.token_ids);
        EncodedObsAny {
            tokens,
            token_ids,
            global_feats: o.global_feats,
            action_mask: o.action_mask,
            pair_feats: [0.0f32; PAIR_LEN_V3],
            n_tokens: N_TOKENS,
            n_ids: N_IDS_PER_TOKEN,
            pair_len: 0,
        }
    }
}

/// Fast LC-tuned heuristic position value in [0.0, 1.0] from `side`'s perspective.
pub fn heuristic_value(battle: &Battle, side: usize, dex: &Dex) -> f32 {
    if let Some(w) = battle.winner {
        return if w == 2 { 0.5 } else if w as usize == side { 1.0 } else { 0.0 };
    }
    let opp = 1 - side;
    let score_side = |s_idx: usize| -> f32 {
        let s = &battle.sides[s_idx];
        let mut sc = 0.0f32;
        for (i, p) in s.team.iter().enumerate() {
            if p.is_fainted() { continue; }
            let maxhp = p.stats[HP].max(1) as f32;
            let hp_frac = p.cur_hp as f32 / maxhp;
            // Base alive + HP value
            let mut mval = 1.15 + 0.95 * hp_frac;
            // Valuable LC items still intact
            let it = dex.item_key(p.item_id);
            if it == "eviolite" { mval += 0.16 * hp_frac; }
            else if it == "berryjuice" { mval += 0.22; }
            else if it == "oranberry" { mval += 0.14; }
            else if it == "focussash" && p.cur_hp == p.stats[HP] { mval += 0.15; }
            else if it == "choicescarf" { mval += 0.08; }
            // Status penalties
            match p.status {
                1 => mval -= 0.22, // burn
                2 => mval -= 0.18, // para
                3 => mval -= 0.16, // psn
                4 => mval -= 0.22, // tox
                5 => mval -= 0.35, // sleep
                6 => mval -= 0.45, // freeze
                _ => {}
            }
            // Active boosts
            if i == s.active {
                let atk_b = (p.boosts[ATK] as f32).max(0.0) * 0.16;
                let spa_b = (p.boosts[SPA] as f32).max(0.0) * 0.16;
                let spe_b = (p.boosts[SPE] as f32).max(0.0) * 0.18;
                let def_b = ((p.boosts[DEF] + p.boosts[SPD]) as f32).max(0.0) * 0.08;
                let neg_b = (p.boosts[1..6].iter().filter(|&&b| b < 0).map(|&b| b as f32).sum::<f32>()) * 0.08;
                mval += atk_b + spa_b + spe_b + def_b + neg_b;
                if p.sub_hp > 0 { mval += 0.28; }
                if p.leech_seed { mval -= 0.15; }
            }
            sc += mval;
        }
        // Hazards & screens on our side are penalties / bonuses
        if s.stealth_rock { sc -= 0.30; }
        sc -= s.spikes as f32 * 0.16;
        sc -= s.toxic_spikes as f32 * 0.10;
        if s.sticky_web { sc -= 0.20; }
        if s.reflect_turns > 0 { sc += 0.14; }
        if s.light_screen_turns > 0 { sc += 0.14; }
        if s.aurora_veil_turns > 0 { sc += 0.25; }
        if s.tailwind_turns > 0 { sc += 0.18; }
        sc
    };

    let mut diff = score_side(side) - score_side(opp);

    // Active matchup term: immediate speed + KO threat
    let my_m = battle.sides[side].active_mon();
    let op_m = battle.sides[opp].active_mon();
    if !my_m.is_fainted() && !op_m.is_fainted() {
        let my_dm = my_m.to_damage_mon(dex);
        let op_dm = op_m.to_damage_mon(dex);
        let f0 = battle.damage_field(side, false, false);
        let f1 = battle.damage_field(opp, false, false);
        let mut best_my = 0.0f32;
        for m in 0..4 {
            let mid = my_m.moves[m];
            if mid == 0 || my_m.pp[m] == 0 { continue; }
            let r = calc_damage_rolls(dex, &my_dm, &op_dm, mid, &f0);
            let frac = (r.iter().map(|&x| x as f32).sum::<f32>() / 16.0) / op_m.cur_hp.max(1) as f32;
            if frac > best_my { best_my = frac; }
        }
        let mut best_op = 0.0f32;
        for m in 0..4 {
            let mid = op_m.moves[m];
            if mid == 0 || op_m.pp[m] == 0 { continue; }
            let r = calc_damage_rolls(dex, &op_dm, &my_dm, mid, &f1);
            let frac = (r.iter().map(|&x| x as f32).sum::<f32>() / 16.0) / my_m.cur_hp.max(1) as f32;
            if frac > best_op { best_op = frac; }
        }
        let faster = battle.effective_speed(side, dex) > battle.effective_speed(opp, dex);
        diff += (best_my.min(1.2) - best_op.min(1.2)) * 0.25;
        if faster && best_my >= 1.0 { diff += 0.30; }
        if !faster && best_op >= 1.0 { diff -= 0.30; }
    }

    // Sigmoid mapping to win probability in (0, 1)
    1.0 / (1.0 + (-diff * 0.65).exp())
}

/// Fast LC-tuned heuristic action distribution over N_ACTIONS (sum = 1.0).
pub fn heuristic_policy(battle: &Battle, side: usize, dex: &Dex) -> [f32; N_ACTIONS] {
    let mask = battle.legal_action_mask(side, dex);
    let mut scores = [-1e9f32; N_ACTIONS];
    let opp = 1 - side;
    let my_m = battle.sides[side].active_mon();
    let op_m = battle.sides[opp].active_mon();
    let my_dm = my_m.to_damage_mon(dex);
    let op_dm = op_m.to_damage_mon(dex);
    let field = battle.damage_field(side, false, false);
    let op_cur = op_m.cur_hp.max(1) as f32;
    let op_max = op_m.stats[HP].max(1) as f32;

    for a in 0..N_ACTIONS {
        if !mask[a] { continue; }
        if a < 4 || (9..13).contains(&a) {
            let use_z = a >= 9;
            let slot = if use_z { a - 9 } else { a };
            let mid = my_m.moves[slot];
            if mid == 0 { scores[a] = 0.0; continue; }
            let mv = &dex.moves[mid as usize];
            if mv.category == Category::Status {
                let mut s = 0.35;
                if mv.key == "stealthrock" && !battle.sides[opp].stealth_rock { s = 0.95; }
                else if mv.key == "spikes" && battle.sides[opp].spikes < 2 { s = 0.7; }
                else if mv.key == "stickyweb" && !battle.sides[opp].sticky_web { s = 0.85; }
                else if mv.heal_den > 0 && my_m.cur_hp * 2 <= my_m.stats[HP] { s = 0.9; }
                else if mv.key == "swordsdance" || mv.key == "dragondance" || mv.key == "nastyplot" || mv.key == "shellsmash" {
                    s = if my_m.cur_hp * 3 >= my_m.stats[HP] * 2 { 0.85 } else { 0.2 };
                } else if mv.status != 0 && op_m.status == 0 { s = 0.65; }
                else if mv.key == "defog" && (battle.sides[side].stealth_rock || battle.sides[side].spikes > 0) { s = 0.8; }
                scores[a] = s;
            } else {
                let mut zf = field;
                zf.use_z = use_z;
                let rolls = calc_damage_rolls(dex, &my_dm, &op_dm, mid, &zf);
                let avg = rolls.iter().map(|&x| x as f32).sum::<f32>() / 16.0;
                let ko = rolls.iter().filter(|&&x| x as f32 >= op_cur).count() as f32 / 16.0;
                let acc = if mv.accuracy == 0 || use_z { 1.0 } else { mv.accuracy as f32 / 100.0 };
                let mut s = (avg / op_max) * acc * 1.4 + ko * 1.2;
                if mv.key == "fakeout" && my_m.first_turn && op_m.item_id != 0 { s += 0.9; }
                if mv.key == "knockoff" && op_m.item_id != 0 { s += 0.45; }
                if mv.self_switch { s += 0.25; }
                if mv.priority > 0 && ko > 0.2 { s += 0.8; }
                if mv.key == "rapidspin" && battle.sides[side].stealth_rock { s += 0.65; }
                scores[a] = s;
            }
        } else if (4..9).contains(&a) {
            if let Some(slot) = battle.sides[side].bench_slot_for_action(a) {
                let bm = &battle.sides[side].team[slot];
                let bdm = bm.to_damage_mon(dex);
                let f_op = battle.damage_field(opp, false, false);
                let mut max_taken = 0.0f32;
                for m in 0..4 {
                    let mid = op_m.moves[m];
                    if mid == 0 { continue; }
                    let r = calc_damage_rolls(dex, &op_dm, &bdm, mid, &f_op);
                    let frac = (r[15] as f32) / bm.stats[HP].max(1) as f32;
                    if frac > max_taken { max_taken = frac; }
                }
                scores[a] = (1.0 - max_taken.min(1.5)) * 0.65 + (bm.cur_hp as f32 / bm.stats[HP].max(1) as f32) * 0.25;
            }
        } else {
            scores[a] = 0.0;
        }
    }

    // Softmax over legal actions
    let max_s = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut probs = [0.0f32; N_ACTIONS];
    let mut sum = 0.0f32;
    for a in 0..N_ACTIONS {
        if mask[a] {
            let e = ((scores[a] - max_s) * 2.5).exp();
            probs[a] = e;
            sum += e;
        }
    }
    if sum > 0.0 {
        for p in &mut probs { *p /= sum; }
    }
    probs
}
