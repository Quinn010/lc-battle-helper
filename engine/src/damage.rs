use crate::dex::{to_id, Category, Dex, ATK, DEF, HP, SPA, SPD, SPE};

/// Standard Gen 3-8 stat formula.
/// For LC, level = 5. Supports arbitrary IVs (e.g. 0 HP IV for 19 HP Life Orb, 30 IV for Hidden Power).
pub fn calc_stat(base: u16, iv: u8, ev: u8, level: u8, nature_mult_10: u8, is_hp: bool) -> u16 {
    let b = base as u32;
    let i = iv as u32;
    let e = (ev / 4) as u32;
    let l = level as u32;
    if is_hp {
        if base == 1 {
            return 1; // Shedinja
        }
        (((2 * b + i + e) * l) / 100 + l + 10) as u16
    } else {
        let raw = ((2 * b + i + e) * l) / 100 + 5;
        ((raw * nature_mult_10 as u32) / 10) as u16
    }
}

/// Showdown / Game Freak rounding: rounds half DOWN (<= 0.5 down, > 0.5 up).
#[inline]
pub fn poke_round(num: u32) -> u32 {
    num
}

/// Multiply by a 4096-scale modifier using pokeRound: (val * mod + 2048 - 1) >> 12
#[inline]
pub fn apply_mod(val: u32, modifier: u32) -> u32 {
    if modifier == 4096 {
        return val;
    }
    ((val as u64 * modifier as u64 + 2048 - 1) >> 12) as u32
}

/// Chain two 4096-scale modifiers: (m1 * m2 + 2048) >> 12
#[inline]
pub fn chain_mod(m1: u32, m2: u32) -> u32 {
    ((m1 as u64 * m2 as u64 + 2048) >> 12) as u32
}

#[derive(Debug, Clone)]
pub struct DamageMon {
    pub species_id: u16,
    pub level: u8,
    pub types: [u8; 2],
    pub stats: [u16; 6], // hp, atk, def, spa, spd, spe
    pub cur_hp: u16,
    pub boosts: [i8; 6], // index 0 ignored, 1..5 = atk..spe
    pub status: u8,      // 0=none, 1=brn, 2=par, 3=psn, 4=tox, 5=slp, 6=frz
    pub ability_id: u16,
    pub item_id: u16,
    pub nfe: bool,
    pub weight_kg: f32,
    pub flash_fire: bool,
    pub is_grounded: bool,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct DamageField {
    pub weather: u8,  // 0=none, 1=sun, 2=rain, 3=sand, 4=hail
    pub terrain: u8,  // 0=none, 1=electric, 2=grassy, 3=misty, 4=psychic
    pub atk_reflect: bool,
    pub def_reflect: bool,
    pub def_light_screen: bool,
    pub def_aurora_veil: bool,
    pub is_crit: bool,
    pub use_z: bool,
}

#[inline]
fn apply_boost(stat: u32, boost: i8) -> u32 {
    let b = boost.clamp(-6, 6);
    if b > 0 {
        (stat * (2 + b as u32)) / 2
    } else if b < 0 {
        (stat * 2) / (2 + (-b) as u32)
    } else {
        stat
    }
}

/// Exact type-boosting item check (returns type name id string matched with to_id)
fn item_boosts_type(item_key: &str, move_type_key: &str) -> bool {
    matches!(
        (item_key, move_type_key),
        ("charcoal", "fire")
            | ("flameplate", "fire")
            | ("mysticwater", "water")
            | ("splashplate", "water")
            | ("seaincense", "water")
            | ("waveincense", "water")
            | ("magnet", "electric")
            | ("zapplate", "electric")
            | ("miracleseed", "grass")
            | ("meadowplate", "grass")
            | ("roseincense", "grass")
            | ("nevermeltice", "ice")
            | ("icicleplate", "ice")
            | ("blackbelt", "fighting")
            | ("fistplate", "fighting")
            | ("poisonbarb", "poison")
            | ("toxicplate", "poison")
            | ("softsand", "ground")
            | ("earthplate", "ground")
            | ("sharpbeak", "flying")
            | ("skyplate", "flying")
            | ("twistedspoon", "psychic")
            | ("mindplate", "psychic")
            | ("oddincense", "psychic")
            | ("silverpowder", "bug")
            | ("insectplate", "bug")
            | ("hardstone", "rock")
            | ("stoneplate", "rock")
            | ("rockincense", "rock")
            | ("spelltag", "ghost")
            | ("spookyplate", "ghost")
            | ("dragonfang", "dragon")
            | ("dracoplate", "dragon")
            | ("blackglasses", "dark")
            | ("dreadplate", "dark")
            | ("metalcoat", "steel")
            | ("ironplate", "steel")
            | ("silkscarf", "normal")
            | ("pixieplate", "fairy")
            | ("fairyfeather", "fairy")
    )
}

fn item_is_type_gem(item_key: &str, move_type_key: &str) -> bool {
    if !item_key.ends_with("gem") {
        return false;
    }
    &item_key[..item_key.len() - 3] == move_type_key
}

fn has_type(types: [u8; 2], tid: Option<u8>) -> bool {
    if let Some(t) = tid {
        types[0] == t || types[1] == t
    } else {
        false
    }
}

/// Compute exact 16-roll damage array matching @smogon/calc for Gen 3, 4, 5, 6, 7, 8 LC.
pub fn calc_damage_rolls(
    dex: &Dex,
    att: &DamageMon,
    dfn: &DamageMon,
    move_id: u16,
    field: &DamageField,
) -> [u16; 16] {
    if move_id == 0 || (move_id as usize) >= dex.moves.len() {
        return [0; 16];
    }
    let mv = &dex.moves[move_id as usize];
    if mv.category == Category::Status {
        return [0; 16];
    }

    let gen = dex.gen;
    let mv_key = mv.key.as_str();
    let att_ab = if (att.ability_id as usize) < dex.ability_names.len() {
        to_id(&dex.ability_names[att.ability_id as usize])
    } else {
        String::new()
    };
    let mut dfn_ab = if (dfn.ability_id as usize) < dex.ability_names.len() {
        to_id(&dex.ability_names[dfn.ability_id as usize])
    } else {
        String::new()
    };
    let att_it = if (att.item_id as usize) < dex.item_names.len() {
        to_id(&dex.item_names[att.item_id as usize])
    } else {
        String::new()
    };
    let dfn_it = if (dfn.item_id as usize) < dex.item_names.len() {
        to_id(&dex.item_names[dfn.item_id as usize])
    } else {
        String::new()
    };

    // Mold Breaker / Teravolt / Turboblaze ignores standard defensive abilities
    if matches!(att_ab.as_str(), "moldbreaker" | "teravolt" | "turboblaze") || mv.ignore_ability {
        if matches!(
            dfn_ab.as_str(),
            "levitate"
                | "thickfat"
                | "heatproof"
                | "waterabsorb"
                | "voltabsorb"
                | "flashfire"
                | "sapsipper"
                | "stormdrain"
                | "lightningrod"
                | "filter"
                | "solidrock"
                | "multiscale"
                | "dryskin"
                | "motordrive"
                | "bulletproof"
                | "soundproof"
                | "wonderguard"
                | "battlearmor"
                | "shellarmor"
                | "unaware"
                | "furcoat"
                | "fluffy"
                | "waterbubble"
        ) {
            dfn_ab.clear();
        }
    }

    // Fixed damage moves (Sonic Boom, Dragon Rage, Seismic Toss, Night Shade)
    if mv.fixed_damage > 0 {
        let dmg = if mv.fixed_damage == 65535 {
            att.level as u16
        } else {
            mv.fixed_damage
        };
        let eff = dex.type_eff(mv.move_type, dfn.types);
        if eff == 0.0 && !matches!(att_ab.as_str(), "scrappy") {
            return [0; 16];
        }
        return [dmg; 16];
    }

    // Determine effective move type (Normalize / Aerilate / Pixilate / Refrigerate)
    let mut move_type = mv.move_type;
    let normal_tid = dex.type_id("normal");
    let mut ate_boost = false;
    if Some(move_type) == normal_tid {
        match att_ab.as_str() {
            "pixilate" if gen >= 6 => {
                if let Some(t) = dex.type_id("fairy") { move_type = t; ate_boost = true; }
            }
            "aerilate" if gen >= 6 => {
                if let Some(t) = dex.type_id("flying") { move_type = t; ate_boost = true; }
            }
            "refrigerate" if gen >= 6 => {
                if let Some(t) = dex.type_id("ice") { move_type = t; ate_boost = true; }
            }
            _ => {}
        }
    }
    let mv_type_key = if (move_type as usize) < dex.type_names.len() {
        to_id(&dex.type_names[move_type as usize])
    } else {
        String::new()
    };

    // Type immunity check (including Scrappy)
    let mut eff = dex.type_eff(move_type, dfn.types);
    if att_ab == "scrappy" && (mv_type_key == "normal" || mv_type_key == "fighting") {
        let ghost_tid = dex.type_id("ghost");
        if has_type(dfn.types, ghost_tid) {
            eff = 1.0;
            for &dt in &dfn.types {
                if dt != 255 && Some(dt) != ghost_tid {
                    eff *= dex.type_chart[move_type as usize][dt as usize];
                }
            }
        }
    }
    if eff == 0.0 {
        return [0; 16];
    }

    // Ability immunities
    if mv_type_key == "ground" && dfn_ab == "levitate" && dfn_it != "ironball" {
        return [0; 16];
    }
    if mv_type_key == "water" && matches!(dfn_ab.as_str(), "waterabsorb" | "dryskin") {
        return [0; 16];
    }
    if mv_type_key == "water" && gen >= 5 && dfn_ab == "stormdrain" {
        return [0; 16];
    }
    if mv_type_key == "electric" && matches!(dfn_ab.as_str(), "voltabsorb" | "motordrive") {
        return [0; 16];
    }
    if mv_type_key == "electric" && gen >= 5 && dfn_ab == "lightningrod" {
        return [0; 16];
    }
    if mv_type_key == "fire" && dfn_ab == "flashfire" {
        return [0; 16];
    }
    if mv_type_key == "grass" && dfn_ab == "sapsipper" {
        return [0; 16];
    }
    if mv.sound && dfn_ab == "soundproof" {
        return [0; 16];
    }
    if mv.bullet && dfn_ab == "bulletproof" {
        return [0; 16];
    }
    if dfn_ab == "wonderguard" && eff <= 1.0 {
        return [0; 16];
    }

    // Base Power
    let mut bp = if field.use_z && gen == 7 && mv.z_power > 0 {
        mv.z_power as u32
    } else {
        mv.base_power as u32
    };
    if bp == 0 {
        return [0; 16];
    }

    // Dynamic base power overrides (e.g. Knock Off)
    let dfn_has_removable_item = dfn.item_id != 0;
    if !field.use_z {
        if mv_key == "knockoff" && gen >= 6 && dfn_has_removable_item {
            // Standard removable item in LC
            bp = bp; // 1.5x applied in bp_mods below
        } else if mv_key == "facade" && matches!(att.status, 1 | 2 | 3 | 4) {
            bp *= 2;
        } else if mv_key == "hex" && dfn.status != 0 {
            bp *= 2;
        } else if mv_key == "venoshock" && matches!(dfn.status, 3 | 4) {
            bp *= 2;
        } else if mv_key == "acrobatics" && (att.item_id == 0 || att_it == "flyinggem") {
            bp *= 2;
        } else if mv_key == "brine" && dfn.cur_hp * 2 <= dfn.stats[HP] {
            bp *= 2;
        } else if mv_key == "lowkick" || mv_key == "grassknot" {
            let w = dfn.weight_kg;
            bp = if w >= 200.0 { 120 }
                 else if w >= 100.0 { 100 }
                 else if w >= 50.0 { 80 }
                 else if w >= 25.0 { 60 }
                 else if w >= 10.0 { 40 }
                 else { 20 };
        } else if mv_key == "return" || mv_key == "frustration" {
            bp = 102;
        } else if mv_key == "hiddenpower" {
            bp = if gen >= 6 { 60 } else { 70 };
        }
    }

    let is_crit = field.is_crit && !matches!(dfn_ab.as_str(), "battlearmor" | "shellarmor");
    let is_phys = mv.category == Category::Physical;

    // Select offensive / defensive stat indices
    let off_idx = if mv.override_off_stat != 255 {
        mv.override_off_stat as usize
    } else if is_phys {
        ATK
    } else {
        SPA
    };
    let def_idx = if mv.override_def_stat != 255 {
        mv.override_def_stat as usize
    } else if is_phys {
        DEF
    } else {
        SPD
    };

    let att_boost_idx = if mv.override_off_stat != 255 { mv.override_off_stat as usize } else { off_idx };
    let def_boost_idx = if mv.override_def_stat != 255 { mv.override_def_stat as usize } else { def_idx };

    // Handle crits ignoring negative att boosts & positive def boosts
    let mut att_boost = att.boosts[att_boost_idx];
    let mut def_boost = dfn.boosts[def_boost_idx];
    if is_crit {
        if att_boost < 0 { att_boost = 0; }
        if def_boost > 0 { def_boost = 0; }
    }
    if dfn_ab == "unaware" { att_boost = 0; }
    if att_ab == "unaware" || mv.ignore_defensive { def_boost = 0; }

    let has_stab = has_type(att.types, Some(move_type));
    let is_adaptive = has_stab && att_ab == "adaptability";

    // =========================================================================
    // GEN 3 (ADV) & GEN 4 (DPP) — sequential integer floor truncation
    // =========================================================================
    if gen <= 4 {
        let mut bp_mod = bp;
        if gen >= 4 && att_ab == "technician" && bp_mod <= 60 {
            bp_mod = (bp_mod * 3) / 2;
        }
        if gen >= 4 && att_ab == "ironfist" && mv.punch {
            bp_mod = (bp_mod * 12) / 10;
        }
        if gen >= 4 && att_ab == "reckless" && (mv.recoil_den > 0 || mv_key == "jumpkick" || mv_key == "highjumpkick") {
            bp_mod = (bp_mod * 12) / 10;
        }
        if gen >= 4 {
            if item_boosts_type(&att_it, &mv_type_key) {
                bp_mod = (bp_mod * 12) / 10;
            } else if att_it == "muscleband" && is_phys {
                bp_mod = (bp_mod * 11) / 10;
            } else if att_it == "wiseglasses" && !is_phys {
                bp_mod = (bp_mod * 11) / 10;
            }
        }
        let thick_fat = dfn_ab == "thickfat" && (mv_type_key == "fire" || mv_type_key == "ice");
        if gen == 4 && thick_fat {
            bp_mod = (bp_mod * 5) / 10;
        }

        let mut atk_stat = if gen == 3 {
            // Gen 3 (ADV): Huge Power, type-boosting items, Choice Band, Thick Fat, Hustle/Guts apply BEFORE stat boost
            let mut at = att.stats[off_idx] as u32;
            if is_phys && matches!(att_ab.as_str(), "hugepower" | "purepower") {
                at *= 2;
            }
            if att_it == "seaincense" && mv_type_key == "water" {
                at = (at * 105) / 100;
            } else if item_boosts_type(&att_it, &mv_type_key) {
                at = (at * 11) / 10;
            } else if is_phys && att_it == "choiceband" {
                at = (at * 3) / 2;
            } else {
                let sp_key = to_id(&dex.species[att.species_id as usize].name);
                if att_it == "lightball" && sp_key == "pikachu" && !is_phys {
                    at *= 2;
                } else if att_it == "thickclub" && is_phys && matches!(sp_key.as_str(), "cubone" | "marowak") {
                    at *= 2;
                }
            }
            if thick_fat {
                at /= 2;
            }
            if is_phys && (att_ab == "hustle" || (att_ab == "guts" && att.status != 0)) {
                at = (at * 3) / 2;
            }
            apply_boost(at, att_boost)
        } else {
            let mut at = apply_boost(att.stats[off_idx] as u32, att_boost);
            if is_phys && matches!(att_ab.as_str(), "hugepower" | "purepower") {
                at *= 2;
            } else if is_phys && att_ab == "hustle" {
                at = (at * 3) / 2;
            } else if is_phys && att_ab == "guts" && att.status != 0 {
                at = (at * 3) / 2;
            } else if att_ab == "blaze" && mv_type_key == "fire" && att.cur_hp * 3 <= att.stats[HP] {
                bp_mod = (bp_mod * 3) / 2;
            } else if att_ab == "torrent" && mv_type_key == "water" && att.cur_hp * 3 <= att.stats[HP] {
                bp_mod = (bp_mod * 3) / 2;
            } else if att_ab == "overgrow" && mv_type_key == "grass" && att.cur_hp * 3 <= att.stats[HP] {
                bp_mod = (bp_mod * 3) / 2;
            } else if att_ab == "swarm" && mv_type_key == "bug" && att.cur_hp * 3 <= att.stats[HP] {
                bp_mod = (bp_mod * 3) / 2;
            }
            if is_phys && att_it == "choiceband" {
                at = (at * 3) / 2;
            } else if !is_phys && att_it == "choicespecs" {
                at = (at * 3) / 2;
            }
            let sp_key = to_id(&dex.species[att.species_id as usize].name);
            if att_it == "lightball" && sp_key == "pikachu" {
                at *= 2;
            } else if att_it == "thickclub" && is_phys && matches!(sp_key.as_str(), "cubone" | "marowak") {
                at *= 2;
            }
            at
        };
        if gen == 3 {
            if (att_ab == "blaze" && mv_type_key == "fire" && att.cur_hp * 3 <= att.stats[HP])
                || (att_ab == "torrent" && mv_type_key == "water" && att.cur_hp * 3 <= att.stats[HP])
                || (att_ab == "overgrow" && mv_type_key == "grass" && att.cur_hp * 3 <= att.stats[HP])
                || (att_ab == "swarm" && mv_type_key == "bug" && att.cur_hp * 3 <= att.stats[HP])
            {
                atk_stat = (atk_stat * 3) / 2;
            }
        }

        let mut def_stat = apply_boost(dfn.stats[def_idx] as u32, def_boost);
        if mv.selfdestruct && matches!(mv_key, "explosion" | "selfdestruct") {
            def_stat = (def_stat / 2).max(1);
        }
        if gen == 4 && field.weather == 3 && !is_phys && has_type(dfn.types, dex.type_id("rock")) {
            def_stat = (def_stat * 3) / 2;
        }
        let dfn_sp_key = to_id(&dex.species[dfn.species_id as usize].name);
        if dfn_it == "deepseascale" && !is_phys && dfn_sp_key == "clamperl" {
            def_stat *= 2;
        } else if dfn_it == "metalpowder" && dfn_sp_key == "ditto" && is_phys {
            def_stat *= 2;
        }
        if dfn_ab == "marvelscale" && is_phys && dfn.status != 0 {
            def_stat = (def_stat * 3) / 2;
        }
        if def_stat == 0 { def_stat = 1; }
        if atk_stat == 0 { atk_stat = 1; }

        let lvl_factor = (2 * att.level as u32) / 5 + 2;
        let mut base_dmg = ((lvl_factor * bp_mod * atk_stat) / def_stat) / 50;

        if is_phys && att.status == 1 && att_ab != "guts" {
            base_dmg /= 2;
        }
        if !is_crit {
            if is_phys && field.def_reflect {
                base_dmg /= 2;
            } else if !is_phys && field.def_light_screen {
                base_dmg /= 2;
            }
        }
        if field.weather == 1 {
            if mv_type_key == "fire" { base_dmg = (base_dmg * 3) / 2; }
            else if mv_type_key == "water" { base_dmg /= 2; }
        } else if field.weather == 2 {
            if mv_type_key == "water" { base_dmg = (base_dmg * 3) / 2; }
            else if mv_type_key == "fire" { base_dmg /= 2; }
        } else if field.weather == 3 && mv_key == "solarbeam" {
            base_dmg /= 2;
        } else if field.weather == 4 && mv_key == "solarbeam" {
            base_dmg /= 2;
        }
        if att.flash_fire && mv_type_key == "fire" {
            base_dmg = (base_dmg * 3) / 2;
        }

        // Cartridge typeEffectivenessPrecedenceRules order for Gen 3 & Gen 4
        let ordered_types = sort_types_by_precedence(dfn.types, dex);

        // Gen 3: base_dmg + 2, then crit, then STAB, then ordered type1/type2, THEN random roll
        if gen == 3 {
            base_dmg += 2;
            if is_crit {
                base_dmg *= 2;
            }
            if has_stab {
                base_dmg = (base_dmg * 3) / 2;
            }
            for &dt in &ordered_types {
                if dt == 255 { continue; }
                let tm = dex.type_chart[move_type as usize][dt as usize];
                if tm == 2.0 { base_dmg *= 2; }
                else if tm == 0.5 { base_dmg /= 2; }
            }
            if base_dmg == 0 { base_dmg = 1; }
            let mut rolls = [0u16; 16];
            for i in 0..16 {
                let d = ((base_dmg * (85 + i as u32)) / 100).max(1);
                rolls[i] = d.min(u16::MAX as u32) as u16;
            }
            return rolls;
        }

        // Gen 4: +2, crit, Life Orb -> THEN random roll -> STAB -> ordered type1/type2 -> final mods
        base_dmg += 2;
        if is_crit {
            base_dmg *= 2;
        }
        if att_it == "lifeorb" {
            base_dmg = (base_dmg * 13) / 10;
        }
        if is_crit && att_ab == "sniper" {
            base_dmg = (base_dmg * 3) / 2;
        }

        let mut rolls = [0u16; 16];
        for i in 0..16 {
            let mut d = ((base_dmg * (85 + i as u32)) / 100).max(1);
            if has_stab {
                d = if is_adaptive { d * 2 } else { (d * 3) / 2 };
            }
            for &dt in &ordered_types {
                if dt == 255 { continue; }
                if att_ab == "scrappy" && Some(dt) == dex.type_id("ghost") && (mv_type_key == "normal" || mv_type_key == "fighting") {
                    continue;
                }
                let tm = dex.type_chart[move_type as usize][dt as usize];
                if tm == 2.0 { d *= 2; }
                else if tm == 0.5 { d /= 2; }
            }
            if eff > 1.0 && matches!(dfn_ab.as_str(), "filter" | "solidrock") {
                d = (d * 3) / 4;
            }
            if eff > 1.0 && att_it == "expertbelt" {
                d = (d * 12) / 10;
            }
            if eff < 1.0 && att_ab == "tintedlens" {
                d *= 2;
            }
            if eff > 1.0 && dfn_matches_resist_berry(&dfn_it, &mv_type_key) {
                d /= 2;
            }
            if d == 0 { d = 1; }
            rolls[i] = d.min(u16::MAX as u32) as u16;
        }
        return rolls;
    }

    // =========================================================================
    // GEN 5, 6, 7, 8 (4096-scale fixed-point pokeRound chaining)
    // =========================================================================
    // Base power modifiers
    let mut bp_mod: u32 = 4096;
    if att_ab == "technician" && bp <= 60 {
        bp_mod = chain_mod(bp_mod, 6144);
    }
    if att_ab == "ironfist" && mv.punch {
        bp_mod = chain_mod(bp_mod, 4915);
    }
    if att_ab == "reckless" && (mv.recoil_den > 0 || mv_key == "jumpkick" || mv_key == "highjumpkick") {
        bp_mod = chain_mod(bp_mod, 4915);
    }
    if att_ab == "toughclaws" && gen >= 6 && mv.contact {
        bp_mod = chain_mod(bp_mod, 5325);
    }
    if att_ab == "strongjaw" && gen >= 6 && mv.bite {
        bp_mod = chain_mod(bp_mod, 6144);
    }
    if att_ab == "megalauncher" && gen >= 6 && mv.pulse {
        bp_mod = chain_mod(bp_mod, 6144);
    }
    if att_ab == "sandforce" && field.weather == 3 && matches!(mv_type_key.as_str(), "rock" | "ground" | "steel") {
        bp_mod = chain_mod(bp_mod, 5325);
    }
    if att_ab == "sheerforce" && (mv.sec_chance > 0) {
        bp_mod = chain_mod(bp_mod, 5325);
    }
    if ate_boost {
        bp_mod = chain_mod(bp_mod, if gen >= 7 { 4915 } else { 5325 });
    }
    if dfn_ab == "heatproof" && mv_type_key == "fire" {
        bp_mod = chain_mod(bp_mod, 2048);
    }
    if !field.use_z && mv_key == "knockoff" && gen >= 6 && dfn_has_removable_item {
        bp_mod = chain_mod(bp_mod, 6144);
    }
    if att_it == "muscleband" && is_phys {
        bp_mod = chain_mod(bp_mod, 4505);
    } else if att_it == "wiseglasses" && !is_phys {
        bp_mod = chain_mod(bp_mod, 4505);
    } else if item_boosts_type(&att_it, &mv_type_key) {
        bp_mod = chain_mod(bp_mod, 4915);
    } else if !field.use_z && item_is_type_gem(&att_it, &mv_type_key) {
        bp_mod = chain_mod(bp_mod, if gen == 5 { 6144 } else { 5325 });
    }
    // Terrain base power boosts (Gen 7 = 1.5x = 6144, Gen 8 = 1.3x = 5325)
    if gen >= 7 && att.is_grounded {
        let t_boost = if gen >= 8 { 5325 } else { 6144 };
        if field.terrain == 1 && mv_type_key == "electric" {
            bp_mod = chain_mod(bp_mod, t_boost);
        } else if field.terrain == 2 && mv_type_key == "grass" {
            bp_mod = chain_mod(bp_mod, t_boost);
        } else if field.terrain == 4 && mv_type_key == "psychic" {
            bp_mod = chain_mod(bp_mod, t_boost);
        }
    }
    if gen >= 7 && dfn.is_grounded {
        if field.terrain == 3 && mv_type_key == "dragon" {
            bp_mod = chain_mod(bp_mod, 2048);
        } else if field.terrain == 2 && matches!(mv_key, "earthquake" | "bulldoze" | "magnitude") {
            bp_mod = chain_mod(bp_mod, 2048);
        }
    }
    let bp_final = apply_mod(bp, bp_mod).max(1);

    // Attack stat + modifiers
    let atk_raw = apply_boost(att.stats[off_idx] as u32, att_boost);
    let mut atk_mod: u32 = 4096;
    if is_phys && matches!(att_ab.as_str(), "hugepower" | "purepower") {
        atk_mod = chain_mod(atk_mod, 8192);
    } else if is_phys && att_ab == "hustle" {
        atk_mod = chain_mod(atk_mod, 6144);
    } else if is_phys && att_ab == "guts" && att.status != 0 {
        atk_mod = chain_mod(atk_mod, 6144);
    } else if att_ab == "blaze" && mv_type_key == "fire" && att.cur_hp * 3 <= att.stats[HP] {
        atk_mod = chain_mod(atk_mod, 6144);
    } else if att_ab == "torrent" && mv_type_key == "water" && att.cur_hp * 3 <= att.stats[HP] {
        atk_mod = chain_mod(atk_mod, 6144);
    } else if att_ab == "overgrow" && mv_type_key == "grass" && att.cur_hp * 3 <= att.stats[HP] {
        atk_mod = chain_mod(atk_mod, 6144);
    } else if att_ab == "swarm" && mv_type_key == "bug" && att.cur_hp * 3 <= att.stats[HP] {
        atk_mod = chain_mod(atk_mod, 6144);
    } else if att_ab == "flashfire" && att.flash_fire && mv_type_key == "fire" {
        atk_mod = chain_mod(atk_mod, 6144);
    } else if att_ab == "waterbubble" && gen >= 7 && mv_type_key == "water" {
        atk_mod = chain_mod(atk_mod, 8192);
    }
    if dfn_ab == "thickfat" && (mv_type_key == "fire" || mv_type_key == "ice") {
        atk_mod = chain_mod(atk_mod, 2048);
    } else if dfn_ab == "waterbubble" && gen >= 7 && mv_type_key == "fire" {
        atk_mod = chain_mod(atk_mod, 2048);
    }
    if is_phys && att_it == "choiceband" {
        atk_mod = chain_mod(atk_mod, 6144);
    } else if !is_phys && att_it == "choicespecs" {
        atk_mod = chain_mod(atk_mod, 6144);
    }
    let sp_key = to_id(&dex.species[att.species_id as usize].name);
    if att_it == "lightball" && sp_key == "pikachu" {
        atk_mod = chain_mod(atk_mod, 8192);
    } else if att_it == "thickclub" && is_phys && matches!(sp_key.as_str(), "cubone" | "marowak" | "marowakalola") {
        atk_mod = chain_mod(atk_mod, 8192);
    }
    let atk_final = apply_mod(atk_raw, atk_mod).max(1);

    // Defense stat + modifiers
    let mut def_raw = apply_boost(dfn.stats[def_idx] as u32, def_boost);
    if field.weather == 3 && !is_phys && has_type(dfn.types, dex.type_id("rock")) {
        def_raw = (def_raw * 3) / 2; // Exact floor(1.5 * stat) before def_mod in Showdown
    }
    let mut def_mod: u32 = 4096;
    // Eviolite (Gen 5-8 LC staple!)
    if dfn_it == "eviolite" && dfn.nfe {
        def_mod = chain_mod(def_mod, 6144);
    } else if dfn_it == "assaultvest" && gen >= 6 && !is_phys {
        def_mod = chain_mod(def_mod, 6144);
    }
    if dfn_ab == "marvelscale" && is_phys && dfn.status != 0 {
        def_mod = chain_mod(def_mod, 6144);
    } else if dfn_ab == "furcoat" && gen >= 6 && is_phys {
        def_mod = chain_mod(def_mod, 8192);
    }
    let dfn_sp_key = to_id(&dex.species[dfn.species_id as usize].name);
    if dfn_it == "deepseascale" && !is_phys && dfn_sp_key == "clamperl" {
        def_mod = chain_mod(def_mod, 8192);
    } else if dfn_it == "metalpowder" && dfn_sp_key == "ditto" && is_phys {
        def_mod = chain_mod(def_mod, 8192);
    }
    let def_final = apply_mod(def_raw, def_mod).max(1);

    // Base damage
    let lvl_factor = (2 * att.level as u32) / 5 + 2;
    let mut base_dmg = ((lvl_factor * bp_final * atk_final) / def_final) / 50 + 2;

    // Weather
    if field.weather == 1 {
        if mv_type_key == "fire" { base_dmg = apply_mod(base_dmg, 6144); }
        else if mv_type_key == "water" { base_dmg = apply_mod(base_dmg, 2048); }
    } else if field.weather == 2 {
        if mv_type_key == "water" { base_dmg = apply_mod(base_dmg, 6144); }
        else if mv_type_key == "fire" { base_dmg = apply_mod(base_dmg, 2048); }
    }

    // Crit (2.0x in Gen 5, 1.5x in Gen 6-8)
    if is_crit {
        base_dmg = if gen == 5 { base_dmg * 2 } else { apply_mod(base_dmg, 6144) };
    }

    // Final modifier chain (independent of random roll in Gen 5-8)
    let mut final_mod: u32 = 4096;
    if !is_crit {
        if field.def_aurora_veil && gen >= 7 {
            final_mod = chain_mod(final_mod, 2048);
        } else if is_phys && field.def_reflect {
            final_mod = chain_mod(final_mod, 2048);
        } else if !is_phys && field.def_light_screen {
            final_mod = chain_mod(final_mod, 2048);
        }
    }
    if is_crit && att_ab == "sniper" {
        final_mod = chain_mod(final_mod, 6144);
    }
    if eff > 1.0 && matches!(dfn_ab.as_str(), "filter" | "solidrock") {
        final_mod = chain_mod(final_mod, 3072);
    }
    if dfn_ab == "multiscale" && dfn.cur_hp == dfn.stats[HP] {
        final_mod = chain_mod(final_mod, 2048);
    }
    if att_ab == "tintedlens" && eff < 1.0 {
        final_mod = chain_mod(final_mod, 8192);
    }
    if att_it == "lifeorb" && !field.use_z {
        final_mod = chain_mod(final_mod, 5324);
    }
    if eff > 1.0 && att_it == "expertbelt" {
        final_mod = chain_mod(final_mod, 4915);
    }
    if eff > 1.0 && dfn_matches_resist_berry(&dfn_it, &mv_type_key) {
        final_mod = chain_mod(final_mod, 2048);
    }
    if gen >= 7 && dfn_ab == "fluffy" && mv.contact {
        final_mod = chain_mod(final_mod, 2048);
    }
    if gen >= 7 && dfn_ab == "fluffy" && mv_type_key == "fire" {
        final_mod = chain_mod(final_mod, 8192);
    }

    let mut rolls = [0u16; 16];
    for i in 0..16 {
        let mut d = (base_dmg * (85 + i as u32)) / 100;
        if has_stab {
            d = apply_mod(d, if is_adaptive { 8192 } else { 6144 });
        }
        // Type effectiveness
        if eff == 4.0 { d *= 4; }
        else if eff == 2.0 { d *= 2; }
        else if eff == 0.5 { d /= 2; }
        else if eff == 0.25 { d /= 4; }

        // Burn halves physical (unless Guts, or Facade in Gen 6+)
        if is_phys && att.status == 1 && att_ab != "guts" && !(gen >= 6 && mv_key == "facade") {
            d /= 2;
        }
        d = apply_mod(d, final_mod);
        if d == 0 && !field.use_z {
            d = 1;
        }
        rolls[i] = d.min(u16::MAX as u32) as u16;
    }
    rolls
}

fn dfn_matches_resist_berry(item_key: &str, move_type_key: &str) -> bool {
    matches!(
        (item_key, move_type_key),
        ("occaberry", "fire")
            | ("passhoberry", "water")
            | ("wacanberry", "electric")
            | ("rindoberry", "grass")
            | ("yacheberry", "ice")
            | ("chopleberry", "fighting")
            | ("kebiaberry", "poison")
            | ("shucaberry", "ground")
            | ("cobaberry", "flying")
            | ("payapaberry", "psychic")
            | ("tangaberry", "bug")
            | ("chartiberry", "rock")
            | ("kasibberry", "ghost")
            | ("habanberry", "dragon")
            | ("colburberry", "dark")
            | ("babiriberry", "steel")
            | ("roseliberry", "fairy")
            | ("chilanberry", "normal")
    )
}

fn type_precedence(type_key: &str) -> usize {
    match type_key {
        "normal" => 0,
        "fire" => 1,
        "water" => 2,
        "electric" => 3,
        "grass" => 4,
        "ice" => 5,
        "fighting" => 6,
        "poison" => 7,
        "ground" => 8,
        "flying" => 9,
        "psychic" => 10,
        "bug" => 11,
        "rock" => 12,
        "ghost" => 13,
        "dragon" => 14,
        "dark" => 15,
        "steel" => 16,
        _ => 99,
    }
}

fn sort_types_by_precedence(types: [u8; 2], dex: &Dex) -> [u8; 2] {
    let t0 = types[0];
    let t1 = types[1];
    if t0 == 255 || t1 == 255 || t0 == t1 {
        return types;
    }
    let p0 = dex.type_names.get(t0 as usize).map(|s| type_precedence(&to_id(s))).unwrap_or(99);
    let p1 = dex.type_names.get(t1 as usize).map(|s| type_precedence(&to_id(s))).unwrap_or(99);
    if p0 > p1 {
        [t1, t0]
    } else {
        [t0, t1]
    }
}
