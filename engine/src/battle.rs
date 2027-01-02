use crate::damage::{calc_damage_rolls, calc_stat, DamageField, DamageMon};
use crate::dex::{nature_multipliers, Category, Dex, ATK, DEF, HP, SPA, SPD, SPE};
use rand::Rng;

pub const N_ACTIONS: usize = 14;
// Action mapping:
//   0..4   = regular moves 0..3
//   4..9   = switch to bench slot (5 non-active slots mapped sequentially 0..5 skipping active)
//   9..13  = Gen 7 Z-Move variant of move 0..3
//   13     = Struggle

#[derive(Debug, Clone)]
pub struct Pokemon {
    pub species_id: u16,
    pub level: u8,
    pub types: [u8; 2],
    pub stats: [u16; 6], // hp, atk, def, spa, spd, spe
    pub cur_hp: u16,
    pub boosts: [i8; 6], // 0 unused, 1..5 = atk..spe
    pub status: u8,      // 0=none, 1=brn, 2=par, 3=psn, 4=tox, 5=slp, 6=frz
    pub status_turns: u8,
    pub ability_id: u16,
    pub orig_ability_id: u16,
    pub item_id: u16,
    pub moves: [u16; 4],
    pub pp: [u8; 4],
    pub max_pp: [u8; 4],
    pub nfe: bool,
    pub weight_kg: f32,
    // Volatiles (reset on switch)
    pub confused_turns: u8,
    pub taunt_turns: u8,
    pub encore_turns: u8,
    pub encore_move: u8, // 0..3 or 255
    pub sub_hp: u16,
    pub leech_seed: bool,
    pub flinched: bool,
    pub protected: bool,
    pub protect_streak: u8,
    pub first_turn: bool, // For Fake Out / First Impression
    pub choice_lock: u8,  // 0..3 or 255
    pub flash_fire: bool,
    pub unburden: bool,
    pub last_move: u8,
    // Tracking for observations
    pub revealed: bool,
    pub revealed_moves: [bool; 4],
    pub item_revealed: bool,
    pub ability_revealed: bool,
}

impl Pokemon {
    pub fn from_spec(
        dex: &Dex,
        species: &str,
        level: u8,
        item: &str,
        ability: &str,
        nature: &str,
        evs: [u8; 6],
        ivs: [u8; 6],
        move_names: &[String],
    ) -> Self {
        let sp_id = dex.species_id(species);
        let sp = if (sp_id as usize) < dex.species.len() {
            &dex.species[sp_id as usize]
        } else {
            &dex.species[0]
        };
        let nm = nature_multipliers(nature);
        let mut stats = [0u16; 6];
        for i in 0..6 {
            stats[i] = calc_stat(sp.base_stats[i], ivs[i], evs[i], level, nm[i], i == HP);
        }
        let ab_id = {
            let id = dex.ability_id(ability);
            if id != 0 { id } else { *sp.ability_ids.first().unwrap_or(&0) }
        };
        let it_id = dex.item_id(item);
        let mut moves = [0u16; 4];
        let mut pp = [0u8; 4];
        let mut max_pp = [0u8; 4];
        for (i, mn) in move_names.iter().take(4).enumerate() {
            let mid = dex.move_id(mn);
            moves[i] = mid;
            if mid != 0 {
                let p = ((dex.moves[mid as usize].pp as u16) * 8 / 5) as u8;
                pp[i] = p;
                max_pp[i] = p;
            }
        }
        Self {
            species_id: sp_id,
            level,
            types: sp.types,
            stats,
            cur_hp: stats[HP],
            boosts: [0; 6],
            status: 0,
            status_turns: 0,
            ability_id: ab_id,
            orig_ability_id: ab_id,
            item_id: it_id,
            moves,
            pp,
            max_pp,
            nfe: sp.nfe,
            weight_kg: sp.weight_kg,
            confused_turns: 0,
            taunt_turns: 0,
            encore_turns: 0,
            encore_move: 255,
            sub_hp: 0,
            leech_seed: false,
            flinched: false,
            protected: false,
            protect_streak: 0,
            first_turn: true,
            choice_lock: 255,
            flash_fire: false,
            unburden: false,
            last_move: 255,
            revealed: false,
            revealed_moves: [false; 4],
            item_revealed: false,
            ability_revealed: false,
        }
    }

    pub fn is_fainted(&self) -> bool {
        self.cur_hp == 0 || self.species_id == 0
    }

    pub fn is_grounded(&self, dex: &Dex) -> bool {
        if let Some(flying) = dex.type_id("flying") {
            if self.types[0] == flying || self.types[1] == flying {
                return false;
            }
        }
        let ab = dex.ability_key(self.ability_id);
        let it = dex.item_key(self.item_id);
        if it == "airballoon" {
            return false;
        }
        if ab == "levitate" && it != "ironball" {
            return false;
        }
        true
    }

    pub fn to_damage_mon(&self, dex: &Dex) -> DamageMon {
        DamageMon {
            species_id: self.species_id,
            level: self.level,
            types: self.types,
            stats: self.stats,
            cur_hp: self.cur_hp,
            boosts: self.boosts,
            status: self.status,
            ability_id: self.ability_id,
            item_id: self.item_id,
            nfe: self.nfe,
            weight_kg: self.weight_kg,
            flash_fire: self.flash_fire,
            is_grounded: self.is_grounded(dex),
        }
    }

    pub fn reset_volatiles(&mut self, gen: u8, dex: &Dex) {
        self.boosts = [0; 6];
        self.confused_turns = 0;
        self.taunt_turns = 0;
        self.encore_turns = 0;
        self.encore_move = 255;
        self.sub_hp = 0;
        self.leech_seed = false;
        self.flinched = false;
        self.protected = false;
        self.protect_streak = 0;
        self.first_turn = true;
        self.choice_lock = 255;
        self.unburden = false;
        self.last_move = 255;
        if self.status == 4 {
            self.status_turns = 0;
        }
        // Gen 5 sleep counter resets on switch
        if gen == 5 && self.status == 5 {
            self.status_turns = 0;
        }
        // Natural Cure heals status on switch
        let ab = dex.ability_key(self.ability_id);
        if ab == "naturalcure" && self.status != 0 {
            self.status = 0;
            self.status_turns = 0;
            self.ability_revealed = true;
        }
        // Regenerator heals 1/3 HP on switch (Gen 5+)
        if gen >= 5 && ab == "regenerator" && self.cur_hp > 0 && self.cur_hp < self.stats[HP] {
            let heal = (self.stats[HP] / 3).max(1);
            self.cur_hp = (self.cur_hp + heal).min(self.stats[HP]);
            self.ability_revealed = true;
        }
    }

    pub fn heal(&mut self, amount: u16) {
        if self.cur_hp > 0 {
            self.cur_hp = (self.cur_hp + amount).min(self.stats[HP]);
        }
    }

    /// Apply damage and check Focus Sash / Sturdy / pinch berries (Oran Berry, Berry Juice, Sitrus).
    /// Returns actual HP lost.
    pub fn apply_damage(&mut self, raw_dmg: u16, dex: &Dex, is_direct_hit: bool) -> u16 {
        if self.cur_hp == 0 || raw_dmg == 0 {
            return 0;
        }
        let ab = dex.ability_key(self.ability_id);
        let it = dex.item_key(self.item_id);

        let mut dmg = raw_dmg;
        if is_direct_hit && dmg >= self.cur_hp && self.cur_hp == self.stats[HP] {
            let sturdy_sash = (it == "focussash") || (dex.gen >= 5 && ab == "sturdy");
            if sturdy_sash {
                dmg = self.cur_hp - 1;
                if it == "focussash" {
                    self.item_id = 0;
                    self.item_revealed = true;
                    if ab == "unburden" { self.unburden = true; }
                } else {
                    self.ability_revealed = true;
                }
            }
        }
        let actual = dmg.min(self.cur_hp);
        self.cur_hp -= actual;

        // Check healing berries (Oran Berry +10 HP, Berry Juice +20 HP, Sitrus Berry +30 in Gen 3 / +25% Gen 4+)
        if self.cur_hp > 0 && is_direct_hit {
            let cur_it = dex.item_key(self.item_id);
            if self.cur_hp * 2 <= self.stats[HP] {
                let heal_amt = match cur_it {
                    "oranberry" => 10u16,
                    "berryjuice" => 20u16,
                    "sitrusberry" => if dex.gen == 3 { 30u16 } else { (self.stats[HP] / 4).max(1) },
                    _ => 0,
                };
                if heal_amt > 0 {
                    self.cur_hp = (self.cur_hp + heal_amt).min(self.stats[HP]);
                    self.item_id = 0;
                    self.item_revealed = true;
                    if ab == "unburden" { self.unburden = true; }
                }
            }
        }
        actual
    }
}

#[derive(Debug, Clone)]
pub struct Side {
    pub team: [Pokemon; 6],
    pub active: usize,
    pub stealth_rock: bool,
    pub spikes: u8,
    pub toxic_spikes: u8,
    pub sticky_web: bool,
    pub reflect_turns: u8,
    pub light_screen_turns: u8,
    pub aurora_veil_turns: u8,
    pub tailwind_turns: u8,
    pub wish_turns: u8,
    pub wish_hp: u16,
    pub z_used: bool,
}

impl Side {
    pub fn active_mon(&self) -> &Pokemon {
        &self.team[self.active]
    }
    pub fn active_mon_mut(&mut self) -> &mut Pokemon {
        &mut self.team[self.active]
    }
    pub fn alive_count(&self) -> usize {
        self.team.iter().filter(|p| !p.is_fainted()).count()
    }
    /// Map action 4..9 to bench team slot index
    pub fn bench_slot_for_action(&self, action: usize) -> Option<usize> {
        if !(4..9).contains(&action) {
            return None;
        }
        let target = action - 4;
        let mut seen = 0;
        for i in 0..6 {
            if i == self.active { continue; }
            if seen == target { return Some(i); }
            seen += 1;
        }
        None
    }
    pub fn action_for_bench_slot(&self, slot: usize) -> Option<usize> {
        if slot == self.active || slot >= 6 { return None; }
        let mut seen = 0;
        for i in 0..6 {
            if i == self.active { continue; }
            if i == slot { return Some(4 + seen); }
            seen += 1;
        }
        None
    }
}

#[derive(Debug, Clone)]
pub struct Battle {
    pub gen: u8,
    pub sides: [Side; 2],
    pub weather: u8,       // 0=none, 1=sun, 2=rain, 3=sand, 4=hail
    pub weather_turns: u8, // 255 = permanent (Gen 3-5)
    pub terrain: u8,       // 0=none, 1=electric, 2=grassy, 3=misty, 4=psychic
    pub terrain_turns: u8,
    pub trick_room_turns: u8,
    pub turn: u16,
    pub need_switch: [bool; 2],
    pub winner: Option<u8>, // Some(0), Some(1), Some(2) for tie
}

impl Battle {
    pub fn new(gen: u8, team0: [Pokemon; 6], team1: [Pokemon; 6]) -> Self {
        let mut s0 = Side {
            team: team0,
            active: 0,
            stealth_rock: false,
            spikes: 0,
            toxic_spikes: 0,
            sticky_web: false,
            reflect_turns: 0,
            light_screen_turns: 0,
            aurora_veil_turns: 0,
            tailwind_turns: 0,
            wish_turns: 0,
            wish_hp: 0,
            z_used: false,
        };
        let mut s1 = Side {
            team: team1,
            active: 0,
            stealth_rock: false,
            spikes: 0,
            toxic_spikes: 0,
            sticky_web: false,
            reflect_turns: 0,
            light_screen_turns: 0,
            aurora_veil_turns: 0,
            tailwind_turns: 0,
            wish_turns: 0,
            wish_hp: 0,
            z_used: false,
        };
        if gen >= 5 {
            for i in 0..6 {
                s0.team[i].revealed = true;
                s1.team[i].revealed = true;
            }
        } else {
            s0.team[0].revealed = true;
            s1.team[0].revealed = true;
        }
        Self {
            gen,
            sides: [s0, s1],
            weather: 0,
            weather_turns: 0,
            terrain: 0,
            terrain_turns: 0,
            trick_room_turns: 0,
            turn: 1,
            need_switch: [false, false],
            winner: None,
        }
    }

    pub fn damage_field(&self, att_side: usize, is_crit: bool, use_z: bool) -> DamageField {
        let def_side = 1 - att_side;
        DamageField {
            weather: self.weather,
            terrain: self.terrain,
            atk_reflect: self.sides[att_side].reflect_turns > 0,
            def_reflect: self.sides[def_side].reflect_turns > 0,
            def_light_screen: self.sides[def_side].light_screen_turns > 0,
            def_aurora_veil: self.sides[def_side].aurora_veil_turns > 0,
            is_crit,
            use_z,
        }
    }

    pub fn effective_speed(&self, side_idx: usize, dex: &Dex) -> u32 {
        let side = &self.sides[side_idx];
        let mon = side.active_mon();
        let mut spe = mon.stats[SPE] as u32;
        let b = mon.boosts[SPE].clamp(-6, 6);
        if b > 0 {
            spe = (spe * (2 + b as u32)) / 2;
        } else if b < 0 {
            spe = (spe * 2) / (2 + (-b) as u32);
        }
        let ab = dex.ability_key(mon.ability_id);
        let it = dex.item_key(mon.item_id);
        if it == "choicescarf" {
            spe = (spe * 3) / 2;
        } else if it == "ironball" || it == "machobrace" {
            spe /= 2;
        }
        if mon.unburden {
            spe *= 2;
        }
        if (ab == "chlorophyll" && self.weather == 1)
            || (ab == "swiftswim" && self.weather == 2)
            || (ab == "sandrush" && self.weather == 3)
            || (ab == "slushrush" && self.weather == 4)
            || (ab == "surgesurfer" && self.terrain == 1)
        {
            spe *= 2;
        }
        if ab == "quickfeet" && mon.status != 0 {
            spe = (spe * 3) / 2;
        } else if mon.status == 2 {
            // Paralysis: /4 in Gen 3-6, /2 in Gen 7-8
            spe = if self.gen >= 7 { spe / 2 } else { spe / 4 };
        }
        if side.tailwind_turns > 0 {
            spe *= 2;
        }
        spe.max(1)
    }

    pub fn legal_action_mask(&self, side_idx: usize, dex: &Dex) -> [bool; N_ACTIONS] {
        let mut mask = [false; N_ACTIONS];
        if self.winner.is_some() {
            return mask;
        }
        let side = &self.sides[side_idx];
        // If forced switch (or opposing forced switch wait), only switches are legal for needing side
        if self.need_switch[side_idx] {
            for a in 4..9 {
                if let Some(slot) = side.bench_slot_for_action(a) {
                    if !side.team[slot].is_fainted() {
                        mask[a] = true;
                    }
                }
            }
            if !mask.iter().any(|&x| x) {
                mask[13] = true;
            }
            return mask;
        }
        if self.need_switch[1 - side_idx] {
            // Waiting on opponent switch: allow noop slot 13
            mask[13] = true;
            return mask;
        }

        let mon = side.active_mon();
        let _it = dex.item_key(mon.item_id);
        let has_z_crystal = self.gen == 7 && !side.z_used && dex.item_is_z.get(mon.item_id as usize).copied().unwrap_or(false);

        let mut any_move = false;
        for i in 0..4 {
            let mid = mon.moves[i];
            if mid == 0 || mon.pp[i] == 0 { continue; }
            if mon.choice_lock != 255 && mon.choice_lock != i as u8 { continue; }
            if mon.encore_turns > 0 && mon.encore_move != 255 && mon.encore_move != i as u8 { continue; }
            let mv = &dex.moves[mid as usize];
            if mon.taunt_turns > 0 && mv.category == Category::Status { continue; }
            mask[i] = true;
            any_move = true;
            if has_z_crystal && mv.category != Category::Status {
                mask[9 + i] = true;
            }
        }
        if !any_move {
            mask[13] = true;
        }

        if !self.is_trapped(side_idx, dex) {
            for a in 4..9 {
                if let Some(slot) = side.bench_slot_for_action(a) {
                    if !side.team[slot].is_fainted() {
                        mask[a] = true;
                    }
                }
            }
        }
        if !mask.iter().any(|&x| x) {
            mask[13] = true;
        }
        mask
    }

    pub fn is_trapped(&self, side_idx: usize, dex: &Dex) -> bool {
        if self.need_switch[side_idx] {
            return false;
        }
        let mon = self.sides[side_idx].active_mon();
        let opp = self.sides[1 - side_idx].active_mon();
        if mon.is_fainted() || opp.is_fainted() {
            return false;
        }
        if self.gen >= 6 && has_type_id(mon.types, dex.type_id("ghost")) {
            return false;
        }
        if self.gen >= 4 && dex.item_key(mon.item_id) == "shedshell" {
            return false;
        }
        let mon_ab = dex.ability_key(mon.ability_id);
        if mon_ab == "runaway" {
            return false;
        }
        let opp_ab = dex.ability_key(opp.ability_id);
        if opp_ab == "shadowtag" && mon_ab != "shadowtag" {
            return true;
        }
        if opp_ab == "arenatrap" && mon.is_grounded(dex) {
            return true;
        }
        if opp_ab == "magnetpull" && has_type_id(mon.types, dex.type_id("steel")) {
            return true;
        }
        false
    }

    pub fn legal_actions(&self, side_idx: usize, dex: &Dex) -> Vec<u8> {
        let mask = self.legal_action_mask(side_idx, dex);
        (0..N_ACTIONS).filter(|&i| mask[i]).map(|i| i as u8).collect()
    }

    fn apply_switch_in(&mut self, side_idx: usize, new_slot: usize, dex: &Dex) {
        let old_slot = self.sides[side_idx].active;
        if old_slot != new_slot {
            self.sides[side_idx].team[old_slot].reset_volatiles(self.gen, dex);
            self.sides[side_idx].active = new_slot;
        }
        let s = &mut self.sides[side_idx];
        let mon = &mut s.team[new_slot];
        mon.revealed = true;
        mon.first_turn = true;
        mon.choice_lock = 255;

        let it = dex.item_key(mon.item_id);
        let ab = dex.ability_key(mon.ability_id);
        if it == "airballoon" {
            mon.item_revealed = true;
        }
        let has_boots = self.gen >= 8 && it == "heavydutyboots";

        if !has_boots && ab != "magicguard" {
            // Stealth Rock
            if s.stealth_rock {
                if let Some(rock_tid) = dex.type_id("rock") {
                    let eff = dex.type_eff(rock_tid, mon.types);
                    let dmg = ((mon.stats[HP] as f32 * 0.125 * eff) as u16).max(1);
                    mon.apply_damage(dmg, dex, false);
                }
            }
            // Spikes
            if s.spikes > 0 && mon.is_grounded(dex) && !mon.is_fainted() {
                let frac = match s.spikes { 1 => 8u16, 2 => 6, _ => 4 };
                let dmg = (mon.stats[HP] / frac).max(1);
                mon.apply_damage(dmg, dex, false);
            }
        }
        if !has_boots && !mon.is_fainted() && mon.is_grounded(dex) {
            // Toxic Spikes
            if s.toxic_spikes > 0 {
                let poison_tid = dex.type_id("poison");
                let steel_tid = dex.type_id("steel");
                let is_poison = poison_tid.map(|t| mon.types[0] == t || mon.types[1] == t).unwrap_or(false);
                let is_steel = steel_tid.map(|t| mon.types[0] == t || mon.types[1] == t).unwrap_or(false);
                if is_poison {
                    s.toxic_spikes = 0;
                } else if !is_steel && mon.status == 0 && ab != "immunity" {
                    mon.status = if s.toxic_spikes >= 2 { 4 } else { 3 };
                    mon.status_turns = 0;
                }
            }
            // Sticky Web (Gen 6+)
            if self.gen >= 6 && s.sticky_web {
                if ab == "defiant" {
                    mon.boosts[ATK] = (mon.boosts[ATK] + 1).clamp(-6, 6);
                } else if ab == "competitive" {
                    mon.boosts[SPA] = (mon.boosts[SPA] + 1).clamp(-6, 6);
                } else if ab != "clearbody" && ab != "whitesmoke" && ab != "fullmetalbody" {
                    mon.boosts[SPE] = (mon.boosts[SPE] - 1).clamp(-6, 6);
                }
            }
        }

        // Switch-in weather / terrain / Intimidate
        if !mon.is_fainted() {
            let weather_turns = if self.gen >= 6 { 5 } else { 255 };
            if ab == "sandstream" && self.weather != 3 {
                self.weather = 3;
                self.weather_turns = if it == "smoothrock" { 8 } else { weather_turns };
            } else if ab == "drought" && self.weather != 1 {
                self.weather = 1;
                self.weather_turns = if it == "heatrock" { 8 } else { weather_turns };
            } else if ab == "drizzle" && self.weather != 2 {
                self.weather = 2;
                self.weather_turns = if it == "damprock" { 8 } else { weather_turns };
            } else if ab == "snowwarning" && self.weather != 4 {
                self.weather = 4;
                self.weather_turns = if it == "icyrock" { 8 } else { weather_turns };
            } else if ab == "electricsurge" && self.gen >= 7 {
                self.terrain = 1; self.terrain_turns = 5;
            } else if ab == "grassysurge" && self.gen >= 7 {
                self.terrain = 2; self.terrain_turns = 5;
            } else if ab == "mistysurge" && self.gen >= 7 {
                self.terrain = 3; self.terrain_turns = 5;
            } else if ab == "psychicsurge" && self.gen >= 7 {
                self.terrain = 4; self.terrain_turns = 5;
            } else if ab == "intimidate" {
                let opp = self.sides[1 - side_idx].active_mon_mut();
                let oab = dex.ability_key(opp.ability_id);
                if !opp.is_fainted() && opp.sub_hp == 0 && !matches!(oab, "clearbody" | "whitesmoke" | "hypercutter" | "innerfocus" | "oblivious") {
                    opp.boosts[ATK] = (opp.boosts[ATK] - 1).clamp(-6, 6);
                }
            }
        }
    }

    fn move_priority(&self, side_idx: usize, action: u8, dex: &Dex) -> i8 {
        if (4..9).contains(&action) {
            return 6;
        }
        let slot = if action < 4 { action as usize } else if (9..13).contains(&action) { (action - 9) as usize } else { return 0; };
        let mon = self.sides[side_idx].active_mon();
        let mid = mon.moves[slot];
        if mid == 0 { return 0; }
        let mv = &dex.moves[mid as usize];
        let mut prio = mv.priority;
        // Gen-accurate priority adjustments
        match mv.key.as_str() {
            "fakeout" if self.gen <= 4 => prio = 1,
            "extremespeed" if self.gen <= 4 => prio = 1,
            "protect" | "detect" if self.gen <= 4 => prio = 3,
            "grassyglide" if self.gen >= 8 && self.terrain == 2 && mon.is_grounded(dex) => prio = 1,
            "teleport" if self.gen >= 8 => prio = -6,
            _ => {}
        }
        let ab = dex.ability_key(mon.ability_id);
        if ab == "prankster" && mv.category == Category::Status && self.gen >= 5 {
            prio += 1;
        }
        prio
    }

    /// Execute one simultaneous turn.
    /// Returns (done, winner_opt, luck_delta_p0) where luck_delta_p0 captures RNG luck
    /// (positive = lucky for side 0) for Hog Clanker-style variance reduction.
    pub fn step<R: Rng>(&mut self, a0: u8, a1: u8, dex: &Dex, rng: &mut R) -> (bool, Option<u8>, f32) {
        if self.winner.is_some() {
            return (true, self.winner, 0.0);
        }
        let mut luck_p0 = 0.0f32;

        // Handle forced replacements first
        if self.need_switch[0] || self.need_switch[1] {
            for side_idx in 0..2 {
                if self.need_switch[side_idx] {
                    let act = if side_idx == 0 { a0 } else { a1 };
                    let target_slot = self.sides[side_idx]
                        .bench_slot_for_action(act as usize)
                        .filter(|&s| !self.sides[side_idx].team[s].is_fainted())
                        .or_else(|| (0..6).find(|&s| s != self.sides[side_idx].active && !self.sides[side_idx].team[s].is_fainted()));
                    if let Some(slot) = target_slot {
                        self.apply_switch_in(side_idx, slot, dex);
                    }
                    self.need_switch[side_idx] = false;
                }
            }
            self.check_winner();
            return (self.winner.is_some(), self.winner, 0.0);
        }

        // Clear per-turn flags
        for s in 0..2 {
            self.sides[s].active_mon_mut().flinched = false;
            self.sides[s].active_mon_mut().protected = false;
        }

        let actions = [a0, a1];
        let p0 = self.move_priority(0, a0, dex);
        let p1 = self.move_priority(1, a1, dex);
        let s0 = self.effective_speed(0, dex);
        let s1 = self.effective_speed(1, dex);

        let mut first = if p0 != p1 {
            if p0 > p1 { 0 } else { 1 }
        } else if s0 != s1 {
            let faster = if s0 > s1 { 0 } else { 1 };
            if self.trick_room_turns > 0 { 1 - faster } else { faster }
        } else {
            if rng.gen_bool(0.5) { 0 } else { 1 }
        };

        // Pursuit check (Gen 3-7): if one side switches and the other uses Pursuit, Pursuit goes first with 2x BP!
        let mut pursuit_boost = [false; 2];
        if self.gen <= 7 {
            for att in 0..2 {
                let def = 1 - att;
                if (4..9).contains(&actions[def]) && actions[att] < 4 {
                    let mid = self.sides[att].active_mon().moves[actions[att] as usize];
                    if mid != 0 && dex.moves[mid as usize].key == "pursuit" {
                        first = att;
                        pursuit_boost[att] = true;
                    }
                }
            }
        }

        let order = [first, 1 - first];
        for &att in &order {
            if self.winner.is_some() { break; }
            let def = 1 - att;
            let act = actions[att];
            if self.sides[att].active_mon().is_fainted() { continue; }

            if (4..9).contains(&act) {
                if let Some(slot) = self.sides[att].bench_slot_for_action(act as usize) {
                    if !self.sides[att].team[slot].is_fainted() {
                        self.apply_switch_in(att, slot, dex);
                    }
                }
                continue;
            }

            // Execute move
            let is_struggle = act == 13;
            let use_z = self.gen == 7 && (9..13).contains(&act) && !self.sides[att].z_used;
            let mslot = if act < 4 { act as usize } else if use_z { (act - 9) as usize } else { 0 };
            let mid = if is_struggle {
                dex.move_id("struggle")
            } else {
                self.sides[att].active_mon().moves[mslot]
            };
            if mid == 0 { continue; }

            let luck_sign = if att == 0 { 1.0f32 } else { -1.0f32 };

            // Sleep / Freeze / Paralysis / Confusion / Flinch checks
            if self.sides[att].active_mon().flinched {
                continue;
            }
            let st = self.sides[att].active_mon().status;
            if st == 5 {
                let st_turns = self.sides[att].active_mon().status_turns;
                if st_turns >= 2 && rng.gen_bool(0.5) {
                    self.sides[att].active_mon_mut().status = 0;
                    self.sides[att].active_mon_mut().status_turns = 0;
                } else {
                    self.sides[att].active_mon_mut().status_turns += 1;
                    continue;
                }
            } else if st == 6 {
                if rng.gen_bool(0.2) {
                    self.sides[att].active_mon_mut().status = 0;
                    luck_p0 += 0.08 * luck_sign;
                } else {
                    luck_p0 -= 0.02 * luck_sign;
                    continue;
                }
            } else if st == 2 {
                if rng.gen_bool(0.25) {
                    luck_p0 -= 0.06 * luck_sign;
                    continue;
                } else {
                    luck_p0 += 0.02 * luck_sign;
                }
            }

            if self.sides[att].active_mon().confused_turns > 0 {
                self.sides[att].active_mon_mut().confused_turns -= 1;
                let self_hit_prob = if self.gen >= 7 { 1.0 / 3.0 } else { 0.5 };
                if rng.gen_bool(self_hit_prob) {
                    let am = self.sides[att].active_mon().to_damage_mon(dex);
                    let typeless_dmg = (((2 * am.level as u32) / 5 + 2) * 40 * am.stats[ATK] as u32 / am.stats[DEF].max(1) as u32) / 50 + 2;
                    self.sides[att].active_mon_mut().apply_damage(typeless_dmg as u16, dex, false);
                    luck_p0 -= (1.0 - self_hit_prob as f32) * 0.10 * luck_sign;
                    continue;
                } else {
                    luck_p0 += (self_hit_prob as f32) * 0.10 * luck_sign;
                }
            }

            // Deduct PP & record revealed move
            if !is_struggle {
                let mon = self.sides[att].active_mon_mut();
                if mon.pp[mslot] > 0 { mon.pp[mslot] -= 1; }
                mon.revealed_moves[mslot] = true;
                mon.last_move = mslot as u8;
                let it = dex.item_key(mon.item_id);
                if matches!(it, "choiceband" | "choicespecs" | "choicescarf") {
                    mon.choice_lock = mslot as u8;
                }
                if use_z {
                    self.sides[att].z_used = true;
                }
            }

            let mv = dex.moves[mid as usize].clone();
            // Fake Out only works on first turn
            if mv.key == "fakeout" && !self.sides[att].active_mon().first_turn {
                continue;
            }
            // Protect / Detect
            if mv.key == "protect" || mv.key == "detect" {
                let streak = self.sides[att].active_mon().protect_streak;
                let prob = 1.0 / (2.0f64.powi(streak.min(4) as i32));
                if rng.gen_bool(prob) {
                    self.sides[att].active_mon_mut().protected = true;
                    self.sides[att].active_mon_mut().protect_streak = streak.saturating_add(1);
                } else {
                    self.sides[att].active_mon_mut().protect_streak = 0;
                }
                continue;
            } else {
                self.sides[att].active_mon_mut().protect_streak = 0;
            }

            // Blocked by Protect? (Gen 7 Z-Moves deal 25% damage through Protect)
            let z_through_protect = self.sides[def].active_mon().protected && mv.protect_flag && use_z;
            if self.sides[def].active_mon().protected && mv.protect_flag && !use_z {
                continue;
            }

            // Psychic Terrain blocks positive priority moves vs grounded target (Gen 7+)
            if self.gen >= 7 && self.terrain == 4 && mv.priority > 0 && self.sides[def].active_mon().is_grounded(dex) {
                continue;
            }

            // Prankster-boosted opponent-targeted status moves fail vs Dark-types (Gen 7+)
            if self.gen >= 7
                && mv.category == Category::Status
                && dex.ability_key(self.sides[att].active_mon().ability_id) == "prankster"
                && is_opp_targeted_status(&mv)
                && has_type_id(self.sides[def].active_mon().types, dex.type_id("dark"))
            {
                continue;
            }

            // Sucker Punch only works if target is attacking
            if mv.key == "suckerpunch" {
                let d_act = actions[def];
                if (4..9).contains(&d_act) { continue; }
                let d_slot = if d_act < 4 { d_act as usize } else if (9..13).contains(&d_act) { (d_act - 9) as usize } else { 0 };
                let d_mid = self.sides[def].active_mon().moves[d_slot];
                if d_mid != 0 && dex.moves[d_mid as usize].category == Category::Status {
                    continue;
                }
            }

            // Powder/spore immunity for Grass-types, Overcoat, and Safety Goggles (Gen 6+)
            if self.gen >= 6 && is_powder_move(&mv.key) {
                let dmon = self.sides[def].active_mon();
                if has_type_id(dmon.types, dex.type_id("grass"))
                    || dex.ability_key(dmon.ability_id) == "overcoat"
                    || dex.item_key(dmon.item_id) == "safetygoggles"
                {
                    continue;
                }
            }

            // Accuracy check
            if !use_z && mv.accuracy > 0 && mv.accuracy < 100 {
                let mut acc = mv.accuracy as f64;
                let att_ab = dex.ability_key(self.sides[att].active_mon().ability_id);
                if att_ab == "hustle" && mv.category == Category::Physical { acc *= 0.8; }
                else if att_ab == "compoundeyes" { acc *= 1.3; }
                if mv.key == "thunder" || mv.key == "hurricane" {
                    if self.weather == 2 { acc = 100.0; }
                    else if self.weather == 1 { acc = 50.0; }
                } else if mv.key == "blizzard" && self.weather == 4 {
                    acc = 100.0;
                }
                let p_hit = (acc / 100.0).clamp(0.0, 1.0) as f32;
                if rng.gen_range(0.0..100.0) >= acc {
                    luck_p0 -= p_hit * 0.20 * luck_sign;
                    if mv.key == "highjumpkick" || mv.key == "jumpkick" {
                        let self_dmg = (self.sides[att].active_mon().stats[HP] / 2).max(1);
                        self.sides[att].active_mon_mut().apply_damage(self_dmg, dex, false);
                    }
                    continue;
                } else {
                    luck_p0 += (1.0 - p_hit) * 0.20 * luck_sign;
                }
            }

            // Status / Support moves
            if mv.category == Category::Status {
                let def_ab = dex.ability_key(self.sides[def].active_mon().ability_id);
                let att_ab = dex.ability_key(self.sides[att].active_mon().ability_id);
                if self.gen >= 5
                    && mv.reflectable
                    && def_ab == "magicbounce"
                    && !matches!(att_ab, "moldbreaker" | "teravolt" | "turboblaze")
                {
                    self.sides[def].active_mon_mut().ability_revealed = true;
                    self.execute_status_move(def, att, &mv, dex);
                    continue;
                }
                self.execute_status_move(att, def, &mv, dex);
                continue;
            }

            // Damaging move
            let mut hits = 1u8;
            if mv.multihit_max > 1 {
                if mv.multihit_min == mv.multihit_max {
                    hits = mv.multihit_min;
                } else {
                    let ab = dex.ability_key(self.sides[att].active_mon().ability_id);
                    if ab == "skilllink" {
                        hits = mv.multihit_max;
                    } else {
                        let r = rng.gen_range(0..100u8);
                        hits = if r < 35 { 2 } else if r < 70 { 3 } else if r < 85 { 4 } else { 5 };
                    }
                }
            }

            let mut total_dmg = 0u16;
            for _h in 0..hits {
                if self.sides[def].active_mon().is_fainted() { break; }
                // Crit chance
                let crit_prob = if mv.will_crit {
                    1.0
                } else {
                    match mv.crit_ratio {
                        1 => if self.gen >= 7 { 1.0 / 24.0 } else { 1.0 / 16.0 },
                        2 => 1.0 / 8.0,
                        _ => if self.gen >= 6 { 1.0 / 2.0 } else { 1.0 / 4.0 },
                    }
                };
                let is_crit = rng.gen_bool(crit_prob);
                if !mv.will_crit {
                    let cp = crit_prob as f32;
                    if is_crit {
                        luck_p0 += (1.0 - cp) * 0.12 * luck_sign;
                    } else {
                        luck_p0 -= cp * 0.12 * luck_sign;
                    }
                }
                let am = self.sides[att].active_mon().to_damage_mon(dex);
                let dm = self.sides[def].active_mon().to_damage_mon(dex);
                let field = self.damage_field(att, is_crit, use_z);
                let rolls = calc_damage_rolls(dex, &am, &dm, mid, &field);
                let roll_idx = rng.gen_range(0..16);
                let mut dmg = rolls[roll_idx];
                if pursuit_boost[att] {
                    dmg = dmg.saturating_mul(2);
                }
                if z_through_protect {
                    dmg = (dmg / 4).max(1);
                }

                // Substitute absorbs hit unless bypass_sub
                if self.sides[def].active_mon().sub_hp > 0 && !mv.bypass_sub {
                    let sub = self.sides[def].active_mon().sub_hp;
                    self.sides[def].active_mon_mut().sub_hp = sub.saturating_sub(dmg);
                } else {
                    let actual = self.sides[def].active_mon_mut().apply_damage(dmg, dex, true);
                    total_dmg = total_dmg.saturating_add(actual);
                    if actual > 0 {
                        if dex.item_key(self.sides[def].active_mon().item_id) == "airballoon" {
                            let dm_mut = self.sides[def].active_mon_mut();
                            dm_mut.item_id = 0;
                            dm_mut.item_revealed = true;
                            if dex.ability_key(dm_mut.ability_id) == "unburden" {
                                dm_mut.unburden = true;
                            }
                        }
                        if mv.category == Category::Physical && !self.sides[def].active_mon().is_fainted() {
                            if dex.ability_key(self.sides[def].active_mon().ability_id) == "weakarmor" {
                                let spe_gain = if self.gen >= 7 { 2 } else { 1 };
                                let dm_mut = self.sides[def].active_mon_mut();
                                dm_mut.boosts[DEF] = (dm_mut.boosts[DEF] - 1).clamp(-6, 6);
                                dm_mut.boosts[SPE] = (dm_mut.boosts[SPE] + spe_gain).clamp(-6, 6);
                                dm_mut.ability_revealed = true;
                            }
                        }
                    }
                    if mv.contact && actual > 0 && !self.sides[att].active_mon().is_fainted() {
                        let def_ab = dex.ability_key(self.sides[def].active_mon().ability_id);
                        let att_ab = dex.ability_key(self.sides[att].active_mon().ability_id);
                        if matches!(def_ab, "ironbarbs" | "roughskin") && att_ab != "magicguard" {
                            let chip = (self.sides[att].active_mon().stats[HP] / 8).max(1);
                            self.sides[att].active_mon_mut().apply_damage(chip, dex, false);
                            self.sides[def].active_mon_mut().ability_revealed = true;
                        }
                    }
                }

                // Knock Off removes item (Gen 3-8)
                if mv.key == "knockoff" && !self.sides[def].active_mon().is_fainted() {
                    if self.sides[def].active_mon().item_id != 0 {
                        self.sides[def].active_mon_mut().item_id = 0;
                        self.sides[def].active_mon_mut().item_revealed = true;
                        let oab = dex.ability_key(self.sides[def].active_mon().ability_id);
                        if oab == "unburden" { self.sides[def].active_mon_mut().unburden = true; }
                    }
                }
                // Rapid Spin clears own side hazards
                if mv.key == "rapidspin" && !self.sides[att].active_mon().is_fainted() {
                    self.sides[att].stealth_rock = false;
                    self.sides[att].spikes = 0;
                    self.sides[att].toxic_spikes = 0;
                    self.sides[att].sticky_web = false;
                    if self.gen >= 8 {
                        self.sides[att].active_mon_mut().boosts[SPE] = (self.sides[att].active_mon().boosts[SPE] + 1).clamp(-6, 6);
                    }
                }

                // Secondary effects
                if mv.sec_chance > 0 && !z_through_protect && !self.sides[def].active_mon().is_fainted() {
                    let att_ab = dex.ability_key(self.sides[att].active_mon().ability_id);
                    let chance = if att_ab == "serenegrace" { (mv.sec_chance as u16 * 2).min(100) as u8 } else { mv.sec_chance };
                    if att_ab != "sheerforce" {
                        let can_status = mv.sec_status != 0 && self.sides[def].active_mon().status == 0;
                        let can_flinch = mv.sec_volatile == 1 && !self.sides[def].active_mon().flinched;
                        let can_proc = chance < 100 && (can_status || can_flinch);
                        let p_sec = (chance as f32) / 100.0;
                        if rng.gen_range(0..100u8) < chance {
                            if can_proc {
                                luck_p0 += (1.0 - p_sec) * 0.08 * luck_sign;
                            }
                            if can_status {
                                self.sides[def].active_mon_mut().status = mv.sec_status;
                                self.sides[def].active_mon_mut().status_turns = 0;
                            }
                            if can_flinch {
                                self.sides[def].active_mon_mut().flinched = true;
                            } else if mv.sec_volatile == 2 && self.sides[def].active_mon().confused_turns == 0 {
                                self.sides[def].active_mon_mut().confused_turns = rng.gen_range(2..=5);
                            }
                            for bi in 0..5 {
                                if mv.sec_boosts[bi] != 0 {
                                    let idx = bi + 1;
                                    self.sides[def].active_mon_mut().boosts[idx] = (self.sides[def].active_mon().boosts[idx] + mv.sec_boosts[bi]).clamp(-6, 6);
                                }
                                if mv.sec_self_boosts[bi] != 0 {
                                    let idx = bi + 1;
                                    self.sides[att].active_mon_mut().boosts[idx] = (self.sides[att].active_mon().boosts[idx] + mv.sec_self_boosts[bi]).clamp(-6, 6);
                                }
                            }
                        } else if can_proc {
                            luck_p0 -= p_sec * 0.08 * luck_sign;
                        }
                    }
                }
            }

            // Drain / Recoil / Self-boosts / Life Orb / Type Gem consumption
            if total_dmg > 0 {
                if !use_z {
                    let att_it_id = self.sides[att].active_mon().item_id;
                    if dex.item_is_gem.get(att_it_id as usize).copied().unwrap_or(false) {
                        let att_it_k = dex.item_key(att_it_id);
                        let mv_tk = dex.type_key(mv.move_type);
                        if att_it_k.ends_with("gem") && &att_it_k[..att_it_k.len() - 3] == mv_tk {
                            let att_mut = self.sides[att].active_mon_mut();
                            att_mut.item_id = 0;
                            att_mut.item_revealed = true;
                            if dex.ability_key(att_mut.ability_id) == "unburden" {
                                att_mut.unburden = true;
                            }
                        }
                    }
                }
                if mv.drain_den > 0 {
                    let heal = ((total_dmg as u32 * mv.drain_num as u32) / mv.drain_den as u32).max(1) as u16;
                    self.sides[att].active_mon_mut().heal(heal);
                }
                let att_ab = dex.ability_key(self.sides[att].active_mon().ability_id);
                if mv.recoil_den > 0 && att_ab != "rockhead" && att_ab != "magicguard" {
                    let rec = ((total_dmg as u32 * mv.recoil_num as u32) / mv.recoil_den as u32).max(1) as u16;
                    self.sides[att].active_mon_mut().apply_damage(rec, dex, false);
                }
                let att_it = dex.item_key(self.sides[att].active_mon().item_id);
                if att_it == "lifeorb" && !use_z && att_ab != "magicguard" && att_ab != "sheerforce" {
                    // Exact floor(maxHP / 10): 1 HP at 19 HP, 2 HP at 20 HP!
                    let lo = (self.sides[att].active_mon().stats[HP] / 10).max(1);
                    self.sides[att].active_mon_mut().apply_damage(lo, dex, false);
                    self.sides[att].active_mon_mut().item_revealed = true;
                }
            }
            for bi in 0..5 {
                if mv.self_boosts[bi] != 0 {
                    let idx = bi + 1;
                    self.sides[att].active_mon_mut().boosts[idx] = (self.sides[att].active_mon().boosts[idx] + mv.self_boosts[bi]).clamp(-6, 6);
                }
            }
            if mv.selfdestruct {
                self.sides[att].active_mon_mut().cur_hp = 0;
            }
            // Pivot move (U-turn, Volt Switch, Flip Turn, Parting Shot, etc.)
            if mv.self_switch && !self.sides[att].active_mon().is_fainted() {
                if let Some(bench) = (0..6).find(|&s| s != self.sides[att].active && !self.sides[att].team[s].is_fainted()) {
                    if self.sides[def].active_mon().is_fainted() {
                        self.need_switch[att] = true;
                    } else {
                        self.apply_switch_in(att, bench, dex);
                    }
                }
            }
        }

        // End-of-turn residuals
        self.apply_end_of_turn(dex);

        // Update first_turn & need_switch
        for s in 0..2 {
            self.sides[s].active_mon_mut().first_turn = false;
            if self.sides[s].active_mon().is_fainted() && self.sides[s].alive_count() > 0 {
                self.need_switch[s] = true;
            }
        }

        self.turn = self.turn.saturating_add(1);
        self.check_winner();
        (self.winner.is_some(), self.winner, luck_p0.clamp(-1.0, 1.0))
    }

    fn execute_status_move(&mut self, att: usize, def: usize, mv: &crate::dex::MoveData, dex: &Dex) {
        if mv.key == "substitute" {
            let quarter = (self.sides[att].active_mon().stats[HP] / 4).max(1);
            if self.sides[att].active_mon().sub_hp == 0 && self.sides[att].active_mon().cur_hp > quarter {
                self.sides[att].active_mon_mut().cur_hp -= quarter;
                self.sides[att].active_mon_mut().sub_hp = quarter;
            }
            return;
        }
        if mv.key == "defog" {
            self.sides[att].stealth_rock = false;
            self.sides[att].spikes = 0;
            self.sides[att].toxic_spikes = 0;
            self.sides[att].sticky_web = false;
            self.sides[def].stealth_rock = false;
            self.sides[def].spikes = 0;
            self.sides[def].toxic_spikes = 0;
            self.sides[def].sticky_web = false;
            self.sides[def].reflect_turns = 0;
            self.sides[def].light_screen_turns = 0;
            self.sides[def].aurora_veil_turns = 0;
            return;
        }
        if mv.key == "trickroom" {
            self.trick_room_turns = if self.trick_room_turns > 0 { 0 } else { 5 };
            return;
        }
        if mv.weather > 0 {
            self.weather = mv.weather;
            self.weather_turns = 5;
            return;
        }
        if mv.terrain > 0 && self.gen >= 6 {
            self.terrain = mv.terrain;
            self.terrain_turns = 5;
            return;
        }
        if mv.side_cond > 0 {
            match mv.side_cond {
                1 => self.sides[def].stealth_rock = true,
                2 => self.sides[def].spikes = (self.sides[def].spikes + 1).min(3),
                3 => self.sides[def].toxic_spikes = (self.sides[def].toxic_spikes + 1).min(2),
                4 => self.sides[def].sticky_web = true,
                5 => self.sides[att].reflect_turns = 5,
                6 => self.sides[att].light_screen_turns = 5,
                7 => if self.weather == 4 { self.sides[att].aurora_veil_turns = 5; },
                8 => self.sides[att].tailwind_turns = 4,
                _ => {}
            }
            return;
        }
        if mv.heal_den > 0 {
            let heal = ((self.sides[att].active_mon().stats[HP] as u32 * mv.heal_num as u32) / mv.heal_den as u32).max(1) as u16;
            self.sides[att].active_mon_mut().heal(heal);
            return;
        }
        if mv.key == "wish" {
            self.sides[att].wish_turns = 2;
            self.sides[att].wish_hp = (self.sides[att].active_mon().stats[HP] / 2).max(1);
            return;
        }
        if mv.key == "rest" {
            let mon = self.sides[att].active_mon_mut();
            mon.cur_hp = mon.stats[HP];
            mon.status = 5;
            mon.status_turns = 0;
            return;
        }
        // Self boosts (Swords Dance, Dragon Dance, Nasty Plot, Agility, etc.)
        if mv.boosts.iter().any(|&x| x > 0) && matches!(mv.key.as_str(),
            "swordsdance" | "dragondance" | "nastyplot" | "calmmind" | "bulkup" | "agility" |
            "rockpolish" | "shellsmash" | "irondefense" | "amnesia" | "quiverdance" | "tailglow" |
            "bellydrum" | "workup" | "growth" | "coil" | "honeclaws"
        ) {
            for bi in 0..5 {
                if mv.boosts[bi] != 0 {
                    let idx = bi + 1;
                    self.sides[att].active_mon_mut().boosts[idx] = (self.sides[att].active_mon().boosts[idx] + mv.boosts[bi]).clamp(-6, 6);
                }
            }
            if mv.key == "shellsmash" {
                let m = self.sides[att].active_mon_mut();
                m.boosts[DEF] = (m.boosts[DEF] - 1).clamp(-6, 6);
                m.boosts[SPD] = (m.boosts[SPD] - 1).clamp(-6, 6);
            }
            return;
        }
        // Inflict status on defender
        if mv.status != 0 && self.sides[def].active_mon().status == 0 && self.sides[def].active_mon().sub_hp == 0 {
            let ok = match mv.status {
                1 => !has_type_id(self.sides[def].active_mon().types, dex.type_id("fire")),
                2 => !(self.gen >= 6 && has_type_id(self.sides[def].active_mon().types, dex.type_id("electric"))),
                3 | 4 => !has_type_id(self.sides[def].active_mon().types, dex.type_id("poison"))
                         && !has_type_id(self.sides[def].active_mon().types, dex.type_id("steel")),
                _ => true,
            };
            if ok {
                self.sides[def].active_mon_mut().status = mv.status;
                self.sides[def].active_mon_mut().status_turns = 0;
            }
            return;
        }
        if mv.volatile == 3 && !has_type_id(self.sides[def].active_mon().types, dex.type_id("grass")) {
            self.sides[def].active_mon_mut().leech_seed = true;
        } else if mv.volatile == 6 {
            self.sides[def].active_mon_mut().taunt_turns = 3;
        } else if mv.volatile == 5 {
            self.sides[def].active_mon_mut().encore_turns = 3;
            self.sides[def].active_mon_mut().encore_move = self.sides[def].active_mon().last_move;
        }
        if mv.self_boosts.iter().any(|&x| x != 0) {
            for bi in 0..5 {
                if mv.self_boosts[bi] != 0 {
                    let idx = bi + 1;
                    self.sides[att].active_mon_mut().boosts[idx] = (self.sides[att].active_mon().boosts[idx] + mv.self_boosts[bi]).clamp(-6, 6);
                }
            }
        }
        if mv.force_switch {
            if let Some(bench) = (0..6).find(|&s| s != self.sides[def].active && !self.sides[def].team[s].is_fainted()) {
                self.apply_switch_in(def, bench, dex);
            }
        }
    }

    fn apply_end_of_turn(&mut self, dex: &Dex) {
        // Decrement weather / terrain / trick room / screens
        if self.weather_turns > 0 && self.weather_turns < 255 {
            self.weather_turns -= 1;
            if self.weather_turns == 0 { self.weather = 0; }
        }
        if self.terrain_turns > 0 {
            self.terrain_turns -= 1;
            if self.terrain_turns == 0 { self.terrain = 0; }
        }
        if self.trick_room_turns > 0 { self.trick_room_turns -= 1; }

        for s in 0..2 {
            if self.sides[s].reflect_turns > 0 { self.sides[s].reflect_turns -= 1; }
            if self.sides[s].light_screen_turns > 0 { self.sides[s].light_screen_turns -= 1; }
            if self.sides[s].aurora_veil_turns > 0 { self.sides[s].aurora_veil_turns -= 1; }
            if self.sides[s].tailwind_turns > 0 { self.sides[s].tailwind_turns -= 1; }
            if self.sides[s].wish_turns > 0 {
                self.sides[s].wish_turns -= 1;
                if self.sides[s].wish_turns == 0 {
                    let whp = self.sides[s].wish_hp;
                    self.sides[s].active_mon_mut().heal(whp);
                }
            }

            let mon = self.sides[s].active_mon();
            if mon.is_fainted() { continue; }
            let ab = dex.ability_key(mon.ability_id);
            let it = dex.item_key(mon.item_id);
            let maxhp = mon.stats[HP];

            // Weather chip
            if ab != "magicguard" {
                if self.weather == 3 {
                    let imm = has_type_id(mon.types, dex.type_id("rock"))
                        || has_type_id(mon.types, dex.type_id("ground"))
                        || has_type_id(mon.types, dex.type_id("steel"))
                        || matches!(ab, "sandveil" | "sandrush" | "sandforce" | "overcoat");
                    if !imm {
                        self.sides[s].active_mon_mut().apply_damage((maxhp / 16).max(1), dex, false);
                    }
                } else if self.weather == 4 {
                    let imm = has_type_id(mon.types, dex.type_id("ice")) || matches!(ab, "icebody" | "snowcloak" | "slushrush" | "overcoat");
                    if !imm {
                        self.sides[s].active_mon_mut().apply_damage((maxhp / 16).max(1), dex, false);
                    }
                }
            }

            // Leftovers / Black Sludge / Grassy Terrain heal
            if !self.sides[s].active_mon().is_fainted() {
                if it == "leftovers" || (it == "blacksludge" && has_type_id(self.sides[s].active_mon().types, dex.type_id("poison"))) {
                    if self.sides[s].active_mon().cur_hp < maxhp {
                        self.sides[s].active_mon_mut().heal((maxhp / 16).max(1));
                        self.sides[s].active_mon_mut().item_revealed = true;
                    }
                }
                if self.terrain == 2 && self.sides[s].active_mon().is_grounded(dex) {
                    self.sides[s].active_mon_mut().heal((maxhp / 16).max(1));
                }
            }

            // Status damage
            if !self.sides[s].active_mon().is_fainted() && ab != "magicguard" {
                let st = self.sides[s].active_mon().status;
                if st == 1 {
                    let frac = if self.gen >= 7 { 16 } else { 8 };
                    self.sides[s].active_mon_mut().apply_damage((maxhp / frac).max(1), dex, false);
                } else if st == 3 {
                    self.sides[s].active_mon_mut().apply_damage((maxhp / 8).max(1), dex, false);
                } else if st == 4 {
                    let cnt = self.sides[s].active_mon().status_turns.saturating_add(1);
                    self.sides[s].active_mon_mut().status_turns = cnt;
                    let dmg = ((maxhp as u32 * cnt as u32) / 16).max(1) as u16;
                    self.sides[s].active_mon_mut().apply_damage(dmg, dex, false);
                }
            }

            // Leech Seed
            if !self.sides[s].active_mon().is_fainted() && self.sides[s].active_mon().leech_seed && ab != "magicguard" {
                let drained = self.sides[s].active_mon_mut().apply_damage((maxhp / 8).max(1), dex, false);
                self.sides[1 - s].active_mon_mut().heal(drained);
            }

            // Speed Boost
            if !self.sides[s].active_mon().is_fainted() && ab == "speedboost" {
                self.sides[s].active_mon_mut().boosts[SPE] = (self.sides[s].active_mon().boosts[SPE] + 1).clamp(-6, 6);
                self.sides[s].active_mon_mut().ability_revealed = true;
            }

            if self.sides[s].active_mon().taunt_turns > 0 { self.sides[s].active_mon_mut().taunt_turns -= 1; }
            if self.sides[s].active_mon().encore_turns > 0 { self.sides[s].active_mon_mut().encore_turns -= 1; }
        }
    }

    pub fn check_winner(&mut self) {
        let a0 = self.sides[0].alive_count();
        let a1 = self.sides[1].alive_count();
        if a0 == 0 && a1 == 0 {
            self.winner = Some(2);
        } else if a1 == 0 {
            self.winner = Some(0);
        } else if a0 == 0 {
            self.winner = Some(1);
        } else if self.turn >= 200 {
            // Tiebreak by alive count then total HP fraction
            if a0 > a1 { self.winner = Some(0); }
            else if a1 > a0 { self.winner = Some(1); }
            else {
                let h0: f32 = self.sides[0].team.iter().map(|p| p.cur_hp as f32 / p.stats[HP].max(1) as f32).sum();
                let h1: f32 = self.sides[1].team.iter().map(|p| p.cur_hp as f32 / p.stats[HP].max(1) as f32).sum();
                self.winner = Some(if h0 >= h1 { 0 } else { 1 });
            }
        }
    }
}

fn has_type_id(types: [u8; 2], tid: Option<u8>) -> bool {
    tid.map(|t| types[0] == t || types[1] == t).unwrap_or(false)
}

fn is_powder_move(key: &str) -> bool {
    matches!(
        key,
        "spore" | "sleeppowder" | "stunspore" | "poisonpowder" | "ragepowder" | "cottonspore" | "powder" | "magicpowder"
    )
}

fn is_opp_targeted_status(mv: &crate::dex::MoveData) -> bool {
    if matches!(
        mv.key.as_str(),
        "substitute" | "protect" | "detect" | "rest" | "wish" | "trickroom"
            | "shellsmash" | "swordsdance" | "dragondance" | "nastyplot" | "calmmind"
            | "bulkup" | "agility" | "rockpolish" | "irondefense" | "amnesia"
            | "quiverdance" | "tailglow" | "bellydrum" | "workup" | "growth" | "coil" | "honeclaws"
    ) || mv.heal_den > 0
        || mv.weather > 0
        || mv.terrain > 0
        || matches!(mv.side_cond, 5 | 6 | 7 | 8)
    {
        return false;
    }
    mv.status != 0
        || mv.volatile != 0
        || mv.force_switch
        || mv.key == "defog"
        || matches!(mv.side_cond, 1 | 2 | 3 | 4)
        || mv.boosts.iter().any(|&x| x < 0)
}
