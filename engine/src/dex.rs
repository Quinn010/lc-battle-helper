use ahash::AHashMap;
use serde::Deserialize;
use std::fs;
use std::path::Path;

pub const HP: usize = 0;
pub const ATK: usize = 1;
pub const DEF: usize = 2;
pub const SPA: usize = 3;
pub const SPD: usize = 4;
pub const SPE: usize = 5;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Category {
    Physical = 0,
    Special = 1,
    Status = 2,
}

#[derive(Debug, Clone)]
pub struct SpeciesData {
    pub id: u16,
    pub key: String,
    pub name: String,
    pub types: [u8; 2], // 255 = none
    pub base_stats: [u16; 6],
    pub ability_ids: Vec<u16>,
    pub weight_kg: f32,
    pub nfe: bool,
}

#[derive(Debug, Clone)]
pub struct MoveData {
    pub id: u16,
    pub key: String,
    pub name: String,
    pub move_type: u8,
    pub category: Category,
    pub base_power: u16,
    pub accuracy: u8, // 0 = never miss
    pub pp: u8,
    pub priority: i8,
    pub contact: bool,
    pub punch: bool,
    pub sound: bool,
    pub bite: bool,
    pub pulse: bool,
    pub bullet: bool,
    pub protect_flag: bool,
    pub reflectable: bool,
    pub bypass_sub: bool,
    pub recoil_num: u8,
    pub recoil_den: u8,
    pub drain_num: u8,
    pub drain_den: u8,
    pub multihit_min: u8,
    pub multihit_max: u8,
    pub will_crit: bool,
    pub crit_ratio: u8,
    pub status: u8,          // 0=none, 1=brn, 2=par, 3=psn, 4=tox, 5=slp, 6=frz
    pub volatile: u8,        // 0=none, 1=flinch, 2=confusion, 3=leechseed, 4=sub, 5=encore, 6=taunt, 7=protect
    pub boosts: [i8; 7],     // atk, def, spa, spd, spe, acc, eva
    pub self_boosts: [i8; 7],
    pub sec_chance: u8,
    pub sec_status: u8,
    pub sec_volatile: u8,
    pub sec_boosts: [i8; 7],
    pub sec_self_boosts: [i8; 7],
    pub selfdestruct: bool,
    pub self_switch: bool,
    pub force_switch: bool,
    pub ignore_defensive: bool,
    pub ignore_ability: bool,
    pub override_off_stat: u8, // 255=none, else 0..5
    pub override_def_stat: u8, // 255=none, else 0..5
    pub weather: u8,           // 0=none, 1=sun, 2=rain, 3=sand, 4=hail
    pub terrain: u8,           // 0=none, 1=electric, 2=grassy, 3=misty, 4=psychic
    pub side_cond: u8,         // 0=none, 1=sr, 2=spikes, 3=tspikes, 4=stickyweb, 5=reflect, 6=lightscreen, 7=auroraveil, 8=tailwind
    pub heal_num: u8,
    pub heal_den: u8,
    pub fixed_damage: u16,     // 0=normal, 65535=level
    pub z_power: u16,
}

#[derive(Debug, Clone)]
pub struct Dex {
    pub gen: u8,
    pub type_names: Vec<String>,
    pub type_keys: Vec<String>,
    pub type_map: AHashMap<String, u8>,
    pub type_chart: Vec<Vec<f32>>, // [atk][def] -> 0.0, 0.5, 1.0, 2.0
    pub species: Vec<SpeciesData>,
    pub species_map: AHashMap<String, u16>,
    pub moves: Vec<MoveData>,
    pub move_map: AHashMap<String, u16>,
    pub ability_names: Vec<String>,
    pub ability_keys: Vec<String>,
    pub ability_map: AHashMap<String, u16>,
    pub item_names: Vec<String>,
    pub item_keys: Vec<String>,
    pub item_flags: Vec<u8>,
    pub item_map: AHashMap<String, u16>,
    pub item_is_berry: Vec<bool>,
    pub item_is_gem: Vec<bool>,
    pub item_is_z: Vec<bool>,
    pub item_fling_bp: Vec<u16>,
}

// Raw serde structs matching tools/oracle/export_dex.mjs
#[derive(Deserialize)]
struct RawDex {
    gen: u8,
    types: Vec<String>,
    #[serde(rename = "typeChart")]
    type_chart: AHashMap<String, AHashMap<String, f32>>,
    species: AHashMap<String, RawSpecies>,
    moves: AHashMap<String, RawMove>,
    abilities: AHashMap<String, RawSimple>,
    items: AHashMap<String, RawItem>,
}

#[derive(Deserialize)]
struct RawSimple {
    name: String,
}

#[derive(Deserialize)]
struct RawFling {
    #[serde(rename = "basePower", default)]
    base_power: u16,
}

#[derive(Deserialize)]
struct RawItem {
    name: String,
    #[serde(default)]
    fling: Option<RawFling>,
    #[serde(rename = "isBerry", default)]
    is_berry: bool,
    #[serde(rename = "isGem", default)]
    is_gem: bool,
    #[serde(rename = "zMove", default)]
    z_move: bool,
}

#[derive(Deserialize)]
struct RawBaseStats {
    hp: u16,
    atk: u16,
    def: u16,
    spa: u16,
    spd: u16,
    spe: u16,
}

#[derive(Deserialize)]
struct RawSpecies {
    name: String,
    types: Vec<String>,
    #[serde(rename = "baseStats")]
    base_stats: RawBaseStats,
    abilities: AHashMap<String, String>,
    #[serde(default)]
    weightkg: f32,
    #[serde(default)]
    nfe: bool,
}

#[derive(Deserialize)]
struct RawSelf {
    #[serde(default)]
    boosts: Option<AHashMap<String, i8>>,
}

#[derive(Deserialize)]
struct RawSecondary {
    #[serde(default)]
    chance: Option<u8>,
    #[serde(default)]
    status: Option<String>,
    #[serde(rename = "volatileStatus", default)]
    volatile_status: Option<String>,
    #[serde(default)]
    boosts: Option<AHashMap<String, i8>>,
    #[serde(default)]
    self_data: Option<RawSelf>,
}

#[derive(Deserialize)]
struct RawMove {
    name: String,
    #[serde(rename = "type")]
    move_type: String,
    category: String,
    #[serde(rename = "basePower", default)]
    base_power: u16,
    #[serde(default)]
    accuracy: Option<u8>,
    #[serde(default)]
    pp: u8,
    #[serde(default)]
    priority: i8,
    #[serde(default)]
    flags: AHashMap<String, u8>,
    #[serde(default)]
    drain: Option<Vec<u8>>,
    #[serde(default)]
    recoil: Option<Vec<u8>>,
    #[serde(default)]
    multihit: Option<serde_json::Value>,
    #[serde(rename = "willCrit", default)]
    will_crit: bool,
    #[serde(rename = "critRatio", default)]
    crit_ratio: u8,
    #[serde(default)]
    status: Option<String>,
    #[serde(rename = "volatileStatus", default)]
    volatile_status: Option<String>,
    #[serde(default)]
    boosts: Option<AHashMap<String, i8>>,
    #[serde(rename = "self", default)]
    self_eff: Option<RawSelf>,
    #[serde(default)]
    secondary: Option<RawSecondary>,
    #[serde(default)]
    selfdestruct: Option<serde_json::Value>,
    #[serde(rename = "selfSwitch", default)]
    self_switch: Option<serde_json::Value>,
    #[serde(rename = "forceSwitch", default)]
    force_switch: bool,
    #[serde(rename = "ignoreDefensive", default)]
    ignore_defensive: bool,
    #[serde(rename = "ignoreAbility", default)]
    ignore_ability: bool,
    #[serde(rename = "overrideOffensiveStat", default)]
    override_off_stat: Option<String>,
    #[serde(rename = "overrideDefensiveStat", default)]
    override_def_stat: Option<String>,
    #[serde(default)]
    weather: Option<String>,
    #[serde(default)]
    terrain: Option<String>,
    #[serde(rename = "sideCondition", default)]
    side_condition: Option<String>,
    #[serde(default)]
    heal: Option<Vec<u8>>,
    #[serde(default)]
    damage: Option<serde_json::Value>,
    #[serde(rename = "zPower", default)]
    z_power: u16,
}

pub fn to_id(s: &str) -> String {
    s.chars()
        .filter(|c| c.is_ascii_alphanumeric())
        .map(|c| c.to_ascii_lowercase())
        .collect()
}

fn parse_status(s: Option<&str>) -> u8 {
    match s {
        Some("brn") => 1,
        Some("par") => 2,
        Some("psn") => 3,
        Some("tox") => 4,
        Some("slp") => 5,
        Some("frz") => 6,
        _ => 0,
    }
}

fn parse_volatile(s: Option<&str>) -> u8 {
    match s {
        Some("flinch") => 1,
        Some("confusion") => 2,
        Some("leechseed") => 3,
        Some("substitute") => 4,
        Some("encore") => 5,
        Some("taunt") => 6,
        Some("protect") => 7,
        _ => 0,
    }
}

fn parse_boosts(map: Option<&AHashMap<String, i8>>) -> [i8; 7] {
    let mut out = [0i8; 7];
    if let Some(m) = map {
        for (k, v) in m {
            match k.as_str() {
                "atk" => out[0] = *v,
                "def" => out[1] = *v,
                "spa" => out[2] = *v,
                "spd" => out[3] = *v,
                "spe" => out[4] = *v,
                "accuracy" => out[5] = *v,
                "evasion" => out[6] = *v,
                _ => {}
            }
        }
    }
    out
}

fn parse_stat_override(s: Option<&str>) -> u8 {
    match s {
        Some("hp") => 0,
        Some("atk") => 1,
        Some("def") => 2,
        Some("spa") => 3,
        Some("spd") => 4,
        Some("spe") => 5,
        _ => 255,
    }
}

fn parse_weather(s: Option<&str>) -> u8 {
    match s.map(|x| x.to_ascii_lowercase()).as_deref() {
        Some("sunnyday") | Some("sun") | Some("harshsunshine") => 1,
        Some("raindance") | Some("rain") | Some("heavyrain") => 2,
        Some("sandstorm") | Some("sand") => 3,
        Some("hail") | Some("snow") => 4,
        _ => 0,
    }
}

fn parse_terrain(s: Option<&str>) -> u8 {
    match s.map(|x| x.to_ascii_lowercase()).as_deref() {
        Some("electricterrain") | Some("electric") => 1,
        Some("grassyterrain") | Some("grassy") => 2,
        Some("mistyterrain") | Some("misty") => 3,
        Some("psychicterrain") | Some("psychic") => 4,
        _ => 0,
    }
}

fn parse_side_cond(s: Option<&str>) -> u8 {
    match s.map(|x| x.to_ascii_lowercase()).as_deref() {
        Some("stealthrock") => 1,
        Some("spikes") => 2,
        Some("toxicspikes") => 3,
        Some("stickyweb") => 4,
        Some("reflect") => 5,
        Some("lightscreen") => 6,
        Some("auroraveil") => 7,
        Some("tailwind") => 8,
        _ => 0,
    }
}

pub fn nature_multipliers(nature: &str) -> [u8; 6] {
    // 9 = 0.9x, 10 = 1.0x, 11 = 1.1x (index 0=hp unused, 1=atk..5=spe)
    let mut m = [10u8; 6];
    match to_id(nature).as_str() {
        "lonely" => { m[ATK] = 11; m[DEF] = 9; }
        "brave" => { m[ATK] = 11; m[SPE] = 9; }
        "adamant" => { m[ATK] = 11; m[SPA] = 9; }
        "naughty" => { m[ATK] = 11; m[SPD] = 9; }
        "bold" => { m[DEF] = 11; m[ATK] = 9; }
        "relaxed" => { m[DEF] = 11; m[SPE] = 9; }
        "impish" => { m[DEF] = 11; m[SPA] = 9; }
        "lax" => { m[DEF] = 11; m[SPD] = 9; }
        "timid" => { m[SPE] = 11; m[ATK] = 9; }
        "hasty" => { m[SPE] = 11; m[DEF] = 9; }
        "jolly" => { m[SPE] = 11; m[SPA] = 9; }
        "naive" => { m[SPE] = 11; m[SPD] = 9; }
        "modest" => { m[SPA] = 11; m[ATK] = 9; }
        "mild" => { m[SPA] = 11; m[DEF] = 9; }
        "quiet" => { m[SPA] = 11; m[SPE] = 9; }
        "rash" => { m[SPA] = 11; m[SPD] = 9; }
        "calm" => { m[SPD] = 11; m[ATK] = 9; }
        "gentle" => { m[SPD] = 11; m[DEF] = 9; }
        "sassy" => { m[SPD] = 11; m[SPE] = 9; }
        "careful" => { m[SPD] = 11; m[SPA] = 9; }
        _ => {}
    }
    m
}

impl Dex {
    pub fn load(path: &str) -> Result<Self, String> {
        let p = Path::new(path);
        let text = fs::read_to_string(p).map_err(|e| format!("Failed reading {}: {}", path, e))?;
        let raw: RawDex = serde_json::from_str(&text).map_err(|e| format!("Invalid dex JSON {}: {}", path, e))?;

        let mut type_names = raw.types;
        type_names.sort();
        let mut type_keys = Vec::with_capacity(type_names.len());
        let mut type_map = AHashMap::new();
        for (i, t) in type_names.iter().enumerate() {
            let tk = to_id(t);
            type_map.insert(tk.clone(), i as u8);
            type_map.insert(t.clone(), i as u8);
            type_keys.push(tk);
        }
        let nt = type_names.len();
        let mut type_chart = vec![vec![1.0f32; nt]; nt];
        for (atk, defs) in &raw.type_chart {
            if let Some(&ai) = type_map.get(&to_id(atk)) {
                for (def, &mult) in defs {
                    if let Some(&di) = type_map.get(&to_id(def)) {
                        type_chart[ai as usize][di as usize] = mult;
                    }
                }
            }
        }

        // Index abilities (0 = none)
        let mut ability_names = vec![String::new()];
        let mut ability_keys = vec![String::new()];
        let mut ability_map = AHashMap::new();
        ability_map.insert(String::new(), 0);
        let mut abil_keys: Vec<String> = raw.abilities.keys().cloned().collect();
        abil_keys.sort();
        for k in abil_keys {
            let id = ability_names.len() as u16;
            let name = raw.abilities[&k].name.clone();
            let ak = to_id(&name);
            ability_map.insert(to_id(&k), id);
            ability_map.insert(ak.clone(), id);
            ability_names.push(name);
            ability_keys.push(ak);
        }

        // Index items (0 = none)
        let mut item_names = vec![String::new()];
        let mut item_keys_vec = vec![String::new()];
        let mut item_flags = vec![0u8];
        let mut item_map = AHashMap::new();
        item_map.insert(String::new(), 0);
        let mut item_is_berry = vec![false];
        let mut item_is_gem = vec![false];
        let mut item_is_z = vec![false];
        let mut item_fling_bp = vec![0u16];
        let mut item_keys: Vec<String> = raw.items.keys().cloned().collect();
        item_keys.sort();
        for k in item_keys {
            let id = item_names.len() as u16;
            let ri = &raw.items[&k];
            let ik = to_id(&ri.name);
            let flag = match ik.as_str() {
                "eviolite" => 1u8,
                "oranberry" => 2u8,
                "berryjuice" => 4u8,
                "choicescarf" => 8u8,
                "lifeorb" => 16u8,
                "focussash" => 32u8,
                "choiceband" | "choicespecs" => 64u8,
                _ => 0u8,
            };
            item_map.insert(to_id(&k), id);
            item_map.insert(ik.clone(), id);
            item_names.push(ri.name.clone());
            item_keys_vec.push(ik);
            item_flags.push(flag);
            item_is_berry.push(ri.is_berry);
            item_is_gem.push(ri.is_gem);
            item_is_z.push(ri.z_move);
            item_fling_bp.push(ri.fling.as_ref().map(|f| f.base_power).unwrap_or(0));
        }

        // Index species (0 = dummy)
        let mut species = vec![SpeciesData {
            id: 0,
            key: String::new(),
            name: String::new(),
            types: [255, 255],
            base_stats: [50, 50, 50, 50, 50, 50],
            ability_ids: vec![0],
            weight_kg: 10.0,
            nfe: true,
        }];
        let mut species_map = AHashMap::new();
        let mut sp_keys: Vec<String> = raw.species.keys().cloned().collect();
        sp_keys.sort();
        for k in sp_keys {
            let id = species.len() as u16;
            let rs = &raw.species[&k];
            let mut types = [255u8; 2];
            for (ti, tname) in rs.types.iter().take(2).enumerate() {
                if let Some(&tid) = type_map.get(&to_id(tname)) {
                    types[ti] = tid;
                }
            }
            let mut ability_ids = Vec::new();
            for aname in rs.abilities.values() {
                if let Some(&aid) = ability_map.get(&to_id(aname)) {
                    if !ability_ids.contains(&aid) {
                        ability_ids.push(aid);
                    }
                }
            }
            if ability_ids.is_empty() {
                ability_ids.push(0);
            }
            let sp_key = to_id(&rs.name);
            species_map.insert(to_id(&k), id);
            species_map.insert(sp_key.clone(), id);
            species.push(SpeciesData {
                id,
                key: sp_key,
                name: rs.name.clone(),
                types,
                base_stats: [
                    rs.base_stats.hp,
                    rs.base_stats.atk,
                    rs.base_stats.def,
                    rs.base_stats.spa,
                    rs.base_stats.spd,
                    rs.base_stats.spe,
                ],
                ability_ids,
                weight_kg: if rs.weightkg > 0.0 { rs.weightkg } else { 10.0 },
                nfe: rs.nfe,
            });
        }

        // Index moves (0 = none/struggle fallback handled cleanly)
        let mut moves = vec![MoveData {
            id: 0,
            key: String::new(),
            name: String::new(),
            move_type: 0,
            category: Category::Status,
            base_power: 0,
            accuracy: 0,
            pp: 1,
            priority: 0,
            contact: false,
            punch: false,
            sound: false,
            bite: false,
            pulse: false,
            bullet: false,
            protect_flag: false,
            reflectable: false,
            bypass_sub: false,
            recoil_num: 0,
            recoil_den: 0,
            drain_num: 0,
            drain_den: 0,
            multihit_min: 1,
            multihit_max: 1,
            will_crit: false,
            crit_ratio: 1,
            status: 0,
            volatile: 0,
            boosts: [0; 7],
            self_boosts: [0; 7],
            sec_chance: 0,
            sec_status: 0,
            sec_volatile: 0,
            sec_boosts: [0; 7],
            sec_self_boosts: [0; 7],
            selfdestruct: false,
            self_switch: false,
            force_switch: false,
            ignore_defensive: false,
            ignore_ability: false,
            override_off_stat: 255,
            override_def_stat: 255,
            weather: 0,
            terrain: 0,
            side_cond: 0,
            heal_num: 0,
            heal_den: 0,
            fixed_damage: 0,
            z_power: 0,
        }];
        let mut move_map = AHashMap::new();
        move_map.insert(String::new(), 0);
        let mut mv_keys: Vec<String> = raw.moves.keys().cloned().collect();
        mv_keys.sort();
        for k in mv_keys {
            let id = moves.len() as u16;
            let rm = &raw.moves[&k];
            let mtype = *type_map.get(&to_id(&rm.move_type)).unwrap_or(&0);
            let category = match rm.category.as_str() {
                "Physical" => Category::Physical,
                "Special" => Category::Special,
                _ => Category::Status,
            };
            let (mh_min, mh_max) = match &rm.multihit {
                Some(serde_json::Value::Number(n)) => {
                    let v = n.as_u64().unwrap_or(1) as u8;
                    (v, v)
                }
                Some(serde_json::Value::Array(arr)) if arr.len() >= 2 => {
                    let a = arr[0].as_u64().unwrap_or(2) as u8;
                    let b = arr[1].as_u64().unwrap_or(5) as u8;
                    (a, b)
                }
                _ => (1, 1),
            };
            let fixed_damage = match &rm.damage {
                Some(serde_json::Value::Number(n)) => n.as_u64().unwrap_or(0) as u16,
                Some(serde_json::Value::String(s)) if s == "level" => 65535,
                _ => 0,
            };
            let (rec_n, rec_d) = rm.recoil.as_ref().map(|v| if v.len() >= 2 { (v[0], v[1]) } else { (0, 0) }).unwrap_or((0, 0));
            let (dr_n, dr_d) = rm.drain.as_ref().map(|v| if v.len() >= 2 { (v[0], v[1]) } else { (0, 0) }).unwrap_or((0, 0));
            let (hl_n, hl_d) = rm.heal.as_ref().map(|v| if v.len() >= 2 { (v[0], v[1]) } else { (0, 0) }).unwrap_or((0, 0));
            let sec = rm.secondary.as_ref();
            let sd = rm.selfdestruct.as_ref().map(|v| !v.is_null() && v != &serde_json::Value::Bool(false)).unwrap_or(false);
            let ss = rm.self_switch.as_ref().map(|v| !v.is_null() && v != &serde_json::Value::Bool(false)).unwrap_or(false);
            move_map.insert(to_id(&k), id);
            move_map.insert(to_id(&rm.name), id);
            moves.push(MoveData {
                id,
                key: k,
                name: rm.name.clone(),
                move_type: mtype,
                category,
                base_power: rm.base_power,
                accuracy: rm.accuracy.unwrap_or(0),
                pp: if rm.pp > 0 { rm.pp } else { 5 },
                priority: rm.priority,
                contact: rm.flags.contains_key("contact"),
                punch: rm.flags.contains_key("punch"),
                sound: rm.flags.contains_key("sound"),
                bite: rm.flags.contains_key("bite"),
                pulse: rm.flags.contains_key("pulse"),
                bullet: rm.flags.contains_key("bullet"),
                protect_flag: rm.flags.contains_key("protect"),
                reflectable: rm.flags.contains_key("reflectable"),
                bypass_sub: rm.flags.contains_key("bypasssub"),
                recoil_num: rec_n,
                recoil_den: rec_d,
                drain_num: dr_n,
                drain_den: dr_d,
                multihit_min: mh_min,
                multihit_max: mh_max,
                will_crit: rm.will_crit,
                crit_ratio: if rm.crit_ratio > 0 { rm.crit_ratio } else { 1 },
                status: parse_status(rm.status.as_deref()),
                volatile: parse_volatile(rm.volatile_status.as_deref()),
                boosts: parse_boosts(rm.boosts.as_ref()),
                self_boosts: parse_boosts(rm.self_eff.as_ref().and_then(|s| s.boosts.as_ref())),
                sec_chance: sec.and_then(|s| s.chance).unwrap_or(0),
                sec_status: parse_status(sec.and_then(|s| s.status.as_deref())),
                sec_volatile: parse_volatile(sec.and_then(|s| s.volatile_status.as_deref())),
                sec_boosts: parse_boosts(sec.and_then(|s| s.boosts.as_ref())),
                sec_self_boosts: parse_boosts(sec.and_then(|s| s.self_data.as_ref()).and_then(|x| x.boosts.as_ref())),
                selfdestruct: sd,
                self_switch: ss,
                force_switch: rm.force_switch,
                ignore_defensive: rm.ignore_defensive,
                ignore_ability: rm.ignore_ability,
                override_off_stat: parse_stat_override(rm.override_off_stat.as_deref()),
                override_def_stat: parse_stat_override(rm.override_def_stat.as_deref()),
                weather: parse_weather(rm.weather.as_deref()),
                terrain: parse_terrain(rm.terrain.as_deref()),
                side_cond: parse_side_cond(rm.side_condition.as_deref()),
                heal_num: hl_n,
                heal_den: hl_d,
                fixed_damage,
                z_power: rm.z_power,
            });
        }

        Ok(Self {
            gen: raw.gen,
            type_names,
            type_keys,
            type_map,
            type_chart,
            species,
            species_map,
            moves,
            move_map,
            ability_names,
            ability_keys,
            ability_map,
            item_names,
            item_keys: item_keys_vec,
            item_flags,
            item_map,
            item_is_berry,
            item_is_gem,
            item_is_z,
            item_fling_bp,
        })
    }

    #[inline]
    pub fn type_key(&self, id: u8) -> &str {
        self.type_keys.get(id as usize).map(|s| s.as_str()).unwrap_or("")
    }

    #[inline]
    pub fn ability_key(&self, id: u16) -> &str {
        self.ability_keys.get(id as usize).map(|s| s.as_str()).unwrap_or("")
    }

    #[inline]
    pub fn item_key(&self, id: u16) -> &str {
        self.item_keys.get(id as usize).map(|s| s.as_str()).unwrap_or("")
    }

    #[inline]
    pub fn item_flag(&self, id: u16) -> u8 {
        self.item_flags.get(id as usize).copied().unwrap_or(0)
    }

    #[inline]
    pub fn species_key(&self, id: u16) -> &str {
        self.species.get(id as usize).map(|s| s.key.as_str()).unwrap_or("")
    }

    pub fn type_id(&self, name: &str) -> Option<u8> {
        self.type_map.get(&to_id(name)).copied()
    }

    pub fn species_id(&self, name: &str) -> u16 {
        *self.species_map.get(&to_id(name)).unwrap_or(&0)
    }

    pub fn move_id(&self, name: &str) -> u16 {
        *self.move_map.get(&to_id(name)).unwrap_or(&0)
    }

    pub fn ability_id(&self, name: &str) -> u16 {
        *self.ability_map.get(&to_id(name)).unwrap_or(&0)
    }

    pub fn item_id(&self, name: &str) -> u16 {
        *self.item_map.get(&to_id(name)).unwrap_or(&0)
    }

    pub fn type_eff(&self, atk_type: u8, def_types: [u8; 2]) -> f32 {
        let ai = atk_type as usize;
        if ai >= self.type_chart.len() {
            return 1.0;
        }
        let mut m = 1.0f32;
        for &dt in &def_types {
            if dt != 255 && (dt as usize) < self.type_chart[ai].len() {
                m *= self.type_chart[ai][dt as usize];
            }
        }
        m
    }
}
