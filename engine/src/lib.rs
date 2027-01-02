mod battle;
mod damage;
mod dex;
mod encode;
mod search;
mod vec_env;

use battle::{Battle, Pokemon, N_ACTIONS};
use damage::{calc_damage_rolls, calc_stat, DamageField};
use dex::{Dex, HP};
use encode::{
    encode_observation, encode_observation_v2, encode_observation_v3, heuristic_policy,
    heuristic_value, GLOBAL_DIM, N_IDS_PER_TOKEN, N_IDS_PER_TOKEN_V3, N_TOKENS, N_TOKENS_V3,
    PAIR_DIM, PAIR_DIM_V3, PAIR_LEN, PAIR_LEN_V3, TOKEN_DIM,
};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyList};
use rand::rngs::SmallRng;
use rand::SeedableRng;
use std::sync::Arc;
use vec_env::{StepBatchEx, VecSelfPlayEnv};

#[inline]
fn slice_as_bytes<T: Copy>(s: &[T]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, std::mem::size_of_val(s)) }
}

#[pyclass(name = "Dex")]
#[derive(Clone)]
pub struct PyDex {
    pub inner: Arc<Dex>,
}

#[pymethods]
impl PyDex {
    #[new]
    fn new(path: &str) -> PyResult<Self> {
        let d = Dex::load(path).map_err(pyo3::exceptions::PyValueError::new_err)?;
        Ok(Self { inner: Arc::new(d) })
    }

    #[getter]
    fn gen(&self) -> u8 {
        self.inner.gen
    }

    #[getter]
    fn num_species(&self) -> usize {
        self.inner.species.len()
    }

    #[getter]
    fn num_moves(&self) -> usize {
        self.inner.moves.len()
    }

    #[getter]
    fn num_items(&self) -> usize {
        self.inner.item_names.len()
    }

    #[getter]
    fn num_abilities(&self) -> usize {
        self.inner.ability_names.len()
    }

    fn species_id(&self, name: &str) -> u16 {
        self.inner.species_id(name)
    }

    fn move_id(&self, name: &str) -> u16 {
        self.inner.move_id(name)
    }

    fn item_id(&self, name: &str) -> u16 {
        self.inner.item_id(name)
    }

    fn ability_id(&self, name: &str) -> u16 {
        self.inner.ability_id(name)
    }

    fn type_eff(&self, atk_type: &str, def_types: Vec<String>) -> f32 {
        let Some(at) = self.inner.type_id(atk_type) else { return 1.0; };
        let mut dt = [255u8; 2];
        for (i, t) in def_types.iter().take(2).enumerate() {
            if let Some(tid) = self.inner.type_id(t) { dt[i] = tid; }
        }
        self.inner.type_eff(at, dt)
    }
}

fn parse_evs_ivs(d: Option<&Bound<'_, PyDict>>, default_val: u8) -> [u8; 6] {
    let mut out = [default_val; 6];
    if let Some(dict) = d {
        for (i, k) in ["hp", "atk", "def", "spa", "spd", "spe"].iter().enumerate() {
            if let Ok(Some(v)) = dict.get_item(k) {
                if let Ok(n) = v.extract::<i32>() {
                    out[i] = n.clamp(0, 255) as u8;
                }
            }
        }
    }
    out
}

fn parse_boosts_dict(d: Option<&Bound<'_, PyDict>>) -> [i8; 6] {
    let mut out = [0i8; 6];
    if let Some(dict) = d {
        for (i, k) in ["atk", "def", "spa", "spd", "spe"].iter().enumerate() {
            if let Ok(Some(v)) = dict.get_item(k) {
                if let Ok(n) = v.extract::<i8>() {
                    out[i + 1] = n.clamp(-6, 6);
                }
            }
        }
    }
    out
}

fn parse_status_code(s: &str) -> u8 {
    match s.to_ascii_lowercase().as_str() {
        "brn" => 1,
        "par" => 2,
        "psn" => 3,
        "tox" => 4,
        "slp" => 5,
        "frz" => 6,
        _ => 0,
    }
}

fn parse_weather_code(s: &str) -> u8 {
    match s.to_ascii_lowercase().as_str() {
        "sun" | "sunnyday" => 1,
        "rain" | "raindance" => 2,
        "sand" | "sandstorm" => 3,
        "hail" | "snow" => 4,
        _ => 0,
    }
}

fn parse_terrain_code(s: &str) -> u8 {
    match s.to_ascii_lowercase().as_str() {
        "electric" | "electricterrain" => 1,
        "grassy" | "grassyterrain" => 2,
        "misty" | "mistyterrain" => 3,
        "psychic" | "psychicterrain" => 4,
        _ => 0,
    }
}

fn parse_pokemon_dict(dex: &Dex, d: &Bound<'_, PyDict>) -> PyResult<Pokemon> {
    let species: String = d.get_item("species")?.map(|x| x.extract()).transpose()?.unwrap_or_default();
    let level: u8 = d.get_item("level")?.map(|x| x.extract()).transpose()?.unwrap_or(5);
    let item: String = d.get_item("item")?.map(|x| x.extract()).transpose()?.unwrap_or_default();
    let ability: String = d.get_item("ability")?.map(|x| x.extract()).transpose()?.unwrap_or_default();
    let nature: String = d.get_item("nature")?.map(|x| x.extract()).transpose()?.unwrap_or_else(|| "Serious".to_string());
    let evs_obj = d.get_item("evs")?.and_then(|x| x.downcast_into::<PyDict>().ok());
    let ivs_obj = d.get_item("ivs")?.and_then(|x| x.downcast_into::<PyDict>().ok());
    let evs = parse_evs_ivs(evs_obj.as_ref(), 0);
    let ivs = parse_evs_ivs(ivs_obj.as_ref(), 31);
    let moves: Vec<String> = d.get_item("moves")?.map(|x| x.extract()).transpose()?.unwrap_or_default();

    let mut mon = Pokemon::from_spec(dex, &species, level, &item, &ability, &nature, evs, ivs, &moves);
    if let Some(hp) = d.get_item("cur_hp")?.map(|x| x.extract::<u16>()).transpose()? {
        mon.cur_hp = hp.min(mon.stats[HP]);
    }
    if let Some(hp_frac) = d.get_item("hp_frac")?.map(|x| x.extract::<f32>()).transpose()? {
        mon.cur_hp = ((mon.stats[HP] as f32 * hp_frac).round() as u16).min(mon.stats[HP]);
    }
    if let Some(st) = d.get_item("status")?.map(|x| x.extract::<String>()).transpose()? {
        mon.status = parse_status_code(&st);
    }
    if let Some(bo) = d.get_item("boosts")?.and_then(|x| x.downcast_into::<PyDict>().ok()) {
        mon.boosts = parse_boosts_dict(Some(&bo));
    }
    if let Some(rev) = d.get_item("revealed")?.map(|x| x.extract::<bool>()).transpose()? {
        mon.revealed = rev;
    }
    if let Some(ft) = d.get_item("first_turn")?.map(|x| x.extract::<bool>()).transpose()? {
        mon.first_turn = ft;
    }
    if let Some(sub) = d.get_item("sub_hp")?.map(|x| x.extract::<u16>()).transpose()? {
        mon.sub_hp = sub;
    }
    if let Some(ls) = d.get_item("leech_seed")?.map(|x| x.extract::<bool>()).transpose()? {
        mon.leech_seed = ls;
    }
    if let Some(ff) = d.get_item("flash_fire")?.map(|x| x.extract::<bool>()).transpose()? {
        mon.flash_fire = ff;
    }
    if let Some(ir) = d.get_item("item_revealed")?.map(|x| x.extract::<bool>()).transpose()? {
        mon.item_revealed = ir;
    }
    if let Some(ar) = d.get_item("ability_revealed")?.map(|x| x.extract::<bool>()).transpose()? {
        mon.ability_revealed = ar;
    }
    Ok(mon)
}

fn parse_team(dex: &Dex, list: &Bound<'_, PyList>) -> PyResult<[Pokemon; 6]> {
    let mut team: Vec<Pokemon> = Vec::with_capacity(6);
    for item in list.iter() {
        let d = item.downcast_into::<PyDict>()?;
        team.push(parse_pokemon_dict(dex, &d)?);
    }
    while team.len() < 6 {
        let mut dummy = Pokemon::from_spec(dex, "", 5, "", "", "Serious", [0; 6], [31; 6], &[]);
        dummy.cur_hp = 0;
        dummy.species_id = 0;
        team.push(dummy);
    }
    Ok([
        team[0].clone(),
        team[1].clone(),
        team[2].clone(),
        team[3].clone(),
        team[4].clone(),
        team[5].clone(),
    ])
}

#[pyfunction(name = "calc_stat")]
#[pyo3(signature = (base, iv=31, ev=0, level=5, nature_mult_10=10, is_hp=false))]
fn py_calc_stat(base: u16, iv: u8, ev: u8, level: u8, nature_mult_10: u8, is_hp: bool) -> u16 {
    calc_stat(base, iv, ev, level, nature_mult_10, is_hp)
}

#[pyfunction(name = "calc_damage_rolls")]
#[pyo3(signature = (dex, attacker, defender, move_name, field=None))]
fn py_calc_damage_rolls(
    dex: &PyDex,
    attacker: &Bound<'_, PyDict>,
    defender: &Bound<'_, PyDict>,
    move_name: &str,
    field: Option<&Bound<'_, PyDict>>,
) -> PyResult<Vec<u16>> {
    let att_p = parse_pokemon_dict(&dex.inner, attacker)?;
    let def_p = parse_pokemon_dict(&dex.inner, defender)?;
    let mut att_dm = att_p.to_damage_mon(&dex.inner);
    let mut def_dm = def_p.to_damage_mon(&dex.inner);
    if dex.inner.gen == 7 {
        if let Some(f) = field {
            if f.get_item("use_z")?.map(|x| x.extract::<bool>()).transpose()?.unwrap_or(false) {
                // handled below
            }
        }
    }
    // Check explicit overrides for cur_hp
    let mut df = DamageField::default();
    if let Some(f) = field {
        if let Some(w) = f.get_item("weather")?.map(|x| x.extract::<String>()).transpose()? {
            df.weather = parse_weather_code(&w);
        }
        if let Some(t) = f.get_item("terrain")?.map(|x| x.extract::<String>()).transpose()? {
            df.terrain = parse_terrain_code(&t);
        }
        df.is_crit = f.get_item("is_crit")?.map(|x| x.extract::<bool>()).transpose()?.unwrap_or(false);
        df.use_z = f.get_item("use_z")?.map(|x| x.extract::<bool>()).transpose()?.unwrap_or(false);
        df.def_reflect = f.get_item("def_reflect")?.map(|x| x.extract::<bool>()).transpose()?.unwrap_or(false);
        df.def_light_screen = f.get_item("def_light_screen")?.map(|x| x.extract::<bool>()).transpose()?.unwrap_or(false);
        df.def_aurora_veil = f.get_item("def_aurora_veil")?.map(|x| x.extract::<bool>()).transpose()?.unwrap_or(false);
    }
    let _ = (&mut att_dm, &mut def_dm);
    let mid = dex.inner.move_id(move_name);
    let rolls = calc_damage_rolls(&dex.inner, &att_dm, &def_dm, mid, &df);
    Ok(rolls.to_vec())
}

#[pyclass(name = "Battle")]
#[derive(Clone)]
pub struct PyBattle {
    pub inner: Battle,
    pub dex: Arc<Dex>,
}

#[pymethods]
impl PyBattle {
    #[new]
    fn new(dex: &PyDex, team0: &Bound<'_, PyList>, team1: &Bound<'_, PyList>) -> PyResult<Self> {
        let t0 = parse_team(&dex.inner, team0)?;
        let t1 = parse_team(&dex.inner, team1)?;
        Ok(Self {
            inner: Battle::new(dex.inner.gen, t0, t1),
            dex: dex.inner.clone(),
        })
    }

    fn set_active(&mut self, side: usize, slot: usize) {
        if side < 2 && slot < 6 {
            self.inner.sides[side].active = slot;
            self.inner.sides[side].team[slot].revealed = true;
        }
    }

    #[pyo3(signature = (weather="", weather_turns=0, terrain="", terrain_turns=0, trick_room_turns=0, turn=1))]
    fn set_field(&mut self, weather: &str, weather_turns: u8, terrain: &str, terrain_turns: u8, trick_room_turns: u8, turn: u16) {
        self.inner.weather = parse_weather_code(weather);
        self.inner.weather_turns = weather_turns;
        self.inner.terrain = parse_terrain_code(terrain);
        self.inner.terrain_turns = terrain_turns;
        self.inner.trick_room_turns = trick_room_turns;
        self.inner.turn = turn;
    }

    #[pyo3(signature = (side, stealth_rock=false, spikes=0, toxic_spikes=0, sticky_web=false, reflect=0, light_screen=0, aurora_veil=0, tailwind=0))]
    fn set_side_conditions(
        &mut self,
        side: usize,
        stealth_rock: bool,
        spikes: u8,
        toxic_spikes: u8,
        sticky_web: bool,
        reflect: u8,
        light_screen: u8,
        aurora_veil: u8,
        tailwind: u8,
    ) {
        if side >= 2 { return; }
        let s = &mut self.inner.sides[side];
        s.stealth_rock = stealth_rock;
        s.spikes = spikes;
        s.toxic_spikes = toxic_spikes;
        s.sticky_web = sticky_web;
        s.reflect_turns = reflect;
        s.light_screen_turns = light_screen;
        s.aurora_veil_turns = aurora_veil;
        s.tailwind_turns = tailwind;
    }

    fn set_need_switch(&mut self, side: usize, val: bool) {
        if side < 2 {
            self.inner.need_switch[side] = val;
        }
    }

    fn legal_actions(&self, side: usize) -> Vec<u8> {
        self.inner.legal_actions(side, &self.dex)
    }

    fn effective_speed(&self, side: usize) -> u32 {
        self.inner.effective_speed(side, &self.dex)
    }

    #[pyo3(signature = (a0, a1, seed=42))]
    fn step(&mut self, a0: u8, a1: u8, seed: u64) -> (bool, Option<u8>, f32) {
        let mut rng = SmallRng::seed_from_u64(seed);
        self.inner.step(a0, a1, &self.dex, &mut rng)
    }

    fn clone_battle(&self) -> Self {
        self.clone()
    }

    fn active_hp(&self, side: usize) -> (u16, u16) {
        let m = self.inner.sides[side].active_mon();
        (m.cur_hp, m.stats[HP])
    }

    fn active_species(&self, side: usize) -> String {
        let sid = self.inner.sides[side].active_mon().species_id as usize;
        self.dex.species.get(sid).map(|s| s.name.clone()).unwrap_or_default()
    }

    #[getter]
    fn turn(&self) -> u16 {
        self.inner.turn
    }

    #[getter]
    fn winner(&self) -> Option<u8> {
        self.inner.winner
    }

    fn heuristic_value(&self, side: usize) -> f32 {
        heuristic_value(&self.inner, side, &self.dex)
    }

    fn heuristic_policy(&self, side: usize) -> Vec<f32> {
        heuristic_policy(&self.inner, side, &self.dex).to_vec()
    }

    #[pyo3(signature = (side, hidden=true, spread_uncertainty=None))]
    fn encode(&self, side: usize, hidden: bool, spread_uncertainty: Option<Vec<f32>>) -> (Vec<f32>, Vec<i32>, Vec<f32>, Vec<bool>) {
        let obs = encode_observation(&self.inner, side, &self.dex, spread_uncertainty.as_deref(), hidden);
        (
            obs.tokens.to_vec(),
            obs.token_ids.to_vec(),
            obs.global_feats.to_vec(),
            obs.action_mask.to_vec(),
        )
    }

    #[pyo3(signature = (side, hidden=true, spread_uncertainty=None))]
    fn encode_v2(&self, side: usize, hidden: bool, spread_uncertainty: Option<Vec<f32>>) -> (Vec<f32>, Vec<i32>, Vec<f32>, Vec<bool>, Vec<f32>) {
        let obs = encode_observation_v2(&self.inner, side, &self.dex, spread_uncertainty.as_deref(), hidden);
        (
            obs.tokens.to_vec(),
            obs.token_ids.to_vec(),
            obs.global_feats.to_vec(),
            obs.action_mask.to_vec(),
            obs.pair_feats.to_vec(),
        )
    }

    #[pyo3(signature = (side, hidden=true, spread_uncertainty=None, opp_type=0))]
    fn encode_v3(
        &self,
        side: usize,
        hidden: bool,
        spread_uncertainty: Option<Vec<f32>>,
        opp_type: u8,
    ) -> (Vec<f32>, Vec<i32>, Vec<f32>, Vec<bool>, Vec<f32>) {
        let obs = encode_observation_v3(&self.inner, side, &self.dex, spread_uncertainty.as_deref(), hidden, opp_type);
        (
            obs.tokens[..obs.n_tokens * TOKEN_DIM].to_vec(),
            obs.token_ids[..obs.n_tokens * obs.n_ids].to_vec(),
            obs.global_feats.to_vec(),
            obs.action_mask.to_vec(),
            obs.pair_feats[..obs.pair_len].to_vec(),
        )
    }

    fn active_bench_slots(&self, side: usize) -> Vec<(u8, usize, String)> {
        let mut out = Vec::new();
        for a in 4..9 {
            if let Some(slot) = self.inner.sides[side].bench_slot_for_action(a) {
                let m = &self.inner.sides[side].team[slot];
                let name = self.dex.species.get(m.species_id as usize).map(|s| s.name.clone()).unwrap_or_default();
                out.push((a as u8, slot, name));
            }
        }
        out
    }

    /// Export full internal battle state as a Python dict (for exact external engine benchmarking, e.g. Foul Play).
    fn snapshot(&self, py: Python<'_>) -> PyResult<Py<PyDict>> {
        let d = PyDict::new(py);
        d.set_item("gen", self.inner.gen)?;
        d.set_item("turn", self.inner.turn)?;
        let weather_str = match self.inner.weather {
            1 => "sunnyday",
            2 => "raindance",
            3 => "sandstorm",
            4 => "hail",
            _ => "none",
        };
        d.set_item("weather", weather_str)?;
        d.set_item("weather_turns", self.inner.weather_turns)?;
        let terrain_str = match self.inner.terrain {
            1 => "electricterrain",
            2 => "grassyterrain",
            3 => "mistyterrain",
            4 => "psychicterrain",
            _ => "none",
        };
        d.set_item("terrain", terrain_str)?;
        d.set_item("terrain_turns", self.inner.terrain_turns)?;
        d.set_item("trick_room_turns", self.inner.trick_room_turns)?;
        d.set_item("winner", self.inner.winner)?;
        d.set_item("need_switch", [self.inner.need_switch[0], self.inner.need_switch[1]])?;

        let sides_list = PyList::empty(py);
        for s_idx in 0..2 {
            let s = &self.inner.sides[s_idx];
            let sd = PyDict::new(py);
            sd.set_item("active", s.active)?;
            sd.set_item("stealth_rock", s.stealth_rock)?;
            sd.set_item("spikes", s.spikes)?;
            sd.set_item("toxic_spikes", s.toxic_spikes)?;
            sd.set_item("sticky_web", s.sticky_web)?;
            sd.set_item("reflect_turns", s.reflect_turns)?;
            sd.set_item("light_screen_turns", s.light_screen_turns)?;
            sd.set_item("aurora_veil_turns", s.aurora_veil_turns)?;
            sd.set_item("tailwind_turns", s.tailwind_turns)?;
            sd.set_item("wish_turns", s.wish_turns)?;
            sd.set_item("wish_hp", s.wish_hp)?;

            let team_list = PyList::empty(py);
            for m in &s.team {
                let md = PyDict::new(py);
                let sp_name = self.dex.species.get(m.species_id as usize).map(|x| x.name.as_str()).unwrap_or("");
                let sp_key = self.dex.species.get(m.species_id as usize).map(|x| x.key.as_str()).unwrap_or("");
                let ab_key = self.dex.ability_key(m.ability_id);
                let it_key = self.dex.item_key(m.item_id);
                let t0 = if m.types[0] != 255 { self.dex.type_key(m.types[0]) } else { "typeless" };
                let t1 = if m.types[1] != 255 { self.dex.type_key(m.types[1]) } else { "typeless" };
                let st_str = match m.status {
                    1 => "burn",
                    2 => "paralyze",
                    3 => "poison",
                    4 => "toxic",
                    5 => "sleep",
                    6 => "freeze",
                    _ => "none",
                };
                md.set_item("species", sp_name)?;
                md.set_item("id", sp_key)?;
                md.set_item("level", m.level)?;
                md.set_item("types", (t0, t1))?;
                md.set_item("cur_hp", m.cur_hp)?;
                md.set_item("max_hp", m.stats[HP])?;
                md.set_item("stats", m.stats)?;
                md.set_item("boosts", m.boosts)?;
                md.set_item("ability", ab_key)?;
                md.set_item("item", it_key)?;
                md.set_item("status", st_str)?;
                md.set_item("status_turns", m.status_turns)?;
                md.set_item("sub_hp", m.sub_hp)?;
                md.set_item("leech_seed", m.leech_seed)?;
                md.set_item("taunt_turns", m.taunt_turns)?;
                md.set_item("encore_turns", m.encore_turns)?;
                md.set_item("confused_turns", m.confused_turns)?;
                md.set_item("choice_lock", m.choice_lock)?;
                let mvs = PyList::empty(py);
                for mi in 0..4 {
                    let mid = m.moves[mi] as usize;
                    if mid > 0 && mid < self.dex.moves.len() {
                        let mvd = PyDict::new(py);
                        mvd.set_item("id", self.dex.moves[mid].key.as_str())?;
                        mvd.set_item("pp", m.pp[mi])?;
                        mvs.append(mvd)?;
                    }
                }
                md.set_item("moves", mvs)?;
                team_list.append(md)?;
            }
            sd.set_item("team", team_list)?;
            sides_list.append(sd)?;
        }
        d.set_item("sides", sides_list)?;
        Ok(d.unbind())
    }
}

#[inline]
fn batch_ex_to_pybytes(
    py: Python<'_>,
    b: &StepBatchEx,
) -> (Py<PyBytes>, Py<PyBytes>, Py<PyBytes>, Py<PyBytes>, Py<PyBytes>) {
    (
        PyBytes::new(py, slice_as_bytes(&b.tokens)).unbind(),
        PyBytes::new(py, slice_as_bytes(&b.token_ids)).unbind(),
        PyBytes::new(py, slice_as_bytes(&b.global_feats)).unbind(),
        PyBytes::new(py, slice_as_bytes(&b.action_masks)).unbind(),
        PyBytes::new(py, slice_as_bytes(&b.pair_feats)).unbind(),
    )
}

#[pyfunction(name = "evaluate_matrix")]
#[pyo3(signature = (worlds, side, our_acts, their_acts, rollouts_per_world=2, seed=42, collect_obs=false, obs_version=1, opp_type=0))]
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn py_evaluate_matrix(
    worlds: Vec<PyBattle>,
    side: usize,
    our_acts: Vec<u8>,
    their_acts: Vec<u8>,
    rollouts_per_world: usize,
    seed: u64,
    collect_obs: bool,
    obs_version: u8,
    opp_type: u8,
) -> (Vec<f32>, Option<(Vec<f32>, Vec<i32>, Vec<f32>, Vec<bool>)>) {
    let dex = worlds[0].dex.clone();
    let raw_worlds: Vec<Battle> = worlds.into_iter().map(|w| w.inner).collect();
    let res = search::evaluate_matrix(
        &raw_worlds, side, &our_acts, &their_acts, &dex, rollouts_per_world, seed, collect_obs, obs_version, opp_type,
    );
    if collect_obs {
        let n = res.leaf_obs.len();
        let nt = if obs_version >= 3 { N_TOKENS_V3 } else { N_TOKENS };
        let ni = if obs_version >= 3 { N_IDS_PER_TOKEN_V3 } else { N_IDS_PER_TOKEN };
        let mut tok = Vec::with_capacity(n * nt * TOKEN_DIM);
        let mut ids = Vec::with_capacity(n * nt * ni);
        let mut gf = Vec::with_capacity(n * GLOBAL_DIM);
        let mut am = Vec::with_capacity(n * N_ACTIONS);
        for o in res.leaf_obs {
            tok.extend_from_slice(&o.tokens[..o.n_tokens * TOKEN_DIM]);
            ids.extend_from_slice(&o.token_ids[..o.n_tokens * o.n_ids]);
            gf.extend_from_slice(&o.global_feats);
            am.extend_from_slice(&o.action_mask);
        }
        (res.values, Some((tok, ids, gf, am)))
    } else {
        (res.values, None)
    }
}

#[pyfunction(name = "evaluate_matrix_ex")]
#[pyo3(signature = (worlds, side, our_acts, their_acts, rollouts_per_world=2, seed=42, collect_obs=false, obs_version=2, opp_type=0))]
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn py_evaluate_matrix_ex(
    py: Python<'_>,
    worlds: Vec<PyBattle>,
    side: usize,
    our_acts: Vec<u8>,
    their_acts: Vec<u8>,
    rollouts_per_world: usize,
    seed: u64,
    collect_obs: bool,
    obs_version: u8,
    opp_type: u8,
) -> (
    Vec<f32>,
    Option<(Py<PyBytes>, Py<PyBytes>, Py<PyBytes>, Py<PyBytes>, Py<PyBytes>)>,
) {
    let dex = worlds[0].dex.clone();
    let raw_worlds: Vec<Battle> = worlds.into_iter().map(|w| w.inner).collect();
    let res = py.allow_threads(|| {
        search::evaluate_matrix(
            &raw_worlds, side, &our_acts, &their_acts, &dex, rollouts_per_world, seed, collect_obs, obs_version, opp_type,
        )
    });
    if collect_obs {
        let n = res.leaf_obs.len();
        let nt = if obs_version >= 3 { N_TOKENS_V3 } else { N_TOKENS };
        let ni = if obs_version >= 3 { N_IDS_PER_TOKEN_V3 } else { N_IDS_PER_TOKEN };
        let pl = if obs_version >= 3 {
            PAIR_LEN_V3
        } else if obs_version == 2 {
            PAIR_LEN
        } else {
            0
        };
        let mut tok = Vec::with_capacity(n * nt * TOKEN_DIM);
        let mut ids = Vec::with_capacity(n * nt * ni);
        let mut gf = Vec::with_capacity(n * GLOBAL_DIM);
        let mut am = Vec::with_capacity(n * N_ACTIONS);
        let mut pf = if pl > 0 { Vec::with_capacity(n * pl) } else { Vec::new() };
        for o in res.leaf_obs {
            tok.extend_from_slice(&o.tokens[..o.n_tokens * TOKEN_DIM]);
            ids.extend_from_slice(&o.token_ids[..o.n_tokens * o.n_ids]);
            gf.extend_from_slice(&o.global_feats);
            am.extend_from_slice(&o.action_mask);
            if o.pair_len > 0 {
                pf.extend_from_slice(&o.pair_feats[..o.pair_len]);
            }
        }
        let bx = StepBatchEx {
            tokens: tok,
            token_ids: ids,
            global_feats: gf,
            action_masks: am,
            pair_feats: pf,
        };
        (res.values, Some(batch_ex_to_pybytes(py, &bx)))
    } else {
        (res.values, None)
    }
}

#[pyfunction(name = "rollout_crn_heuristic")]
#[pyo3(signature = (worlds, side, our_acts, opp_probs, depth=8, n_futures=16, seed=42))]
#[allow(clippy::too_many_arguments)]
fn py_rollout_crn_heuristic(
    py: Python<'_>,
    worlds: Vec<PyBattle>,
    side: usize,
    our_acts: Vec<u8>,
    opp_probs: Vec<f32>,
    depth: usize,
    n_futures: usize,
    seed: u64,
) -> Vec<f32> {
    if worlds.is_empty() || our_acts.is_empty() {
        return Vec::new();
    }
    let dex = worlds[0].dex.clone();
    let raw_worlds: Vec<Battle> = worlds.into_iter().map(|w| w.inner).collect();
    py.allow_threads(|| {
        search::rollout_crn_heuristic(&raw_worlds, side, &our_acts, &opp_probs, depth, n_futures, seed, &dex)
    })
}

#[pyclass(name = "VecSelfPlayEnv")]
pub struct PyVecSelfPlayEnv {
    inner: VecSelfPlayEnv,
    dex: Arc<Dex>,
}

#[pymethods]
impl PyVecSelfPlayEnv {
    #[new]
    #[pyo3(signature = (dex, teams, n_envs=64, seed=42, curriculum_prob=0.0))]
    fn new(
        dex: &PyDex,
        teams: &Bound<'_, PyList>,
        n_envs: usize,
        seed: u64,
        curriculum_prob: f32,
    ) -> PyResult<Self> {
        let mut pool = Vec::with_capacity(teams.len());
        for t in teams.iter() {
            let tl = t.downcast_into::<PyList>()?;
            pool.push(parse_team(&dex.inner, &tl)?);
        }
        Ok(Self {
            inner: VecSelfPlayEnv::new(dex.inner.gen, pool, n_envs, seed, curriculum_prob, Some(&dex.inner)),
            dex: dex.inner.clone(),
        })
    }

    fn vine_fork(&mut self, py: Python<'_>, k: usize) {
        py.allow_threads(|| self.inner.vine_fork(k));
    }

    #[pyo3(signature = (side=0, hidden=true))]
    fn observe(&self, side: usize, hidden: bool) -> (Vec<f32>, Vec<i32>, Vec<f32>, Vec<bool>) {
        let b = self.inner.observe_side(side, &self.dex, hidden);
        (b.tokens, b.token_ids, b.global_feats, b.action_masks)
    }

    #[pyo3(signature = (side=0, hidden=true))]
    fn observe_bytes(&self, py: Python<'_>, side: usize, hidden: bool) -> (Py<PyBytes>, Py<PyBytes>, Py<PyBytes>, Py<PyBytes>) {
        let b = py.allow_threads(|| self.inner.observe_side(side, &self.dex, hidden));
        (
            PyBytes::new(py, slice_as_bytes(&b.tokens)).unbind(),
            PyBytes::new(py, slice_as_bytes(&b.token_ids)).unbind(),
            PyBytes::new(py, slice_as_bytes(&b.global_feats)).unbind(),
            PyBytes::new(py, slice_as_bytes(&b.action_masks)).unbind(),
        )
    }

    #[pyo3(signature = (hidden=true))]
    fn observe_both_bytes(
        &self,
        py: Python<'_>,
        hidden: bool,
    ) -> ((Py<PyBytes>, Py<PyBytes>, Py<PyBytes>, Py<PyBytes>), (Py<PyBytes>, Py<PyBytes>, Py<PyBytes>, Py<PyBytes>)) {
        let (b0, b1) = py.allow_threads(|| {
            let o0 = self.inner.observe_side(0, &self.dex, hidden);
            let o1 = self.inner.observe_side(1, &self.dex, hidden);
            (o0, o1)
        });
        (
            (
                PyBytes::new(py, slice_as_bytes(&b0.tokens)).unbind(),
                PyBytes::new(py, slice_as_bytes(&b0.token_ids)).unbind(),
                PyBytes::new(py, slice_as_bytes(&b0.global_feats)).unbind(),
                PyBytes::new(py, slice_as_bytes(&b0.action_masks)).unbind(),
            ),
            (
                PyBytes::new(py, slice_as_bytes(&b1.tokens)).unbind(),
                PyBytes::new(py, slice_as_bytes(&b1.token_ids)).unbind(),
                PyBytes::new(py, slice_as_bytes(&b1.global_feats)).unbind(),
                PyBytes::new(py, slice_as_bytes(&b1.action_masks)).unbind(),
            ),
        )
    }

    fn heuristic_actions(&self, side: usize) -> Vec<u8> {
        self.inner.heuristic_actions(side, &self.dex)
    }

    #[pyo3(signature = (acts0, acts1, auto_reset=true))]
    fn step_all(&mut self, py: Python<'_>, acts0: Vec<u8>, acts1: Vec<u8>, auto_reset: bool) -> (Vec<f32>, Vec<f32>, Vec<bool>, Vec<i8>) {
        py.allow_threads(|| self.inner.step_all(&acts0, &acts1, &self.dex, auto_reset))
    }

    #[pyo3(signature = (acts0, acts1, auto_reset=true, hidden=true))]
    fn step_and_observe_both_bytes(
        &mut self,
        py: Python<'_>,
        acts0: Vec<u8>,
        acts1: Vec<u8>,
        auto_reset: bool,
        hidden: bool,
    ) -> (
        Vec<f32>,
        Vec<f32>,
        Vec<bool>,
        usize,
        (Py<PyBytes>, Py<PyBytes>, Py<PyBytes>, Py<PyBytes>),
        (Py<PyBytes>, Py<PyBytes>, Py<PyBytes>, Py<PyBytes>),
    ) {
        let (rew, luck, done, fin, b0, b1) =
            py.allow_threads(|| self.inner.step_and_observe_both(&acts0, &acts1, &self.dex, auto_reset, hidden));
        (
            rew,
            luck,
            done,
            fin,
            (
                PyBytes::new(py, slice_as_bytes(&b0.tokens)).unbind(),
                PyBytes::new(py, slice_as_bytes(&b0.token_ids)).unbind(),
                PyBytes::new(py, slice_as_bytes(&b0.global_feats)).unbind(),
                PyBytes::new(py, slice_as_bytes(&b0.action_masks)).unbind(),
            ),
            (
                PyBytes::new(py, slice_as_bytes(&b1.tokens)).unbind(),
                PyBytes::new(py, slice_as_bytes(&b1.token_ids)).unbind(),
                PyBytes::new(py, slice_as_bytes(&b1.global_feats)).unbind(),
                PyBytes::new(py, slice_as_bytes(&b1.action_masks)).unbind(),
            ),
        )
    }

    #[pyo3(signature = (side=0, hidden=true, obs_version=1, opp_type=0))]
    fn observe_bytes_ex(
        &self,
        py: Python<'_>,
        side: usize,
        hidden: bool,
        obs_version: u8,
        opp_type: u8,
    ) -> (Py<PyBytes>, Py<PyBytes>, Py<PyBytes>, Py<PyBytes>, Py<PyBytes>) {
        let b = py.allow_threads(|| self.inner.observe_side_ex(side, &self.dex, hidden, obs_version, opp_type));
        batch_ex_to_pybytes(py, &b)
    }

    #[pyo3(signature = (hidden=true, obs_v0=1, obs_v1=1, opp_type0=0, opp_type1=0))]
    #[allow(clippy::type_complexity)]
    fn observe_both_bytes_ex(
        &self,
        py: Python<'_>,
        hidden: bool,
        obs_v0: u8,
        obs_v1: u8,
        opp_type0: u8,
        opp_type1: u8,
    ) -> (
        (Py<PyBytes>, Py<PyBytes>, Py<PyBytes>, Py<PyBytes>, Py<PyBytes>),
        (Py<PyBytes>, Py<PyBytes>, Py<PyBytes>, Py<PyBytes>, Py<PyBytes>),
    ) {
        let (b0, b1) = py.allow_threads(|| {
            let o0 = self.inner.observe_side_ex(0, &self.dex, hidden, obs_v0, opp_type0);
            let o1 = self.inner.observe_side_ex(1, &self.dex, hidden, obs_v1, opp_type1);
            (o0, o1)
        });
        (batch_ex_to_pybytes(py, &b0), batch_ex_to_pybytes(py, &b1))
    }

    #[pyo3(signature = (acts0, acts1, auto_reset=true, hidden=true, obs_v0=1, obs_v1=1, opp_type0=0, opp_type1=0))]
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn step_and_observe_both_ex_bytes(
        &mut self,
        py: Python<'_>,
        acts0: Vec<u8>,
        acts1: Vec<u8>,
        auto_reset: bool,
        hidden: bool,
        obs_v0: u8,
        obs_v1: u8,
        opp_type0: u8,
        opp_type1: u8,
    ) -> (
        Vec<f32>,
        Vec<f32>,
        Vec<bool>,
        usize,
        Py<PyBytes>,
        Py<PyBytes>,
        (Py<PyBytes>, Py<PyBytes>, Py<PyBytes>, Py<PyBytes>, Py<PyBytes>),
        (Py<PyBytes>, Py<PyBytes>, Py<PyBytes>, Py<PyBytes>, Py<PyBytes>),
    ) {
        let (rew, luck, done, fin, fhps, pact, b0, b1) = py.allow_threads(|| {
            self.inner.step_and_observe_both_ex(
                &acts0, &acts1, &self.dex, auto_reset, hidden, obs_v0, obs_v1, opp_type0, opp_type1,
            )
        });
        (
            rew,
            luck,
            done,
            fin,
            PyBytes::new(py, slice_as_bytes(&fhps)).unbind(),
            PyBytes::new(py, slice_as_bytes(&pact)).unbind(),
            batch_ex_to_pybytes(py, &b0),
            batch_ex_to_pybytes(py, &b1),
        )
    }

    #[pyo3(signature = (side=0, seed=42))]
    fn search_actions(&self, py: Python<'_>, side: usize, seed: u64) -> Vec<u8> {
        py.allow_threads(|| self.inner.search_actions(side, &self.dex, seed))
    }

    #[staticmethod]
    #[pyo3(signature = (dex, teams, n_games=1000, seed=42))]
    fn bench_games(dex: &PyDex, teams: &Bound<'_, PyList>, n_games: usize, seed: u64) -> PyResult<usize> {
        let mut pool = Vec::with_capacity(teams.len());
        for t in teams.iter() {
            let tl = t.downcast_into::<PyList>()?;
            pool.push(parse_team(&dex.inner, &tl)?);
        }
        Ok(VecSelfPlayEnv::bench_games(dex.inner.gen, &pool, &dex.inner, n_games, seed))
    }
}

#[pyclass(name = "PlayoutBatch")]
pub struct PyPlayoutBatch {
    inner: search::PlayoutBatch,
    dex: Arc<Dex>,
}

#[pymethods]
impl PyPlayoutBatch {
    #[new]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        worlds: Vec<PyBattle>,
        side: usize,
        our_acts: Vec<u8>,
        opp_acts_per_future: Vec<u8>,
        future_world_indices: Vec<usize>,
        future_seeds: Vec<u64>,
    ) -> PyResult<Self> {
        if worlds.is_empty() {
            return Err(pyo3::exceptions::PyValueError::new_err("worlds cannot be empty"));
        }
        let dex = worlds[0].dex.clone();
        let raw_worlds: Vec<Battle> = worlds.into_iter().map(|w| w.inner).collect();
        let inner = py.allow_threads(|| {
            search::PlayoutBatch::new(
                &raw_worlds,
                side,
                &our_acts,
                &opp_acts_per_future,
                &future_world_indices,
                &future_seeds,
                &dex,
            )
        });
        Ok(Self { inner, dex })
    }

    fn active_indices(&self) -> Vec<usize> {
        self.inner.active_indices()
    }

    #[pyo3(signature = (side, hidden=true, obs_version=1, opp_type=0))]
    #[allow(clippy::type_complexity)]
    fn encode_active_bytes(
        &self,
        py: Python<'_>,
        side: usize,
        hidden: bool,
        obs_version: u8,
        opp_type: u8,
    ) -> (Vec<usize>, (Py<PyBytes>, Py<PyBytes>, Py<PyBytes>, Py<PyBytes>, Py<PyBytes>)) {
        let (idx, bx) = py.allow_threads(|| self.inner.encode_active_ex(side, &self.dex, hidden, obs_version, opp_type));
        (idx, batch_ex_to_pybytes(py, &bx))
    }

    fn heuristic_actions_active(&self, py: Python<'_>, side: usize) -> Vec<u8> {
        py.allow_threads(|| self.inner.heuristic_actions_active(side, &self.dex))
    }

    fn step_active(&mut self, py: Python<'_>, acts0: Vec<u8>, acts1: Vec<u8>) -> usize {
        py.allow_threads(|| self.inner.step_active(&acts0, &acts1, &self.dex))
    }

    fn values(&self) -> (Vec<f32>, Vec<bool>) {
        self.inner.values(&self.dex)
    }
}

#[pymodule]
fn lc_sim(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyDex>()?;
    m.add_class::<PyBattle>()?;
    m.add_class::<PyVecSelfPlayEnv>()?;
    m.add_class::<PyPlayoutBatch>()?;
    m.add_function(wrap_pyfunction!(py_calc_stat, m)?)?;
    m.add_function(wrap_pyfunction!(py_calc_damage_rolls, m)?)?;
    m.add_function(wrap_pyfunction!(py_evaluate_matrix, m)?)?;
    m.add_function(wrap_pyfunction!(py_evaluate_matrix_ex, m)?)?;
    m.add_function(wrap_pyfunction!(py_rollout_crn_heuristic, m)?)?;
    m.add("N_TOKENS", N_TOKENS)?;
    m.add("TOKEN_DIM", TOKEN_DIM)?;
    m.add("GLOBAL_DIM", GLOBAL_DIM)?;
    m.add("N_IDS_PER_TOKEN", N_IDS_PER_TOKEN)?;
    m.add("N_ACTIONS", N_ACTIONS)?;
    m.add("PAIR_DIM", PAIR_DIM)?;
    m.add("PAIR_LEN", PAIR_LEN)?;
    m.add("N_TOKENS_V3", N_TOKENS_V3)?;
    m.add("N_IDS_PER_TOKEN_V3", N_IDS_PER_TOKEN_V3)?;
    m.add("PAIR_DIM_V3", PAIR_DIM_V3)?;
    m.add("PAIR_LEN_V3", PAIR_LEN_V3)?;
    Ok(())
}
