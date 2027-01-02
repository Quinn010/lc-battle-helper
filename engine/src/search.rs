use crate::battle::{Battle, N_ACTIONS};
use crate::dex::Dex;
use crate::encode::{
    encode_obs_any, heuristic_policy, heuristic_value, EncodedObsAny, GLOBAL_DIM,
    N_IDS_PER_TOKEN, N_IDS_PER_TOKEN_V3, N_TOKENS, N_TOKENS_V3, PAIR_LEN, PAIR_LEN_V3, TOKEN_DIM,
};
use crate::vec_env::StepBatchEx;
use rand::rngs::SmallRng;
use rand::{Rng, SeedableRng};
use rayon::prelude::*;

#[allow(dead_code)]
pub struct MatrixResult {
    /// Flattened [n_ours * n_theirs] mean heuristic value for `side`
    pub values: Vec<f32>,
    /// Flattened [n_ours * n_theirs * worlds] individual leaf states (if requested for neural eval)
    pub leaf_obs: Vec<EncodedObsAny>,
    /// Shape metadata
    pub n_ours: usize,
    pub n_theirs: usize,
    pub n_worlds: usize,
}

/// Evaluate `(our_acts x opp_acts)` payoff matrix across sampled `worlds` in parallel using Rayon.
/// Each cell is averaged across `rollouts_per_world` RNG seeds for variance reduction.
#[allow(clippy::too_many_arguments)]
pub fn evaluate_matrix(
    worlds: &[Battle],
    side: usize,
    our_acts: &[u8],
    their_acts: &[u8],
    dex: &Dex,
    rollouts_per_world: usize,
    seed: u64,
    collect_obs: bool,
    obs_version: u8,
    opp_type: u8,
) -> MatrixResult {
    let n_o = our_acts.len();
    let n_t = their_acts.len();
    let n_w = worlds.len();
    let rpw = rollouts_per_world.max(1);

    let cells: Vec<(f32, Vec<EncodedObsAny>)> = (0..(n_o * n_t))
        .into_par_iter()
        .map(|idx| {
            let oi = idx / n_t;
            let ti = idx % n_t;
            let a_our = our_acts[oi];
            let a_opp = their_acts[ti];
            let mut rng = SmallRng::seed_from_u64(seed.wrapping_add(idx as u64 * 0x9E37_79B9_7F4A_7C15));
            let mut sum_v = 0.0f32;
            let mut count = 0usize;
            let mut obs_vec = if collect_obs { Vec::with_capacity(n_w) } else { Vec::new() };

            for (wi, w) in worlds.iter().enumerate() {
                for r in 0..rpw {
                    let mut b = w.clone();
                    let (a0, a1) = if side == 0 { (a_our, a_opp) } else { (a_opp, a_our) };
                    let (done, _win, _luck) = b.step(a0, a1, dex, &mut rng);
                    if !done && (b.need_switch[0] || b.need_switch[1]) {
                        let s0_act = if b.need_switch[0] { best_replacement(&b, 0, dex) } else { 13 };
                        let s1_act = if b.need_switch[1] { best_replacement(&b, 1, dex) } else { 13 };
                        b.step(s0_act, s1_act, dex, &mut rng);
                    }
                    sum_v += heuristic_value(&b, side, dex);
                    count += 1;
                    if collect_obs && r == 0 && wi < worlds.len() {
                        obs_vec.push(encode_obs_any(&b, side, dex, None, true, obs_version, opp_type));
                    }
                }
            }
            let mean_v = if count > 0 { sum_v / count as f32 } else { 0.5 };
            (mean_v, obs_vec)
        })
        .collect();

    let mut values = Vec::with_capacity(n_o * n_t);
    let mut leaf_obs = Vec::new();
    for (v, obs) in cells {
        values.push(v);
        if collect_obs {
            leaf_obs.extend(obs);
        }
    }
    MatrixResult {
        values,
        leaf_obs,
        n_ours: n_o,
        n_theirs: n_t,
        n_worlds: n_w,
    }
}

#[inline]
fn sample_from_probs(probs: &[f32], legal: &[u8], rng: &mut SmallRng) -> u8 {
    if legal.is_empty() {
        return 13;
    }
    let mut sum = 0.0f32;
    for &a in legal {
        sum += probs.get(a as usize).copied().unwrap_or(0.0).max(0.0);
    }
    if sum <= 0.0 {
        return legal[rng.gen_range(0..legal.len())];
    }
    let mut r = rng.gen::<f32>() * sum;
    for &a in legal {
        r -= probs.get(a as usize).copied().unwrap_or(0.0).max(0.0);
        if r <= 0.0 {
            return a;
        }
    }
    *legal.last().unwrap_or(&13)
}

#[inline]
fn argmax_from_probs(probs: &[f32], legal: &[u8]) -> u8 {
    let mut best_a = legal.first().copied().unwrap_or(13);
    let mut best_p = f32::NEG_INFINITY;
    for &a in legal {
        let p = probs.get(a as usize).copied().unwrap_or(0.0);
        if p > best_p {
            best_p = p;
            best_a = a;
        }
    }
    best_a
}

/// Pure-Rust Common-Random-Numbers (CRN) multi-turn heuristic play-outs.
/// Every candidate action faces the exact same sampled worlds, opening opponent move, and RNG seeds.
pub fn rollout_crn_heuristic(
    worlds: &[Battle],
    side: usize,
    our_acts: &[u8],
    opp_probs: &[f32],
    depth: usize,
    n_futures: usize,
    seed: u64,
    dex: &Dex,
) -> Vec<f32> {
    let n_w = worlds.len().max(1);
    let n_f = n_futures.max(1);
    let max_d = depth.max(1);
    let opp = 1 - side;

    let mut master_rng = SmallRng::seed_from_u64(seed);
    let mut futures: Vec<(usize, u8, Vec<u64>)> = Vec::with_capacity(n_f);
    for f in 0..n_f {
        let wi = f % n_w;
        let opp_legal = worlds[wi].legal_actions(opp, dex);
        let opp_act1 = sample_from_probs(opp_probs, &opp_legal, &mut master_rng);
        let mut t_seeds = Vec::with_capacity(max_d);
        for _ in 0..max_d {
            t_seeds.push(master_rng.gen());
        }
        futures.push((wi, opp_act1, t_seeds));
    }

    our_acts
        .par_iter()
        .map(|&a_our| {
            let mut sum_v = 0.0f32;
            for (wi, opp_act1, t_seeds) in &futures {
                let mut b = worlds[*wi].clone();
                let mut r0 = SmallRng::seed_from_u64(t_seeds[0]);
                let (a0, a1) = if side == 0 { (a_our, *opp_act1) } else { (*opp_act1, a_our) };
                let (done, _, _) = b.step(a0, a1, dex, &mut r0);
                if !done && (b.need_switch[0] || b.need_switch[1]) {
                    let s0 = if b.need_switch[0] {
                        let p0 = heuristic_policy(&b, 0, dex);
                        argmax_from_probs(&p0, &b.legal_actions(0, dex))
                    } else {
                        13
                    };
                    let s1 = if b.need_switch[1] {
                        let p1 = heuristic_policy(&b, 1, dex);
                        argmax_from_probs(&p1, &b.legal_actions(1, dex))
                    } else {
                        13
                    };
                    b.step(s0, s1, dex, &mut r0);
                }

                for &ts in t_seeds.iter().skip(1) {
                    if b.winner.is_some() {
                        break;
                    }
                    let mut rng = SmallRng::seed_from_u64(ts);
                    let p0 = heuristic_policy(&b, 0, dex);
                    let p1 = heuristic_policy(&b, 1, dex);
                    let l0 = b.legal_actions(0, dex);
                    let l1 = b.legal_actions(1, dex);
                    let m0 = sample_from_probs(&p0, &l0, &mut rng);
                    let m1 = sample_from_probs(&p1, &l1, &mut rng);
                    let (d2, _, _) = b.step(m0, m1, dex, &mut rng);
                    if !d2 && (b.need_switch[0] || b.need_switch[1]) {
                        let s0 = if b.need_switch[0] {
                            let sp0 = heuristic_policy(&b, 0, dex);
                            argmax_from_probs(&sp0, &b.legal_actions(0, dex))
                        } else {
                            13
                        };
                        let s1 = if b.need_switch[1] {
                            let sp1 = heuristic_policy(&b, 1, dex);
                            argmax_from_probs(&sp1, &b.legal_actions(1, dex))
                        } else {
                            13
                        };
                        b.step(s0, s1, dex, &mut rng);
                    }
                }
                sum_v += heuristic_value(&b, side, dex);
            }
            sum_v / n_f as f32
        })
        .collect()
}

/// Batched CRN play-out manager for neural multi-turn search with Sequential Halving.
/// Stores `K * F` battles laid out as `[k * F + f]`.
#[allow(dead_code)]
pub struct PlayoutBatch {
    pub battles: Vec<Battle>,
    pub seeds: Vec<u64>,
    pub side: usize,
    pub n_acts: usize,
    pub n_futures: usize,
}

impl PlayoutBatch {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        worlds: &[Battle],
        side: usize,
        our_acts: &[u8],
        opp_acts_per_future: &[u8],
        future_world_indices: &[usize],
        future_seeds: &[u64],
        dex: &Dex,
    ) -> Self {
        let n_k = our_acts.len();
        let n_f = future_seeds.len();
        let n_w = worlds.len().max(1);
        let pairs: Vec<(Battle, u64)> = (0..(n_k * n_f))
            .into_par_iter()
            .map(|idx| {
                let k = idx / n_f;
                let f = idx % n_f;
                let wi = future_world_indices[f] % n_w;
                let a_our = our_acts[k];
                let a_opp = opp_acts_per_future[f];
                let mut b = worlds[wi].clone();
                let mut rng = SmallRng::seed_from_u64(future_seeds[f]);
                let (a0, a1) = if side == 0 { (a_our, a_opp) } else { (a_opp, a_our) };
                let (done, _, _) = b.step(a0, a1, dex, &mut rng);
                if !done && (b.need_switch[0] || b.need_switch[1]) {
                    let s0 = if b.need_switch[0] { best_replacement(&b, 0, dex) } else { 13 };
                    let s1 = if b.need_switch[1] { best_replacement(&b, 1, dex) } else { 13 };
                    b.step(s0, s1, dex, &mut rng);
                }
                // Deterministic post-turn-1 seed keyed only by `f` to preserve CRN across deeper plies
                let next_seed = future_seeds[f].wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                (b, next_seed)
            })
            .collect();

        let mut battles = Vec::with_capacity(n_k * n_f);
        let mut seeds = Vec::with_capacity(n_k * n_f);
        for (b, s) in pairs {
            battles.push(b);
            seeds.push(s);
        }
        Self {
            battles,
            seeds,
            side,
            n_acts: n_k,
            n_futures: n_f,
        }
    }

    pub fn active_indices(&self) -> Vec<usize> {
        self.battles
            .iter()
            .enumerate()
            .filter_map(|(i, b)| if b.winner.is_none() { Some(i) } else { None })
            .collect()
    }

    pub fn encode_active_ex(
        &self,
        side: usize,
        dex: &Dex,
        hidden: bool,
        obs_version: u8,
        opp_type: u8,
    ) -> (Vec<usize>, StepBatchEx) {
        let active = self.active_indices();
        let obs_vec: Vec<_> = active
            .par_iter()
            .map(|&i| encode_obs_any(&self.battles[i], side, dex, None, hidden, obs_version, opp_type))
            .collect();
        let n = active.len();
        let nt = if obs_version >= 3 { N_TOKENS_V3 } else { N_TOKENS };
        let ni = if obs_version >= 3 { N_IDS_PER_TOKEN_V3 } else { N_IDS_PER_TOKEN };
        let pl = if obs_version >= 3 {
            PAIR_LEN_V3
        } else if obs_version == 2 {
            PAIR_LEN
        } else {
            0
        };
        let mut tokens = Vec::with_capacity(n * nt * TOKEN_DIM);
        let mut token_ids = Vec::with_capacity(n * nt * ni);
        let mut global_feats = Vec::with_capacity(n * GLOBAL_DIM);
        let mut action_masks = Vec::with_capacity(n * N_ACTIONS);
        let mut pair_feats = if pl > 0 { Vec::with_capacity(n * pl) } else { Vec::new() };
        for o in obs_vec {
            tokens.extend_from_slice(&o.tokens[..o.n_tokens * TOKEN_DIM]);
            token_ids.extend_from_slice(&o.token_ids[..o.n_tokens * o.n_ids]);
            global_feats.extend_from_slice(&o.global_feats);
            action_masks.extend_from_slice(&o.action_mask);
            if o.pair_len > 0 {
                pair_feats.extend_from_slice(&o.pair_feats[..o.pair_len]);
            }
        }
        (
            active,
            StepBatchEx {
                tokens,
                token_ids,
                global_feats,
                action_masks,
                pair_feats,
            },
        )
    }

    pub fn heuristic_actions_active(&self, side: usize, dex: &Dex) -> Vec<u8> {
        let active = self.active_indices();
        active
            .par_iter()
            .map(|&i| {
                let b = &self.battles[i];
                let p = heuristic_policy(b, side, dex);
                argmax_from_probs(&p, &b.legal_actions(side, dex))
            })
            .collect()
    }

    pub fn step_active(&mut self, acts0: &[u8], acts1: &[u8], dex: &Dex) -> usize {
        let active = self.active_indices();
        let n = active.len();
        let updated: Vec<(usize, Battle, u64)> = (0..n)
            .into_par_iter()
            .map(|pos| {
                let i = active[pos];
                let mut b = self.battles[i].clone();
                let mut rng = SmallRng::seed_from_u64(self.seeds[i]);
                let a0 = acts0.get(pos).copied().unwrap_or(13);
                let a1 = acts1.get(pos).copied().unwrap_or(13);
                let (done, _, _) = b.step(a0, a1, dex, &mut rng);
                if !done && (b.need_switch[0] || b.need_switch[1]) {
                    let s0 = if b.need_switch[0] { best_replacement(&b, 0, dex) } else { 13 };
                    let s1 = if b.need_switch[1] { best_replacement(&b, 1, dex) } else { 13 };
                    b.step(s0, s1, dex, &mut rng);
                }
                let next_seed = self.seeds[i]
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                (i, b, next_seed)
            })
            .collect();
        let mut remaining = 0usize;
        for (i, b, s) in updated {
            if b.winner.is_none() {
                remaining += 1;
            }
            self.battles[i] = b;
            self.seeds[i] = s;
        }
        remaining
    }

    pub fn values(&self, dex: &Dex) -> (Vec<f32>, Vec<bool>) {
        let mut vals = Vec::with_capacity(self.battles.len());
        let mut is_done = Vec::with_capacity(self.battles.len());
        for b in &self.battles {
            if let Some(w) = b.winner {
                is_done.push(true);
                vals.push(if w == 2 {
                    0.5
                } else if w as usize == self.side {
                    1.0
                } else {
                    0.0
                });
            } else {
                is_done.push(false);
                vals.push(heuristic_value(b, self.side, dex));
            }
        }
        (vals, is_done)
    }
}

pub fn best_replacement_pub(b: &Battle, side: usize, dex: &Dex) -> u8 {
    best_replacement(b, side, dex)
}

fn best_replacement(b: &Battle, side: usize, dex: &Dex) -> u8 {
    let acts = b.legal_actions(side, dex);
    if acts.len() == 1 { return acts[0]; }
    let mut best_a = acts[0];
    let mut best_hp = -1.0f32;
    for a in acts {
        if let Some(slot) = b.sides[side].bench_slot_for_action(a as usize) {
            let m = &b.sides[side].team[slot];
            let frac = m.cur_hp as f32 / m.stats[0].max(1) as f32;
            if frac > best_hp {
                best_hp = frac;
                best_a = a;
            }
        }
    }
    best_a
}
