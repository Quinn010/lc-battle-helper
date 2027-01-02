use crate::battle::{Battle, N_ACTIONS};
use crate::dex::{Dex, HP};
use crate::encode::{
    encode_obs_any, encode_observation, heuristic_policy, heuristic_value, GLOBAL_DIM,
    N_IDS_PER_TOKEN, N_IDS_PER_TOKEN_V3, N_TOKENS, N_TOKENS_V3, PAIR_LEN, PAIR_LEN_V3, TOKEN_DIM,
};
use rand::rngs::SmallRng;
use rand::{Rng, SeedableRng};
use rayon::prelude::*;

#[allow(dead_code)]
pub struct StepBatch {
    pub tokens: Vec<f32>,         // [N, 18, 64]
    pub token_ids: Vec<i32>,      // [N, 18, 6]
    pub global_feats: Vec<f32>,   // [N, 48]
    pub action_masks: Vec<bool>,  // [N, 14]
    pub rewards: Vec<f32>,        // [N]
    pub luck_deltas: Vec<f32>,    // [N]
    pub dones: Vec<bool>,         // [N]
    pub winners: Vec<i8>,         // [N] (-1=ongoing, 0, 1, 2=tie)
    pub turns: Vec<u16>,          // [N]
}

pub struct StepBatchEx {
    pub tokens: Vec<f32>,         // [N, n_tokens, 64]
    pub token_ids: Vec<i32>,      // [N, n_tokens, n_ids]
    pub global_feats: Vec<f32>,   // [N, 48]
    pub action_masks: Vec<bool>,  // [N, 14]
    pub pair_feats: Vec<f32>,     // [N, pair_len]
}

pub struct VecSelfPlayEnv {
    pub battles: Vec<Battle>,
    pub pool: Vec<[crate::battle::Pokemon; 6]>,
    pub rng_seeds: Vec<u64>,
    pub n_envs: usize,
    pub curriculum_prob: f32,
}

#[inline]
fn sample_heuristic_action(b: &Battle, side: usize, dex: &Dex, rng: &mut SmallRng) -> u8 {
    let probs = heuristic_policy(b, side, dex);
    let r: f32 = rng.gen();
    let mut acc = 0.0;
    for (a, &p) in probs.iter().enumerate() {
        acc += p;
        if r <= acc && p > 0.0 {
            return a as u8;
        }
    }
    b.legal_actions(side, dex).first().copied().unwrap_or(13)
}

#[inline]
fn reset_battle_with_curriculum(
    gen: u8,
    pool: &[[crate::battle::Pokemon; 6]],
    dex: Option<&Dex>,
    curriculum_prob: f32,
    rng: &mut SmallRng,
) -> Battle {
    let i0 = rng.gen_range(0..pool.len());
    let i1 = rng.gen_range(0..pool.len());
    let fresh = Battle::new(gen, pool[i0].clone(), pool[i1].clone());
    if curriculum_prob <= 0.0 {
        return fresh;
    }
    let Some(d) = dex else {
        return fresh;
    };
    if rng.gen::<f32>() >= curriculum_prob {
        return fresh;
    }
    let mut b = fresh.clone();
    let n_ff = rng.gen_range(6..=20);
    for _ in 0..n_ff {
        if b.winner.is_some() {
            return fresh;
        }
        let a0 = if b.need_switch[0] {
            crate::search::best_replacement_pub(&b, 0, d)
        } else {
            sample_heuristic_action(&b, 0, d, rng)
        };
        let a1 = if b.need_switch[1] {
            crate::search::best_replacement_pub(&b, 1, d)
        } else {
            sample_heuristic_action(&b, 1, d, rng)
        };
        let (done, _, _) = b.step(a0, a1, d, rng);
        if done {
            return fresh;
        }
    }
    if b.winner.is_some() { fresh } else { b }
}

impl VecSelfPlayEnv {
    pub fn new(
        gen: u8,
        pool: Vec<[crate::battle::Pokemon; 6]>,
        n_envs: usize,
        seed: u64,
        curriculum_prob: f32,
        dex: Option<&Dex>,
    ) -> Self {
        let mut rng = SmallRng::seed_from_u64(seed);
        let mut battles = Vec::with_capacity(n_envs);
        let mut rng_seeds = Vec::with_capacity(n_envs);
        for _ in 0..n_envs {
            battles.push(reset_battle_with_curriculum(gen, &pool, dex, curriculum_prob, &mut rng));
            rng_seeds.push(rng.gen());
        }
        Self {
            battles,
            pool,
            rng_seeds,
            n_envs,
            curriculum_prob,
        }
    }

    /// ChangClef "Vine" copied-battle branching: clone every group's parent battle & RNG seed
    /// across `k` consecutive env slots so multiple actions share the exact same board & CRN futures.
    pub fn vine_fork(&mut self, k: usize) {
        if k <= 1 || self.n_envs < k || self.n_envs % k != 0 {
            return;
        }
        let n_groups = self.n_envs / k;
        for g in 0..n_groups {
            let base = g * k;
            let parent = self.battles[base].clone();
            let seed = self.rng_seeds[base];
            for j in 1..k {
                self.battles[base + j] = parent.clone();
                self.rng_seeds[base + j] = seed;
            }
        }
    }

    pub fn observe_side(&self, side: usize, dex: &Dex, hidden: bool) -> StepBatch {
        let obs_vec: Vec<_> = self.battles.par_iter().map(|b| encode_observation(b, side, dex, None, hidden)).collect();
        let n = self.n_envs;
        let mut tokens = Vec::with_capacity(n * N_TOKENS * TOKEN_DIM);
        let mut token_ids = Vec::with_capacity(n * N_TOKENS * N_IDS_PER_TOKEN);
        let mut global_feats = Vec::with_capacity(n * GLOBAL_DIM);
        let mut action_masks = Vec::with_capacity(n * N_ACTIONS);
        let mut winners = Vec::with_capacity(n);
        let mut turns = Vec::with_capacity(n);
        for (i, o) in obs_vec.into_iter().enumerate() {
            tokens.extend_from_slice(&o.tokens);
            token_ids.extend_from_slice(&o.token_ids);
            global_feats.extend_from_slice(&o.global_feats);
            action_masks.extend_from_slice(&o.action_mask);
            winners.push(self.battles[i].winner.map(|w| w as i8).unwrap_or(-1));
            turns.push(self.battles[i].turn);
        }
        StepBatch {
            tokens,
            token_ids,
            global_feats,
            action_masks,
            rewards: vec![0.0; n],
            luck_deltas: vec![0.0; n],
            dones: vec![false; n],
            winners,
            turns,
        }
    }

    pub fn heuristic_actions(&self, side: usize, dex: &Dex) -> Vec<u8> {
        self.battles
            .par_iter()
            .zip(self.rng_seeds.par_iter())
            .enumerate()
            .map(|(idx, (b, &sd))| {
                let probs = heuristic_policy(b, side, dex);
                let mut rng = SmallRng::seed_from_u64(sd.wrapping_add(b.turn as u64 * 31 + idx as u64 + side as u64 * 997));
                let r: f32 = rng.gen();
                let mut acc = 0.0;
                for (a, &p) in probs.iter().enumerate() {
                    acc += p;
                    if r <= acc && p > 0.0 {
                        return a as u8;
                    }
                }
                b.legal_actions(side, dex).first().copied().unwrap_or(13)
            })
            .collect()
    }

    pub fn step_all(&mut self, acts0: &[u8], acts1: &[u8], dex: &Dex, auto_reset: bool) -> (Vec<f32>, Vec<f32>, Vec<bool>, Vec<i8>) {
        let pool = &self.pool;
        let gen = self.battles.first().map(|b| b.gen).unwrap_or(4);
        let c_prob = self.curriculum_prob;
        let results: Vec<(f32, f32, bool, i8, u64)> = self
            .battles
            .par_iter_mut()
            .zip(self.rng_seeds.par_iter_mut())
            .enumerate()
            .map(|(i, (b, seed))| {
                let mut rng = SmallRng::seed_from_u64(*seed);
                let (done, win_opt, luck_p0) = b.step(acts0[i], acts1[i], dex, &mut rng);
                let win_i8 = win_opt.map(|w| w as i8).unwrap_or(-1);
                let reward_p0 = match win_opt {
                    Some(0) => 1.0,
                    Some(1) => -1.0,
                    _ => 0.0,
                };
                if done && auto_reset {
                    *b = reset_battle_with_curriculum(gen, pool, Some(dex), c_prob, &mut rng);
                }
                let next_seed = rng.gen();
                *seed = next_seed;
                (reward_p0, luck_p0, done, win_i8, next_seed)
            })
            .collect();

        let n = results.len();
        let mut rewards = Vec::with_capacity(n);
        let mut lucks = Vec::with_capacity(n);
        let mut dones = Vec::with_capacity(n);
        let mut winners = Vec::with_capacity(n);
        for (r, l, d, w, _) in results {
            rewards.push(r);
            lucks.push(l);
            dones.push(d);
            winners.push(w);
        }
        (rewards, lucks, dones, winners)
    }

    /// Fused step + dual-side observation encode in a SINGLE Rayon parallel pass
    /// (keeps each Battle hot in L1/L2 cache and eliminates a second parallel barrier!).
    pub fn step_and_observe_both(
        &mut self,
        acts0: &[u8],
        acts1: &[u8],
        dex: &Dex,
        auto_reset: bool,
        hidden: bool,
    ) -> (Vec<f32>, Vec<f32>, Vec<bool>, usize, StepBatch, StepBatch) {
        let pool = &self.pool;
        let gen = self.battles.first().map(|b| b.gen).unwrap_or(4);
        let n = self.n_envs;
        let c_prob = self.curriculum_prob;

        let results: Vec<(f32, f32, bool, crate::encode::EncodedObs, crate::encode::EncodedObs)> = self
            .battles
            .par_iter_mut()
            .zip(self.rng_seeds.par_iter_mut())
            .enumerate()
            .map(|(i, (b, seed))| {
                let mut rng = SmallRng::seed_from_u64(*seed);
                let (done, win_opt, luck_p0) = b.step(acts0[i], acts1[i], dex, &mut rng);
                let reward_p0 = match win_opt {
                    Some(0) => 1.0,
                    Some(1) => -1.0,
                    _ => 0.0,
                };
                if done && auto_reset {
                    *b = reset_battle_with_curriculum(gen, pool, Some(dex), c_prob, &mut rng);
                }
                *seed = rng.gen();
                let o0 = encode_observation(b, 0, dex, None, hidden);
                let o1 = encode_observation(b, 1, dex, None, hidden);
                (reward_p0, luck_p0, done, o0, o1)
            })
            .collect();

        let mut rewards = Vec::with_capacity(n);
        let mut lucks = Vec::with_capacity(n);
        let mut dones = Vec::with_capacity(n);
        let mut finished = 0usize;

        let mut tok0 = Vec::with_capacity(n * N_TOKENS * TOKEN_DIM);
        let mut id0 = Vec::with_capacity(n * N_TOKENS * N_IDS_PER_TOKEN);
        let mut gf0 = Vec::with_capacity(n * GLOBAL_DIM);
        let mut m0 = Vec::with_capacity(n * N_ACTIONS);

        let mut tok1 = Vec::with_capacity(n * N_TOKENS * TOKEN_DIM);
        let mut id1 = Vec::with_capacity(n * N_TOKENS * N_IDS_PER_TOKEN);
        let mut gf1 = Vec::with_capacity(n * GLOBAL_DIM);
        let mut m1 = Vec::with_capacity(n * N_ACTIONS);

        for (r, l, d, o0, o1) in results {
            rewards.push(r);
            lucks.push(l);
            dones.push(d);
            if d { finished += 1; }
            tok0.extend_from_slice(&o0.tokens);
            id0.extend_from_slice(&o0.token_ids);
            gf0.extend_from_slice(&o0.global_feats);
            m0.extend_from_slice(&o0.action_mask);
            tok1.extend_from_slice(&o1.tokens);
            id1.extend_from_slice(&o1.token_ids);
            gf1.extend_from_slice(&o1.global_feats);
            m1.extend_from_slice(&o1.action_mask);
        }

        let b0 = StepBatch {
            tokens: tok0,
            token_ids: id0,
            global_feats: gf0,
            action_masks: m0,
            rewards: Vec::new(),
            luck_deltas: Vec::new(),
            dones: Vec::new(),
            winners: Vec::new(),
            turns: Vec::new(),
        };
        let b1 = StepBatch {
            tokens: tok1,
            token_ids: id1,
            global_feats: gf1,
            action_masks: m1,
            rewards: Vec::new(),
            luck_deltas: Vec::new(),
            dones: Vec::new(),
            winners: Vec::new(),
            turns: Vec::new(),
        };
        (rewards, lucks, dones, finished, b0, b1)
    }

    /// Observe `side` using `obs_version` (1, 2, or 3) with optional pairwise features and `opp_type`.
    pub fn observe_side_ex(
        &self,
        side: usize,
        dex: &Dex,
        hidden: bool,
        obs_version: u8,
        opp_type: u8,
    ) -> StepBatchEx {
        let obs_vec: Vec<_> = self
            .battles
            .par_iter()
            .map(|b| encode_obs_any(b, side, dex, None, hidden, obs_version, opp_type))
            .collect();
        let n = self.n_envs;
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
        StepBatchEx {
            tokens,
            token_ids,
            global_feats,
            action_masks,
            pair_feats,
        }
    }

    /// Fused step + dual-side encode supporting mixed `obs_v0`/`obs_v1` (1, 2, or 3)
    /// plus exact terminal final HP fractions [N*12] and pre-step active slots [N*2] for `aux_fate`.
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    pub fn step_and_observe_both_ex(
        &mut self,
        acts0: &[u8],
        acts1: &[u8],
        dex: &Dex,
        auto_reset: bool,
        hidden: bool,
        obs_v0: u8,
        obs_v1: u8,
        opp_type0: u8,
        opp_type1: u8,
    ) -> (Vec<f32>, Vec<f32>, Vec<bool>, usize, Vec<f32>, Vec<u8>, StepBatchEx, StepBatchEx) {
        let pool = &self.pool;
        let gen = self.battles.first().map(|b| b.gen).unwrap_or(4);
        let n = self.n_envs;
        let c_prob = self.curriculum_prob;

        let results: Vec<(
            f32,
            f32,
            bool,
            [f32; 12],
            [u8; 2],
            crate::encode::EncodedObsAny,
            crate::encode::EncodedObsAny,
        )> = self
            .battles
            .par_iter_mut()
            .zip(self.rng_seeds.par_iter_mut())
            .enumerate()
            .map(|(i, (b, seed))| {
                let pre_active = [b.sides[0].active as u8, b.sides[1].active as u8];
                let mut rng = SmallRng::seed_from_u64(*seed);
                let (done, win_opt, luck_p0) = b.step(acts0[i], acts1[i], dex, &mut rng);
                let reward_p0 = match win_opt {
                    Some(0) => 1.0,
                    Some(1) => -1.0,
                    _ => 0.0,
                };
                let mut fhp = [0.0f32; 12];
                if done {
                    for s in 0..2 {
                        for k in 0..6 {
                            let m = &b.sides[s].team[k];
                            let mx = m.stats[HP].max(1) as f32;
                            fhp[s * 6 + k] = (m.cur_hp as f32 / mx).clamp(0.0, 1.0);
                        }
                    }
                    if auto_reset {
                        *b = reset_battle_with_curriculum(gen, pool, Some(dex), c_prob, &mut rng);
                    }
                }
                *seed = rng.gen();
                let o0 = encode_obs_any(b, 0, dex, None, hidden, obs_v0, opp_type0);
                let o1 = encode_obs_any(b, 1, dex, None, hidden, obs_v1, opp_type1);
                (reward_p0, luck_p0, done, fhp, pre_active, o0, o1)
            })
            .collect();

        let mut rewards = Vec::with_capacity(n);
        let mut lucks = Vec::with_capacity(n);
        let mut dones = Vec::with_capacity(n);
        let mut final_hps = Vec::with_capacity(n * 12);
        let mut pre_actives = Vec::with_capacity(n * 2);
        let mut finished = 0usize;

        let nt0 = if obs_v0 >= 3 { N_TOKENS_V3 } else { N_TOKENS };
        let ni0 = if obs_v0 >= 3 { N_IDS_PER_TOKEN_V3 } else { N_IDS_PER_TOKEN };
        let pl0 = if obs_v0 >= 3 { PAIR_LEN_V3 } else if obs_v0 == 2 { PAIR_LEN } else { 0 };
        let nt1 = if obs_v1 >= 3 { N_TOKENS_V3 } else { N_TOKENS };
        let ni1 = if obs_v1 >= 3 { N_IDS_PER_TOKEN_V3 } else { N_IDS_PER_TOKEN };
        let pl1 = if obs_v1 >= 3 { PAIR_LEN_V3 } else if obs_v1 == 2 { PAIR_LEN } else { 0 };

        let mut tok0 = Vec::with_capacity(n * nt0 * TOKEN_DIM);
        let mut id0 = Vec::with_capacity(n * nt0 * ni0);
        let mut gf0 = Vec::with_capacity(n * GLOBAL_DIM);
        let mut m0 = Vec::with_capacity(n * N_ACTIONS);
        let mut p0 = if pl0 > 0 { Vec::with_capacity(n * pl0) } else { Vec::new() };

        let mut tok1 = Vec::with_capacity(n * nt1 * TOKEN_DIM);
        let mut id1 = Vec::with_capacity(n * nt1 * ni1);
        let mut gf1 = Vec::with_capacity(n * GLOBAL_DIM);
        let mut m1 = Vec::with_capacity(n * N_ACTIONS);
        let mut p1 = if pl1 > 0 { Vec::with_capacity(n * pl1) } else { Vec::new() };

        for (r, l, d, fhp, pa, o0, o1) in results {
            rewards.push(r);
            lucks.push(l);
            dones.push(d);
            if d {
                finished += 1;
            }
            final_hps.extend_from_slice(&fhp);
            pre_actives.extend_from_slice(&pa);
            tok0.extend_from_slice(&o0.tokens[..o0.n_tokens * TOKEN_DIM]);
            id0.extend_from_slice(&o0.token_ids[..o0.n_tokens * o0.n_ids]);
            gf0.extend_from_slice(&o0.global_feats);
            m0.extend_from_slice(&o0.action_mask);
            if o0.pair_len > 0 {
                p0.extend_from_slice(&o0.pair_feats[..o0.pair_len]);
            }
            tok1.extend_from_slice(&o1.tokens[..o1.n_tokens * TOKEN_DIM]);
            id1.extend_from_slice(&o1.token_ids[..o1.n_tokens * o1.n_ids]);
            gf1.extend_from_slice(&o1.global_feats);
            m1.extend_from_slice(&o1.action_mask);
            if o1.pair_len > 0 {
                p1.extend_from_slice(&o1.pair_feats[..o1.pair_len]);
            }
        }

        let b0 = StepBatchEx {
            tokens: tok0,
            token_ids: id0,
            global_feats: gf0,
            action_masks: m0,
            pair_feats: p0,
        };
        let b1 = StepBatchEx {
            tokens: tok1,
            token_ids: id1,
            global_feats: gf1,
            action_masks: m1,
            pair_feats: p1,
        };
        (rewards, lucks, dones, finished, final_hps, pre_actives, b0, b1)
    }

    /// Fast 1-ply Rust Regret-Matching Search benchmark opponent (Foul-Play-style lookahead).
    pub fn search_actions(&self, side: usize, dex: &Dex, seed: u64) -> Vec<u8> {
        let opp = 1 - side;
        self.battles
            .par_iter()
            .zip(self.rng_seeds.par_iter())
            .enumerate()
            .map(|(idx, (b, &sd))| {
                let our_acts = b.legal_actions(side, dex);
                if our_acts.is_empty() {
                    return 13u8;
                }
                if our_acts.len() == 1 {
                    return our_acts[0];
                }
                let mut opp_acts = b.legal_actions(opp, dex);
                if opp_acts.is_empty() {
                    opp_acts.push(13);
                }
                let opp_probs = heuristic_policy(b, opp, dex);
                opp_acts.sort_by(|&a, &c| {
                    opp_probs[c as usize]
                        .partial_cmp(&opp_probs[a as usize])
                        .unwrap_or(std::cmp::Ordering::Equal)
                });
                opp_acts.truncate(5);

                let n_o = our_acts.len();
                let n_t = opp_acts.len();
                let mut mat = vec![0.5f32; n_o * n_t];
                let base_seed = seed.wrapping_add(sd.wrapping_mul(31)).wrapping_add(idx as u64 * 10007);

                for (oi, &a_our) in our_acts.iter().enumerate() {
                    for (ti, &a_opp) in opp_acts.iter().enumerate() {
                        let mut b2 = b.clone();
                        let mut rng = SmallRng::seed_from_u64(
                            base_seed.wrapping_add((oi * 17 + ti * 3) as u64),
                        );
                        let (a0, a1) = if side == 0 { (a_our, a_opp) } else { (a_opp, a_our) };
                        let (done, _, _) = b2.step(a0, a1, dex, &mut rng);
                        if !done && (b2.need_switch[0] || b2.need_switch[1]) {
                            let s0 = if b2.need_switch[0] {
                                crate::search::best_replacement_pub(&b2, 0, dex)
                            } else {
                                13
                            };
                            let s1 = if b2.need_switch[1] {
                                crate::search::best_replacement_pub(&b2, 1, dex)
                            } else {
                                13
                            };
                            b2.step(s0, s1, dex, &mut rng);
                        }
                        mat[oi * n_t + ti] = heuristic_value(&b2, side, dex);
                    }
                }

                // Inline 20-iter Regret Matching
                let mut r_regret = vec![0.0f32; n_o];
                let mut c_regret = vec![0.0f32; n_t];
                let mut r_sum = vec![0.0f32; n_o];
                let mut r_strat = vec![0.0f32; n_o];
                let mut c_strat = vec![0.0f32; n_t];
                let mut row_ev = vec![0.0f32; n_o];
                let mut col_ev = vec![0.0f32; n_t];

                for _ in 0..20 {
                    let r_pos: f32 = r_regret.iter().map(|&x| x.max(0.0)).sum();
                    if r_pos > 0.0 {
                        for i in 0..n_o {
                            r_strat[i] = r_regret[i].max(0.0) / r_pos;
                        }
                    } else {
                        r_strat.fill(1.0 / n_o as f32);
                    }
                    let c_pos: f32 = c_regret.iter().map(|&x| x.max(0.0)).sum();
                    if c_pos > 0.0 {
                        for j in 0..n_t {
                            c_strat[j] = c_regret[j].max(0.0) / c_pos;
                        }
                    } else {
                        c_strat.fill(1.0 / n_t as f32);
                    }
                    for i in 0..n_o {
                        r_sum[i] += r_strat[i];
                    }
                    for i in 0..n_o {
                        let mut acc = 0.0f32;
                        for j in 0..n_t {
                            acc += mat[i * n_t + j] * c_strat[j];
                        }
                        row_ev[i] = acc;
                    }
                    for j in 0..n_t {
                        let mut acc = 0.0f32;
                        for i in 0..n_o {
                            acc += r_strat[i] * mat[i * n_t + j];
                        }
                        col_ev[j] = acc;
                    }
                    let mut val = 0.0f32;
                    for i in 0..n_o {
                        val += r_strat[i] * row_ev[i];
                    }
                    for i in 0..n_o {
                        r_regret[i] += row_ev[i] - val;
                    }
                    for j in 0..n_t {
                        c_regret[j] += val - col_ev[j];
                    }
                }

                let mut best_i = 0usize;
                let mut best_w = -1.0f32;
                for (i, &w) in r_sum.iter().enumerate() {
                    if w > best_w {
                        best_w = w;
                        best_i = i;
                    }
                }
                our_acts[best_i]
            })
            .collect()
    }

    /// Run `n_games` full random/heuristic playouts in parallel for throughput benchmarking.
    pub fn bench_games(gen: u8, pool: &[[crate::battle::Pokemon; 6]], dex: &Dex, n_games: usize, seed: u64) -> usize {
        (0..n_games)
            .into_par_iter()
            .map(|g| {
                let mut rng = SmallRng::seed_from_u64(seed.wrapping_add(g as u64 * 10007));
                let i0 = rng.gen_range(0..pool.len());
                let i1 = rng.gen_range(0..pool.len());
                let mut b = Battle::new(gen, pool[i0].clone(), pool[i1].clone());
                let mut turns = 0usize;
                while b.winner.is_none() && turns < 100 {
                    let l0 = b.legal_actions(0, dex);
                    let l1 = b.legal_actions(1, dex);
                    let a0 = l0[rng.gen_range(0..l0.len())];
                    let a1 = l1[rng.gen_range(0..l1.len())];
                    b.step(a0, a1, dex, &mut rng);
                    turns += 1;
                }
                turns
            })
            .sum()
    }
}
