use crate::battle::{Battle, N_ACTIONS};
use crate::dex::Dex;
use crate::encode::{encode_observation, heuristic_policy, GLOBAL_DIM, N_IDS_PER_TOKEN, N_TOKENS, TOKEN_DIM};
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

pub struct VecSelfPlayEnv {
    pub battles: Vec<Battle>,
    pub pool: Vec<[crate::battle::Pokemon; 6]>,
    pub rng_seeds: Vec<u64>,
    pub n_envs: usize,
}

impl VecSelfPlayEnv {
    pub fn new(gen: u8, pool: Vec<[crate::battle::Pokemon; 6]>, n_envs: usize, seed: u64) -> Self {
        let mut rng = SmallRng::seed_from_u64(seed);
        let mut battles = Vec::with_capacity(n_envs);
        let mut rng_seeds = Vec::with_capacity(n_envs);
        for _ in 0..n_envs {
            let i0 = rng.gen_range(0..pool.len());
            let i1 = rng.gen_range(0..pool.len());
            battles.push(Battle::new(gen, pool[i0].clone(), pool[i1].clone()));
            rng_seeds.push(rng.gen());
        }
        Self { battles, pool, rng_seeds, n_envs }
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
                    let i0 = rng.gen_range(0..pool.len());
                    let i1 = rng.gen_range(0..pool.len());
                    *b = Battle::new(gen, pool[i0].clone(), pool[i1].clone());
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
                    let i0 = rng.gen_range(0..pool.len());
                    let i1 = rng.gen_range(0..pool.len());
                    *b = Battle::new(gen, pool[i0].clone(), pool[i1].clone());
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
