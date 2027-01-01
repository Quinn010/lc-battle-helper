use crate::battle::Battle;
use crate::dex::Dex;
use crate::encode::{encode_observation, heuristic_value, EncodedObs};
use rand::rngs::SmallRng;
use rand::SeedableRng;
use rayon::prelude::*;

#[allow(dead_code)]
pub struct MatrixResult {
    /// Flattened [n_ours * n_theirs] mean heuristic value for `side`
    pub values: Vec<f32>,
    /// Flattened [n_ours * n_theirs * worlds] individual leaf states (if requested for neural eval)
    pub leaf_obs: Vec<EncodedObs>,
    /// Shape metadata
    pub n_ours: usize,
    pub n_theirs: usize,
    pub n_worlds: usize,
}

/// Evaluate `(our_acts x opp_acts)` payoff matrix across sampled `worlds` in parallel using Rayon.
/// Each cell is averaged across `rollouts_per_world` RNG seeds for variance reduction.
pub fn evaluate_matrix(
    worlds: &[Battle],
    side: usize,
    our_acts: &[u8],
    their_acts: &[u8],
    dex: &Dex,
    rollouts_per_world: usize,
    seed: u64,
    collect_obs: bool,
) -> MatrixResult {
    let n_o = our_acts.len();
    let n_t = their_acts.len();
    let n_w = worlds.len();
    let rpw = rollouts_per_world.max(1);

    let cells: Vec<(f32, Vec<EncodedObs>)> = (0..(n_o * n_t))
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
                        // Greedy safe replacement for immediate evaluation of faint turns
                        let s0_act = if b.need_switch[0] { best_replacement(&b, 0, dex) } else { 13 };
                        let s1_act = if b.need_switch[1] { best_replacement(&b, 1, dex) } else { 13 };
                        b.step(s0_act, s1_act, dex, &mut rng);
                    }
                    sum_v += heuristic_value(&b, side, dex);
                    count += 1;
                    if collect_obs && r == 0 && wi < worlds.len() {
                        obs_vec.push(encode_observation(&b, side, dex, None, true));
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
