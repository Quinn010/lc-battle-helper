# Training Guide: Hog Clanker-Style Self-Play RL for Gen 3–8 LC

This guide explains how to train strong neural checkpoints (`checkpoints/gen{g}lc.pt`) for all six Little Cup formats in priority order:

**DPP (`gen4lc`) → ADV (`gen3lc`) → BW (`gen5lc`) → ORAS (`gen6lc`) → USUM (`gen7lc`) → SS (`gen8lc`)**

## Architecture (inspired by Hog Clanker, Wolfe_Alt6767, and Tactigon)
- **Simulator**: `lc_sim` (Rust + PyO3 + Rayon), benchmarked at **~19,400 games/sec (~968,000 turns/sec)** on just 4 CPU cores.
- **Network**: `LCTransformerNet` (~7.5M parameters default: `d_model=256`, `n_heads=8`, `n_layers=8`, `d_ff=1024`) over 18 tokens:
  - Tokens 0–5: Our 6 Pokémon
  - Tokens 6–11: Opponent 6 Pokémon (with unrevealed info masked)
  - Tokens 12–15: Active moves with exact precomputed Lv. 5 damage rolls & KO%
  - Token 16: Global weather/terrain/hazards/speed/alive features
  - Token 17: Opponent inferred spread/item/speed uncertainty ranges
- **Heads**:
  - Policy (`[14]`)
  - Opponent-action prediction (`[14]`)
  - HL-Gauss distributional value (`[51]` bins → expected win probability `[0, 1]`)
  - Auxiliary heads: remaining turns, PP pressure, mon survival fate, KO prediction
- **Training Recipe**:
  1. **Imitation warm-start** (`training/train_imitation.py`): learns from the fast LC-tuned Rust heuristic policy on real + synthetic teams.
  2. **PPO self-play** (`training/train_ppo.py`):
     - League + Hall of Fame opponent pool (50% self, 30% past checkpoints, 20% Hall of Fame)
     - KL penalty anchor toward imitation / slow EMA target
     - **Luck-adjusted GAE** subtracting scaled per-turn `luck_delta` from the Rust engine (reduces variance from crits, misses, flinches, freezes)
     - Periodic held-out validation-team evaluation (1/15 split) with automatic plateau LR halving

## Google Colab Pro (Recommended for 200 Compute Units)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Quinn010/lc-battle-helper/blob/main/notebooks/train_colab.ipynb)

- Select **Runtime → Change runtime type → L4 GPU** (~4.5–5.5 CU/hr → ~36–44 hrs on 200 CU).
- Checkpoints, optimizer state, EMA anchor, league/HoF pools, and cached team pools are saved atomically to Google Drive (`/MyDrive/lc-battle-helper/`) every `--save-every` updates.
- If a session disconnects, reopen the notebook and press **Runtime → Run all** — Stage 1 skips automatically if already saved, and Stage 2 resumes from the exact saved PPO update.
- Both `train_imitation.py` and `train_ppo.py` automatically enable **BF16 AMP** on L4/A100 (or **FP16 AMP + GradScaler** on T4) with logits cast to FP32 before masking.

## Quick GPU Training (Vast.ai / RunPod RTX 4090 or 5090)

```bash
git clone https://github.com/Quinn010/lc-battle-helper.git
cd lc-battle-helper
chmod +x scripts/setup_gpu_train.sh
PPO_UPDATES=5000 PPO_ENVS=256 ./scripts/setup_gpu_train.sh
```

Copy the resulting `checkpoints/gen{4,3,5,6,7,8}lc.pt` files back to your local machine's `checkpoints/` directory. The local companion server (`server/app.py`) automatically detects them and switches from `heuristic+search` to **`neural+search`**!

## Estimated Compute Budget
Tactigon trained a strong 7.5M-parameter BW LC bot in ~$45 on a rented RTX 4090. With `lc_sim`'s fast Rust backend and shorter LC game lengths, each generation can reach competitive strength within hours on a single 4090/5090.
