# LC Battle Helper (Gen 3–8 Little Cup)

A live Pokémon Showdown battle assistant, ultra-fast Rust Gen 3–8 LC simulator, Bayesian Lv. 5 spread/set inference engine, simultaneous-move equilibrium search, Replay Reviewer, and Hog Clanker / Wolfe_Alt6767 / Tactigon-grade PyTorch PPO self-play pipeline.

**Format Priority Order:**
`DPP (gen4lc)` → `ADV (gen3lc)` → `BW (gen5lc)` → `ORAS (gen6lc)` → `USUM (gen7lc)` → `SS (gen8lc)`

---

## Features

- **Ultra-fast Rust Simulator (`engine/` → `lc_sim`)**
  - PyO3 + Rayon bindings compiled in release mode.
  - **167/167 (100.0%) exact roll-for-roll match** against `@smogon/calc` across Gen 4, Gen 3, Gen 5, Gen 6, Gen 7, and Gen 8 LC (including Gen 3 type-based Physical/Special split & type-item ordering, Gen 4 cartridge type precedence & Life Orb/Sand SpD, Gen 5 Eviolite/Sturdy/Flying Gem Acrobatics, Gen 6 Fairy & Knock Off, Gen 7 Z-Moves & Terrains, Gen 8 Grassy Glide/Body Press/Heavy-Duty Boots).
  - Benchmarked at **~19,400 games/sec (~968,000 turns/sec)** on 4 CPU cores.
  - Emits per-turn `luck_delta` signals for Hog Clanker-style variance-reduced PPO rewards.
- **Bayesian Lv. 5 Spread / Item / Ability / Move Inference (`python/lc_helper/inference.py`)**
  - Strictly separates **PROVEN** hypotheses (exact elimination using `lc_sim.calc_damage_rolls` and Showdown's exact `ceil(hp/maxhp*100)` 99-cap formula or 48-pixel HP bar) from **POSTERIOR** weights (Smogon LC priors × likelihood).
  - Tracks Life Orb recoil thresholds (19 HP vs 20+ HP), move order / Choice Scarf bounds, berry heals, and unrevealed bench teammate co-occurrence (crucial for no-Team-Preview DPP & ADV LC!).
- **Simultaneous-Move Equilibrium Search (`python/lc_helper/search.py`)**
  - Evaluates `(our actions × opponent replies)` across sampled Bayesian worlds in parallel via Rust, applies **selective 2-ply deepening** on top contending lines, and solves the matrix game via **Regret Matching** for Nash equilibrium percentages, expected win %, worst-case (maximin) win %, and exact Lv. 5 damage roll matrices.
- **Live Browser Overlay (Chrome MV3 Extension & Tampermonkey Userscript)**
  - Draggable, collapsible Shadow-DOM HUD inside `play.pokemonshowdown.com` showing win% bar, ranked moves/switches, Lv. 5 damage & KO%, and live opponent intel.
- **Local Companion Server & Replay Reviewer (`server/app.py`)**
  - Live battle monitor, interactive SVG win-probability curve, and chess-style move grades (`Best`, `Good`, `Inaccuracy`, `Mistake`, `Blunder`) for any Gen 3–8 LC replay URL or raw log.
- **PyTorch PPO Self-Play Pipeline (`training/`)**
  - `LCTransformerNet` (~7.5M parameters default) with HL-Gauss distributional value head, opponent-action prediction head, and Hog Clanker auxiliary heads.
  - Supports imitation warm-start → League/HoF PPO self-play with KL anchor, luck-adjusted GAE, and automatic plateau LR halving.

---

## Quickstart

### 1. Start the Local Companion Server
Drop your trained checkpoint (e.g. `gen4lc_v2.pt` from Google Drive) into `checkpoints/` — the server automatically prefers `*_v2.pt` and enables `NN v2 + CRN` mode!

- **Mac / Linux (1 command):**
  ```bash
  chmod +x scripts/install_local.sh && ./scripts/install_local.sh
  ```
- **Windows (PowerShell):**
  ```powershell
  powershell -ExecutionPolicy Bypass -File scripts\install_local.ps1
  ```
  *(After first setup, double-click `scripts\run_helper.bat` anytime.)*

Open **http://127.0.0.1:8765** for the **Live Monitor**, **Play vs Gen 4 LC Bot Arena** (with hidden-info **Coach Hint**), and **Replay Reviewer**.

### 2. Install Live Overlay on Pokémon Showdown
- **Chrome Extension (Recommended):**
  1. Go to `chrome://extensions` and enable **Developer mode**.
  2. Click **Load unpacked** and select `extension/`.
  3. Open any Gen 3–8 LC battle on `https://play.pokemonshowdown.com`.
- **Tampermonkey / Violentmonkey Userscript:**
  Install `userscript/lc-battle-helper.user.js`.

Both route requests through background/GM permissions to `http://127.0.0.1:8765/api/analyze` so HTTPS Showdown pages never hit mixed-content blocks.

### 3. Train Neural Checkpoints (Optional, GPU Recommended)
The live helper works out of the box with `heuristic+search` on CPU for all 6 LC formats. To train strong neural checkpoints on **Google Colab Pro (L4 GPU recommended)** with automatic Google Drive save & resume:

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Quinn010/lc-battle-helper/blob/main/notebooks/train_colab.ipynb)

Or on a rented RTX 4090 / 5090 (Vast.ai / RunPod):

```bash
chmod +x scripts/setup_gpu_train.sh
PPO_UPDATES=5000 PPO_ENVS=256 ./scripts/setup_gpu_train.sh
```

See [docs/TRAINING_GUIDE.md](docs/TRAINING_GUIDE.md) for full details. Drop trained checkpoints into `checkpoints/gen{4,3,5,6,7,8}lc.pt` and the server automatically upgrades to `neural+search`.

---

## Repository Layout

| Path | Description |
|---|---|
| `engine/` | Rust `lc_sim` simulator, Gen 3–8 Lv. 5 damage math, parallel matrix search, `VecSelfPlayEnv` |
| `python/lc_helper/` | `setlib.py`, `inference.py`, `protocol.py`, `evaluator.py`, `search.py` |
| `training/` | `LCTransformerNet`, imitation warm-start, luck-adjusted PPO self-play trainer |
| `server/` | FastAPI companion server & dark-mode web dashboard / Replay Reviewer |
| `extension/` | Chrome MV3 extension (`MAIN` hook + background relay + Shadow-DOM HUD) |
| `userscript/` | Standalone Tampermonkey/Violentmonkey userscript |
| `tools/oracle/` | Node `@smogon/calc`, `@pkmn/dex`, `@pkmn/sim` ground-truth oracles & dex exporter |
| `scripts/` | Smogon LC data fetcher, Showdown replay team scraper, GPU training launcher |
| `data/` | Exported Gen 3–8 dex JSONs, compacted Smogon LC sets/stats, replay+synth team pools |
| `tests/` | Damage oracle (167/167), engine mechanics & benchmark, inference, search, training, server tests |

---

## Running Tests

```bash
source .venv/bin/activate
pytest tests/ -v
```

## Responsible Use
Designed for team testing, game review, practice, and AI research in niche Little Cup formats. Do not use live assistance to cheat in rated ladder or tournament games.
