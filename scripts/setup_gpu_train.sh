#!/usr/bin/env bash
# Turnkey GPU self-play PPO training script for rented RTX 4090 / 5090 (Vast.ai / RunPod).
# Trains LCTransformerNet (~7.5M params) sequentially:
#   DPP (gen4lc) -> ADV (gen3lc) -> BW (gen5lc) -> ORAS (gen6lc) -> USUM (gen7lc) -> SS (gen8lc)
set -euo pipefail

cd "$(dirname "$0")/.."

echo "=== 1. Installing GPU Python deps & Rust lc_sim ==="
pip install --upgrade pip
pip install -r requirements-gpu.txt
if ! command -v cargo >/dev/null 2>&1; then
  curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y
  source "$HOME/.cargo/env"
fi
rm -rf engine/target/wheels
maturin build --release --manifest-path engine/Cargo.toml --interpreter "$(which python3)" --out engine/target/wheels
pip install --force-reinstall --no-deps engine/target/wheels/lc_sim-*.whl

echo "=== 2. Scraping deeper Showdown LC replay pools ==="
python scripts/scrape_lc_teams.py --pages 5 --max-replays 120 --synth-teams 300

echo "=== 3. Training priority order: DPP -> ADV -> BW -> ORAS -> USUM -> SS ==="
FORMATS=(gen4lc gen3lc gen5lc gen6lc gen7lc gen8lc)
UPDATES="${PPO_UPDATES:-5000}"
N_ENVS="${PPO_ENVS:-256}"

for FMT in "${FORMATS[@]}"; do
  echo "--- [$FMT] Imitation warm-start ---"
  python training/train_imitation.py \
    --format "$FMT" \
    --n-envs "$N_ENVS" \
    --rollout-steps 64 \
    --epochs 6 \
    --device cuda \
    --out "checkpoints/${FMT}_imitation.pt"

  echo "--- [$FMT] PPO self-play (${UPDATES} updates) ---"
  python training/train_ppo.py \
    --format "$FMT" \
    --n-envs "$N_ENVS" \
    --rollout-steps 32 \
    --updates "$UPDATES" \
    --init-ckpt "checkpoints/${FMT}_imitation.pt" \
    --device cuda \
    --out "checkpoints/${FMT}.pt"
done

echo "=== Done! Checkpoints saved in checkpoints/gen{4,3,5,6,7,8}lc.pt ==="
