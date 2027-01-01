#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

echo "=== LC Battle Helper — Local Setup (Mac/Linux) ==="
if [ ! -d ".venv" ]; then
  python3 -m venv .venv
fi
source .venv/bin/activate
pip install --upgrade pip -q
pip install -q torch numpy scipy fastapi uvicorn httpx maturin

if ! command -v cargo >/dev/null 2>&1; then
  echo "Installing Rust toolchain..."
  curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y -q
  source "$HOME/.cargo/bin/env"
fi

echo "Building Rust lc_sim release engine..."
maturin develop --release --manifest-path engine/Cargo.toml

mkdir -p checkpoints
if [ -f "checkpoints/gen4lc_v2.pt" ]; then
  echo "Found checkpoints/gen4lc_v2.pt (NN v2 + CRN ready!)"
else
  echo "Tip: download gen4lc_v2.pt from Google Drive into checkpoints/gen4lc_v2.pt for NN v2 + CRN mode."
fi

echo ""
echo "Starting LC Battle Helper on http://127.0.0.1:8765 ..."
exec uvicorn server.app:app --host 127.0.0.1 --port 8765
