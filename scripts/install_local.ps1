$ErrorActionPreference = "Stop"
Set-Location (Split-Path -Parent $PSScriptRoot)

Write-Host "=== LC Battle Helper - Local Setup (Windows) ===" -ForegroundColor Cyan
if (-not (Test-Path ".venv")) {
    python -m venv .venv
}
& ".\.venv\Scripts\Activate.ps1"
python -m pip install --upgrade pip -q
pip install -q torch numpy scipy fastapi uvicorn httpx maturin

if (-not (Get-Command cargo -ErrorAction SilentlyContinue)) {
    Write-Host "Rust (cargo) is required. Install from https://rustup.rs and re-run." -ForegroundColor Yellow
    exit 1
}

Write-Host "Building Rust lc_sim release engine..."
maturin develop --release --manifest-path engine/Cargo.toml

New-Item -ItemType Directory -Force -Path "checkpoints" | Out-Null
if (Test-Path "checkpoints\gen4lc_v2.pt") {
    Write-Host "Found checkpoints\gen4lc_v2.pt (NN v2 + CRN ready!)" -ForegroundColor Green
} else {
    Write-Host "Tip: drop gen4lc_v2.pt from Google Drive into checkpoints\gen4lc_v2.pt for NN v2 + CRN mode." -ForegroundColor Yellow
}

Write-Host "Starting LC Battle Helper on http://127.0.0.1:8765 ..."
uvicorn server.app:app --host 127.0.0.1 --port 8765
