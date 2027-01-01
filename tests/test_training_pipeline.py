"""
End-to-end smoke test for the PyTorch training pipeline:
  1. Verifies default LCTransformerNet parameter count (~7-8M, Hog Clanker / Tactigon scale)
  2. Runs compact imitation warm-start -> PPO self-play -> saves checkpoint
  3. Loads checkpoint in NeuralEvaluator
  4. Runs live simultaneous-move analyze_position(..., evaluator=neural_eval)
"""

from __future__ import annotations

import sys
from pathlib import Path

import lc_sim

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "python"))

from lc_helper.evaluator import NeuralEvaluator
from lc_helper.protocol import BattleStateTracker
from lc_helper.search import analyze_position
from training.model import LCTransformerNet
from training.train_imitation import train_imitation
from training.train_ppo import train_ppo


def test_default_model_size_matches_hog_clanker_scale():
    m = LCTransformerNet()
    n_params = m.num_parameters()
    assert 6_000_000 <= n_params <= 10_000_000, f"Unexpected param count: {n_params:,}"


def test_imitation_to_ppo_to_neural_search_smoke(tmp_path: Path):
    imit_ckpt = tmp_path / "gen4lc_imit.pt"
    ppo_ckpt = tmp_path / "gen4lc.pt"

    train_imitation(
        fmt="gen4lc",
        n_envs=8,
        rollout_steps=4,
        epochs=2,
        compact=True,
        device_str="cpu",
        out_path=imit_ckpt,
        seed=1,
    )
    assert imit_ckpt.exists()

    train_ppo(
        fmt="gen4lc",
        n_envs=8,
        rollout_steps=4,
        updates=2,
        compact=True,
        init_ckpt=imit_ckpt,
        out_path=ppo_ckpt,
        device_str="cpu",
        seed=2,
    )
    assert ppo_ckpt.exists()

    # Load into NeuralEvaluator and run live search
    ne = NeuralEvaluator("gen4lc", ppo_ckpt, device="cpu")
    tr = BattleStateTracker("gen4lc", "p1")
    tr.apply_request({
        "active": [{"moves": [{"move": "Earthquake", "pp": 16}, {"move": "Aerial Ace", "pp": 32}]}],
        "side": {
            "id": "p1",
            "pokemon": [{
                "details": "Gligar, L5",
                "condition": "23/23",
                "active": True,
                "stats": {"atk": 17, "def": 17, "spa": 9, "spd": 13, "spe": 19},
                "moves": ["earthquake", "aerialace"],
                "item": "oranberry",
                "ability": "hypercutter",
            }],
        },
    })
    tr.sync_log([
        "|gen|4",
        "|tier|[Gen 4] LC",
        "|start",
        "|switch|p1a: Gligar|Gligar, L5|23/23",
        "|switch|p2a: Machop|Machop, L5|100/100",
        "|turn|1",
    ])
    res = analyze_position(tr, n_worlds=4, rollouts_per_world=1, evaluator=ne, deepen=False)
    assert res["engine_mode"] == "neural+search"
    assert len(res["actions"]) >= 2
    assert 0.0 <= res["win_pct"] <= 100.0
