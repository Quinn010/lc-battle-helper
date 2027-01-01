"""
Unified Evaluator interface for LC Battle Helper.
  * HeuristicEvaluator: uses Rust lc_sim LC-tuned policy & value (instant CPU baseline for all 6 gens).
  * NeuralEvaluator: loads trained LCTransformerNet checkpoint (checkpoints/gen{g}lc.pt) when available,
    falling back gracefully to HeuristicEvaluator if no checkpoint exists yet.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np
import torch

import lc_sim

from .setlib import normalize_format

ROOT = Path(__file__).resolve().parents[2]


class Evaluator:
    mode: str = "heuristic"

    def evaluate_root(self, battle: lc_sim.Battle, side: int, uncertainty: list[float] | None = None) -> tuple[np.ndarray, float, np.ndarray]:
        raise NotImplementedError

    def evaluate_leaves(
        self,
        tokens: list[float],
        token_ids: list[int],
        global_feats: list[float],
        action_masks: list[bool],
        heuristic_vals: list[float],
    ) -> np.ndarray:
        return np.asarray(heuristic_vals, dtype=np.float64)


class HeuristicEvaluator(Evaluator):
    mode = "heuristic"

    def evaluate_root(self, battle: lc_sim.Battle, side: int, uncertainty: list[float] | None = None) -> tuple[np.ndarray, float, np.ndarray]:
        our_p = np.asarray(battle.heuristic_policy(side), dtype=np.float64)
        opp_p = np.asarray(battle.heuristic_policy(1 - side), dtype=np.float64)
        val = float(battle.heuristic_value(side))
        return our_p, val, opp_p


class NeuralEvaluator(Evaluator):
    mode = "neural"

    def __init__(self, fmt: str, ckpt_path: Path, device: str | None = None):
        import sys
        if str(ROOT) not in sys.path:
            sys.path.insert(0, str(ROOT))
        from training.model import load_checkpoint

        self.fmt = normalize_format(fmt)
        self.ckpt_path = ckpt_path
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model, self.meta = load_checkpoint(ckpt_path, device=self.device)
        self.model.eval()

    @torch.no_grad()
    def evaluate_root(self, battle: lc_sim.Battle, side: int, uncertainty: list[float] | None = None) -> tuple[np.ndarray, float, np.ndarray]:
        tok, ids, gf, mask = battle.encode(side, hidden=True, spread_uncertainty=uncertainty)
        t_tok = torch.tensor(tok, dtype=torch.float32, device=self.device).view(1, lc_sim.N_TOKENS, lc_sim.TOKEN_DIM)
        t_ids = torch.tensor(ids, dtype=torch.long, device=self.device).view(1, lc_sim.N_TOKENS, lc_sim.N_IDS_PER_TOKEN)
        t_gf = torch.tensor(gf, dtype=torch.float32, device=self.device).view(1, lc_sim.GLOBAL_DIM)
        t_mask = torch.tensor(mask, dtype=torch.bool, device=self.device).view(1, lc_sim.N_ACTIONS)

        out = self.model(t_tok, t_ids, t_gf, t_mask)
        our_p = torch.softmax(out["policy_logits"][0], dim=-1).cpu().numpy().astype(np.float64)
        opp_p = torch.softmax(out["opp_policy_logits"][0], dim=-1).cpu().numpy().astype(np.float64)
        val = float(out["value"][0].item())
        return our_p, val, opp_p

    @torch.no_grad()
    def evaluate_leaves(
        self,
        tokens: list[float],
        token_ids: list[int],
        global_feats: list[float],
        action_masks: list[bool],
        heuristic_vals: list[float],
    ) -> np.ndarray:
        n = len(global_feats) // lc_sim.GLOBAL_DIM
        if n == 0:
            return np.asarray(heuristic_vals, dtype=np.float64)
        t_tok = torch.tensor(tokens, dtype=torch.float32, device=self.device).view(n, lc_sim.N_TOKENS, lc_sim.TOKEN_DIM)
        t_ids = torch.tensor(token_ids, dtype=torch.long, device=self.device).view(n, lc_sim.N_TOKENS, lc_sim.N_IDS_PER_TOKEN)
        t_gf = torch.tensor(global_feats, dtype=torch.float32, device=self.device).view(n, lc_sim.GLOBAL_DIM)
        t_mask = torch.tensor(action_masks, dtype=torch.bool, device=self.device).view(n, lc_sim.N_ACTIONS)

        vals = self.model(t_tok, t_ids, t_gf, t_mask)["value"].cpu().numpy().astype(np.float64)
        return vals


_EVAL_CACHE: dict[str, Evaluator] = {}


def checkpoint_path_for(fmt: str) -> Path:
    return ROOT / "checkpoints" / f"{normalize_format(fmt)}.pt"


def get_evaluator(fmt: str) -> Evaluator:
    norm = normalize_format(fmt)
    if norm in _EVAL_CACHE:
        return _EVAL_CACHE[norm]
    ckpt = checkpoint_path_for(norm)
    use_neural = ckpt.exists() and os.environ.get("LC_DISABLE_NEURAL", "0") != "1"
    if use_neural:
        try:
            ev: Evaluator = NeuralEvaluator(norm, ckpt)
            _EVAL_CACHE[norm] = ev
            return ev
        except Exception:
            pass
    ev = HeuristicEvaluator()
    _EVAL_CACHE[norm] = ev
    return ev


def reload_evaluator(fmt: str) -> Evaluator:
    norm = normalize_format(fmt)
    _EVAL_CACHE.pop(norm, None)
    return get_evaluator(norm)
