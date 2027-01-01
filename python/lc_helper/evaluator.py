"""
Unified Evaluator interface for LC Battle Helper.
  * HeuristicEvaluator: uses Rust lc_sim LC-tuned policy & value (instant CPU baseline for all 6 gens).
  * NeuralEvaluator: loads trained LCTransformerNet checkpoint (prefers checkpoints/gen{g}lc_v2.pt,
    falls back to checkpoints/gen{g}lc.pt, then HeuristicEvaluator).
    Supports both arch_version=1 (obs_version=1) and arch_version=2 (obs_version=2 with pair_feats).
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
    obs_version: int = 1
    arch_version: int = 0

    def summary(self) -> str:
        return "Heuristic"

    def evaluate_root(self, battle: lc_sim.Battle, side: int, uncertainty: list[float] | None = None) -> tuple[np.ndarray, float, np.ndarray]:
        raise NotImplementedError

    def evaluate_leaves(
        self,
        tokens: list[float],
        token_ids: list[int],
        global_feats: list[float],
        action_masks: list[bool],
        heuristic_vals: list[float],
        pair_feats: np.ndarray | None = None,
    ) -> np.ndarray:
        return np.asarray(heuristic_vals, dtype=np.float64)


class HeuristicEvaluator(Evaluator):
    mode = "heuristic"
    obs_version = 1
    arch_version = 0

    def summary(self) -> str:
        return "Search"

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
        self.obs_version = int(getattr(self.model, "obs_version", 1))
        self.arch_version = int(getattr(self.model, "arch_version", 1))

    def summary(self) -> str:
        return f"NN v{self.arch_version} + CRN"

    @torch.inference_mode()
    def evaluate_root(self, battle: lc_sim.Battle, side: int, uncertainty: list[float] | None = None) -> tuple[np.ndarray, float, np.ndarray]:
        t_pair: torch.Tensor | None = None
        if self.obs_version >= 2:
            tok, ids, gf, mask, pf = battle.encode_v2(side, hidden=True, spread_uncertainty=uncertainty)
            t_pair = torch.tensor(pf, dtype=torch.float32, device=self.device).view(1, lc_sim.PAIR_LEN)
        else:
            tok, ids, gf, mask = battle.encode(side, hidden=True, spread_uncertainty=uncertainty)
        t_tok = torch.tensor(tok, dtype=torch.float32, device=self.device).view(1, lc_sim.N_TOKENS, lc_sim.TOKEN_DIM)
        t_ids = torch.tensor(ids, dtype=torch.long, device=self.device).view(1, lc_sim.N_TOKENS, lc_sim.N_IDS_PER_TOKEN)
        t_gf = torch.tensor(gf, dtype=torch.float32, device=self.device).view(1, lc_sim.GLOBAL_DIM)
        t_mask = torch.tensor(mask, dtype=torch.bool, device=self.device).view(1, lc_sim.N_ACTIONS)

        out = self.model(t_tok, t_ids, t_gf, t_mask, pair_feats=t_pair)
        our_p = torch.softmax(out["policy_logits"][0], dim=-1).cpu().numpy().astype(np.float64)
        opp_p = torch.softmax(out["opp_policy_logits"][0], dim=-1).cpu().numpy().astype(np.float64)
        val = float(out["value"][0].item())
        return our_p, val, opp_p

    @torch.inference_mode()
    def evaluate_batch_bytes(
        self,
        raw5: tuple[bytes, bytes, bytes, bytes, bytes],
        n: int,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Single batched forward pass over contiguous Rust PyBytes buffers."""
        if n <= 0:
            return (
                np.zeros((0, lc_sim.N_ACTIONS), dtype=np.float64),
                np.zeros((0, lc_sim.N_ACTIONS), dtype=np.float64),
                np.zeros((0,), dtype=np.float64),
            )
        b_tok, b_id, b_gf, b_mask, b_pair = raw5
        t_tok = torch.from_numpy(
            np.frombuffer(b_tok, dtype=np.float32).reshape(n, lc_sim.N_TOKENS, lc_sim.TOKEN_DIM).copy()
        ).to(self.device)
        t_ids = torch.from_numpy(
            np.frombuffer(b_id, dtype=np.int32).reshape(n, lc_sim.N_TOKENS, lc_sim.N_IDS_PER_TOKEN).copy()
        ).to(self.device, dtype=torch.long)
        t_gf = torch.from_numpy(
            np.frombuffer(b_gf, dtype=np.float32).reshape(n, lc_sim.GLOBAL_DIM).copy()
        ).to(self.device)
        t_mask = torch.from_numpy(
            np.frombuffer(b_mask, dtype=np.bool_).reshape(n, lc_sim.N_ACTIONS).copy()
        ).to(self.device)
        t_pair: torch.Tensor | None = None
        if self.obs_version >= 2 and len(b_pair) > 0:
            t_pair = torch.from_numpy(
                np.frombuffer(b_pair, dtype=np.float32).reshape(n, lc_sim.PAIR_LEN).copy()
            ).to(self.device)

        out = self.model(t_tok, t_ids, t_gf, t_mask, pair_feats=t_pair)
        pi_p = torch.softmax(out["policy_logits"], dim=-1).cpu().numpy().astype(np.float64)
        opp_p = torch.softmax(out["opp_policy_logits"], dim=-1).cpu().numpy().astype(np.float64)
        vals = out["value"].cpu().numpy().astype(np.float64)
        return pi_p, opp_p, vals

    @torch.inference_mode()
    def evaluate_leaves(
        self,
        tokens: list[float],
        token_ids: list[int],
        global_feats: list[float],
        action_masks: list[bool],
        heuristic_vals: list[float],
        pair_feats: np.ndarray | None = None,
    ) -> np.ndarray:
        n = len(global_feats) // lc_sim.GLOBAL_DIM
        if n == 0:
            return np.asarray(heuristic_vals, dtype=np.float64)
        t_tok = torch.tensor(tokens, dtype=torch.float32, device=self.device).view(n, lc_sim.N_TOKENS, lc_sim.TOKEN_DIM)
        t_ids = torch.tensor(token_ids, dtype=torch.long, device=self.device).view(n, lc_sim.N_TOKENS, lc_sim.N_IDS_PER_TOKEN)
        t_gf = torch.tensor(global_feats, dtype=torch.float32, device=self.device).view(n, lc_sim.GLOBAL_DIM)
        t_mask = torch.tensor(action_masks, dtype=torch.bool, device=self.device).view(n, lc_sim.N_ACTIONS)
        t_pair = None
        if self.obs_version >= 2 and pair_feats is not None:
            t_pair = torch.from_numpy(np.asarray(pair_feats, dtype=np.float32)).to(self.device).view(n, lc_sim.PAIR_LEN)

        vals = self.model(t_tok, t_ids, t_gf, t_mask, pair_feats=t_pair)["value"].cpu().numpy().astype(np.float64)
        return vals


_EVAL_CACHE: dict[str, Evaluator] = {}


def checkpoint_path_for(fmt: str) -> Path:
    norm = normalize_format(fmt)
    v2 = ROOT / "checkpoints" / f"{norm}_v2.pt"
    if v2.exists():
        return v2
    return ROOT / "checkpoints" / f"{norm}.pt"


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
