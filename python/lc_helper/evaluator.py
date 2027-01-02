"""
Unified Evaluator interface for LC Battle Helper.
  * HeuristicEvaluator: uses Rust lc_sim LC-tuned policy & value (instant CPU baseline for all 6 gens).
  * NeuralEvaluator: loads trained LCTransformerNet checkpoint
    (prefers `{fmt}_v3_swa.pt` -> `{fmt}_v3.pt` -> `{fmt}_v2.pt` -> `{fmt}.pt`, else HeuristicEvaluator).
    Automatically loads optional `{fmt}_human_opp.pt` for opponent-modeled CRN play-outs!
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


def _obs_shapes(obs_version: int) -> tuple[int, int, int, int]:
    if obs_version >= 3:
        return 22, 7, 8, 288
    if obs_version == 2:
        return 18, 6, 4, 144
    return 18, 6, 0, 0


class Evaluator:
    mode: str = "heuristic"
    obs_version: int = 1
    arch_version: int = 0
    has_human_opp: bool = False
    human_opp_model: Any = None

    def summary(self) -> str:
        return "Heuristic"

    def evaluate_root(
        self,
        battle: lc_sim.Battle,
        side: int,
        uncertainty: list[float] | None = None,
        opp_type: int = 0,
    ) -> tuple[np.ndarray, float, np.ndarray]:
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

    def evaluate_root(
        self,
        battle: lc_sim.Battle,
        side: int,
        uncertainty: list[float] | None = None,
        opp_type: int = 0,
    ) -> tuple[np.ndarray, float, np.ndarray]:
        our_p = np.asarray(battle.heuristic_policy(side), dtype=np.float64)
        opp_p = np.asarray(battle.heuristic_policy(1 - side), dtype=np.float64)
        val = float(battle.heuristic_value(side))
        return our_p, val, opp_p


class NeuralEvaluator(Evaluator):
    mode = "neural"

    def __init__(self, fmt: str, ckpt_path: Path, device: str | None = None, human_opp_ckpt: Path | None = None):
        import sys
        if str(ROOT) not in sys.path:
            sys.path.insert(0, str(ROOT))
        from training.model import load_checkpoint

        self.fmt = normalize_format(fmt)
        self.ckpt_path = ckpt_path
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        if self.device.type == "cpu":
            env_t = os.environ.get("LC_CPU_THREADS")
            if env_t:
                try:
                    torch.set_num_threads(max(1, int(env_t)))
                except ValueError:
                    pass
            elif "OMP_NUM_THREADS" not in os.environ:
                target_t = min(max(1, (os.cpu_count() or 2) // 2), 4)
                if torch.get_num_threads() > target_t:
                    torch.set_num_threads(target_t)
        self.model, self.meta = load_checkpoint(ckpt_path, device=self.device)
        self.model.eval()
        self.obs_version = int(getattr(self.model, "obs_version", 1))
        self.arch_version = int(getattr(self.model, "arch_version", 1))

        self.human_opp_model = None
        self.human_obs_version = 3
        self.has_human_opp = False
        h_path = human_opp_ckpt if human_opp_ckpt is not None else human_opp_checkpoint_path_for(self.fmt)
        if h_path is not None and h_path.exists():
            try:
                hm, _h_meta = load_checkpoint(h_path, device=self.device)
                hm.eval()
                self.human_opp_model = hm
                self.human_obs_version = int(getattr(hm, "obs_version", 3))
                self.has_human_opp = True
            except Exception:
                self.human_opp_model = None
                self.has_human_opp = False

    def summary(self) -> str:
        base = f"NN v{self.arch_version} + CRN"
        return f"{base} + HumanOpp" if self.has_human_opp else base

    def _encode_single(
        self,
        battle: lc_sim.Battle,
        side: int,
        obs_version: int,
        uncertainty: list[float] | None = None,
        opp_type: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        nt, ni, _pd, pl = _obs_shapes(obs_version)
        t_pair: torch.Tensor | None = None
        if obs_version >= 3:
            tok, ids, gf, mask, pf = battle.encode_v3(side, hidden=True, spread_uncertainty=uncertainty, opp_type=opp_type)
            t_pair = torch.tensor(pf, dtype=torch.float32, device=self.device).view(1, pl)
        elif obs_version == 2:
            tok, ids, gf, mask, pf = battle.encode_v2(side, hidden=True, spread_uncertainty=uncertainty)
            t_pair = torch.tensor(pf, dtype=torch.float32, device=self.device).view(1, pl)
        else:
            tok, ids, gf, mask = battle.encode(side, hidden=True, spread_uncertainty=uncertainty)
        t_tok = torch.tensor(tok, dtype=torch.float32, device=self.device).view(1, nt, lc_sim.TOKEN_DIM)
        t_ids = torch.tensor(ids, dtype=torch.long, device=self.device).view(1, nt, ni)
        t_gf = torch.tensor(gf, dtype=torch.float32, device=self.device).view(1, lc_sim.GLOBAL_DIM)
        t_mask = torch.tensor(mask, dtype=torch.bool, device=self.device).view(1, lc_sim.N_ACTIONS)
        return t_tok, t_ids, t_gf, t_mask, t_pair

    @torch.inference_mode()
    def evaluate_root(
        self,
        battle: lc_sim.Battle,
        side: int,
        uncertainty: list[float] | None = None,
        opp_type: int = 0,
    ) -> tuple[np.ndarray, float, np.ndarray]:
        t_tok, t_ids, t_gf, t_mask, t_pair = self._encode_single(
            battle, side, self.obs_version, uncertainty=uncertainty, opp_type=opp_type
        )
        out = self.model(t_tok, t_ids, t_gf, t_mask, pair_feats=t_pair)
        our_p = torch.softmax(out["policy_logits"][0], dim=-1).cpu().numpy().astype(np.float64)
        opp_p = torch.softmax(out["opp_policy_logits"][0], dim=-1).cpu().numpy().astype(np.float64)
        val = float(out["value"][0].item())
        return our_p, val, opp_p

    @torch.inference_mode()
    def evaluate_human_opp_root(
        self,
        battle: lc_sim.Battle,
        opp_side: int,
    ) -> np.ndarray | None:
        if self.human_opp_model is None:
            return None
        t_tok, t_ids, t_gf, t_mask, t_pair = self._encode_single(
            battle, opp_side, self.human_obs_version, uncertainty=None, opp_type=0
        )
        out = self.human_opp_model(t_tok, t_ids, t_gf, t_mask, pair_feats=t_pair)
        return torch.softmax(out["policy_logits"][0], dim=-1).cpu().numpy().astype(np.float64)

    def _run_batch_bytes(
        self,
        model: torch.nn.Module,
        obs_version: int,
        raw5: tuple[bytes, bytes, bytes, bytes, bytes],
        n: int,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if n <= 0:
            return (
                np.zeros((0, lc_sim.N_ACTIONS), dtype=np.float64),
                np.zeros((0, lc_sim.N_ACTIONS), dtype=np.float64),
                np.zeros((0,), dtype=np.float64),
            )
        nt, ni, _pd, pl = _obs_shapes(obs_version)
        b_tok, b_id, b_gf, b_mask, b_pair = raw5
        t_tok = torch.from_numpy(
            np.frombuffer(b_tok, dtype=np.float32).reshape(n, nt, lc_sim.TOKEN_DIM).copy()
        ).to(self.device)
        t_ids = torch.from_numpy(
            np.frombuffer(b_id, dtype=np.int32).reshape(n, nt, ni).copy()
        ).to(self.device, dtype=torch.long)
        t_gf = torch.from_numpy(
            np.frombuffer(b_gf, dtype=np.float32).reshape(n, lc_sim.GLOBAL_DIM).copy()
        ).to(self.device)
        t_mask = torch.from_numpy(
            np.frombuffer(b_mask, dtype=np.bool_).reshape(n, lc_sim.N_ACTIONS).copy()
        ).to(self.device)
        t_pair: torch.Tensor | None = None
        if pl > 0 and len(b_pair) > 0:
            t_pair = torch.from_numpy(
                np.frombuffer(b_pair, dtype=np.float32).reshape(n, pl).copy()
            ).to(self.device)

        out = model(t_tok, t_ids, t_gf, t_mask, pair_feats=t_pair)
        pi_p = torch.softmax(out["policy_logits"], dim=-1).cpu().numpy().astype(np.float64)
        opp_p = torch.softmax(out["opp_policy_logits"], dim=-1).cpu().numpy().astype(np.float64)
        vals = out["value"].cpu().numpy().astype(np.float64)
        return pi_p, opp_p, vals

    @torch.inference_mode()
    def evaluate_batch_bytes(
        self,
        raw5: tuple[bytes, bytes, bytes, bytes, bytes],
        n: int,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Single batched forward pass over contiguous Rust PyBytes buffers."""
        return self._run_batch_bytes(self.model, self.obs_version, raw5, n)

    @torch.inference_mode()
    def evaluate_human_opp_batch_bytes(
        self,
        raw5: tuple[bytes, bytes, bytes, bytes, bytes],
        n: int,
    ) -> np.ndarray | None:
        if self.human_opp_model is None or n <= 0:
            return None
        pi_p, _, _ = self._run_batch_bytes(self.human_opp_model, self.human_obs_version, raw5, n)
        return pi_p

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
        nt, ni, _pd, pl = _obs_shapes(self.obs_version)
        t_tok = torch.tensor(tokens, dtype=torch.float32, device=self.device).view(n, nt, lc_sim.TOKEN_DIM)
        t_ids = torch.tensor(token_ids, dtype=torch.long, device=self.device).view(n, nt, ni)
        t_gf = torch.tensor(global_feats, dtype=torch.float32, device=self.device).view(n, lc_sim.GLOBAL_DIM)
        t_mask = torch.tensor(action_masks, dtype=torch.bool, device=self.device).view(n, lc_sim.N_ACTIONS)
        t_pair = None
        if pl > 0 and pair_feats is not None:
            t_pair = torch.from_numpy(np.asarray(pair_feats, dtype=np.float32)).to(self.device).view(n, pl)

        vals = self.model(t_tok, t_ids, t_gf, t_mask, pair_feats=t_pair)["value"].cpu().numpy().astype(np.float64)
        return vals


_EVAL_CACHE: dict[str, Evaluator] = {}


def checkpoint_path_for(fmt: str) -> Path:
    norm = normalize_format(fmt)
    for name in (f"{norm}_v3_swa.pt", f"{norm}_v3.pt", f"{norm}_v2.pt", f"{norm}.pt"):
        p = ROOT / "checkpoints" / name
        if p.exists():
            return p
    return ROOT / "checkpoints" / f"{norm}_v3.pt"


def human_opp_checkpoint_path_for(fmt: str) -> Path:
    norm = normalize_format(fmt)
    return ROOT / "checkpoints" / f"{norm}_human_opp.pt"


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
