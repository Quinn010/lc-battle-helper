"""
Muon + Auxiliary AdamW optimizer for LCTransformerNet (ChangClef ablation: +14.0 vs +9.5 Elo).

Applies 5-step Newton-Schulz orthogonalized momentum (BF16 on CUDA, FP32 on CPU) to 2D
hidden linear weight matrices, and decoupled AdamW to embeddings, norms, biases, and heads.
"""

from __future__ import annotations

import math
from typing import Iterable

import torch
import torch.nn as nn


def zeropower_via_newtonschulz5(G: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """Compute approximate orthogonal polar factor of 2D matrix G using 5 Newton-Schulz steps."""
    assert G.ndim == 2
    a, b, c = (3.4445, -4.7750, 2.0315)
    target_dtype = torch.bfloat16 if G.is_cuda else torch.float32
    X = G.to(dtype=target_dtype)
    transposed = X.size(0) > X.size(1)
    if transposed:
        X = X.T
    X = X / (X.norm() + 1e-7)
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.T
    return X.to(dtype=G.dtype)


class MuonWithAuxAdam(torch.optim.Optimizer):
    """Single optimizer combining Muon (2D hidden matrices) and AdamW (everything else)."""

    def __init__(
        self,
        muon_params: Iterable[nn.Parameter],
        adam_params: Iterable[nn.Parameter],
        muon_lr: float = 9e-4,
        adam_lr: float = 1.5e-4,
        momentum: float = 0.95,
        betas: tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
        weight_decay: float = 1e-4,
        nesterov: bool = True,
        ns_steps: int = 5,
    ):
        muon_list = [p for p in muon_params if p.requires_grad]
        adam_list = [p for p in adam_params if p.requires_grad]
        param_groups = [
            {
                "params": muon_list,
                "use_muon": True,
                "lr": muon_lr,
                "momentum": momentum,
                "weight_decay": weight_decay,
                "nesterov": nesterov,
                "ns_steps": ns_steps,
            },
            {
                "params": adam_list,
                "use_muon": False,
                "lr": adam_lr,
                "betas": betas,
                "eps": eps,
                "weight_decay": weight_decay,
            },
        ]
        defaults: dict = {}
        super().__init__(param_groups, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            if group.get("use_muon", False):
                lr = float(group["lr"])
                mom = float(group["momentum"])
                wd = float(group["weight_decay"])
                nesterov = bool(group.get("nesterov", True))
                ns_steps = int(group.get("ns_steps", 5))
                for p in group["params"]:
                    g = p.grad
                    if g is None:
                        continue
                    state = self.state[p]
                    buf = state.get("momentum_buffer")
                    if buf is None:
                        buf = torch.zeros_like(g)
                        state["momentum_buffer"] = buf
                    buf.lerp_(g, 1.0 - mom)
                    u = g.lerp(buf, mom) if nesterov else buf
                    ortho = zeropower_via_newtonschulz5(u, steps=ns_steps)
                    scale = 0.2 * math.sqrt(max(p.shape[0], p.shape[1]))
                    if wd > 0.0:
                        p.mul_(1.0 - lr * wd)
                    p.add_(ortho, alpha=-lr * scale)
            else:
                lr = float(group["lr"])
                beta1, beta2 = group["betas"]
                eps = float(group["eps"])
                wd = float(group["weight_decay"])
                for p in group["params"]:
                    g = p.grad
                    if g is None:
                        continue
                    state = self.state[p]
                    if len(state) == 0:
                        state["step"] = 0
                        state["exp_avg"] = torch.zeros_like(p)
                        state["exp_avg_sq"] = torch.zeros_like(p)
                    state["step"] += 1
                    t = state["step"]
                    exp_avg = state["exp_avg"]
                    exp_avg_sq = state["exp_avg_sq"]
                    exp_avg.mul_(beta1).add_(g, alpha=1.0 - beta1)
                    exp_avg_sq.mul_(beta2).addcmul_(g, g, value=1.0 - beta2)
                    bc1 = 1.0 - beta1 ** t
                    bc2 = 1.0 - beta2 ** t
                    step_size = lr / bc1
                    denom = (exp_avg_sq.sqrt() / math.sqrt(bc2)).add_(eps)
                    if wd > 0.0:
                        p.mul_(1.0 - lr * wd)
                    p.addcdiv_(exp_avg, denom, value=-step_size)

        return loss


def make_muon_optimizer(
    model: nn.Module,
    lr: float = 1.5e-4,
    muon_lr: float | None = None,
    weight_decay: float = 1e-4,
) -> MuonWithAuxAdam:
    """Partition model params cleanly into Muon (2D hidden weights) vs AuxAdamW."""
    m_lr = min(lr * 6.0, 1.2e-3) if muon_lr is None else muon_lr
    muon_params: list[nn.Parameter] = []
    adam_params: list[nn.Parameter] = []

    hidden_prefixes = ("in_proj", "encoder", "blocks", "trunk", "field_trunk", "ctx_proj", "pair_bias_")
    excluded_substrings = ("emb_", "_head", "aux_", "norm", "pos_emb")

    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_hidden_2d = (
            p.ndim == 2
            and name.endswith(".weight")
            and name.startswith(hidden_prefixes)
            and not any(tok in name for tok in excluded_substrings)
        )
        if is_hidden_2d:
            muon_params.append(p)
        else:
            adam_params.append(p)

    return MuonWithAuxAdam(
        muon_params=muon_params,
        adam_params=adam_params,
        muon_lr=m_lr,
        adam_lr=lr,
        weight_decay=weight_decay,
    )
