#!/usr/bin/env python3
"""
DiLoCo / SWA checkpoint weight averager for LCTransformerNet.

ChangClef ablation: averaging weights of parallel runs starting from the same init
gave +6 to +10 Elo over the best single run.

Usage:
  python scripts/average_checkpoints.py --ckpts run1.pt run2.pt --out merged.pt
  python scripts/average_checkpoints.py --ckpts a.pt b.pt c.pt --weights 0.5 0.3 0.2 --out merged.pt
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from training.model import atomic_torch_save


def average_checkpoints(ckpt_paths: list[Path], out_path: Path, weights: list[float] | None = None) -> Path:
    if not ckpt_paths:
        raise ValueError("Provide at least one checkpoint path")
    if weights is None:
        w = [1.0 / len(ckpt_paths)] * len(ckpt_paths)
    else:
        if len(weights) != len(ckpt_paths):
            raise ValueError("len(weights) must match len(ckpt_paths)")
        s = sum(weights)
        if s <= 0.0:
            raise ValueError("weights must sum to > 0")
        w = [x / s for x in weights]

    first = torch.load(ckpt_paths[0], map_location="cpu", weights_only=False)
    ref_cfg = first["cfg"]
    ref_sd = first["state_dict"]
    merged_sd: dict[str, torch.Tensor] = {}
    for k, v in ref_sd.items():
        if v.is_floating_point():
            merged_sd[k] = v.float() * w[0]
        else:
            merged_sd[k] = v.clone()

    for path, wi in zip(ckpt_paths[1:], w[1:]):
        pl = torch.load(path, map_location="cpu", weights_only=False)
        if pl["cfg"] != ref_cfg:
            raise ValueError(f"Config mismatch between {ckpt_paths[0]} and {path}")
        sd = pl["state_dict"]
        for k, v in sd.items():
            if v.is_floating_point():
                merged_sd[k].add_(v.float(), alpha=wi)

    for k, v in ref_sd.items():
        if v.is_floating_point():
            merged_sd[k] = merged_sd[k].to(dtype=v.dtype)

    meta = dict(first.get("meta", {}))
    meta.update({
        "stage": "averaged",
        "averaged_from": [p.name for p in ckpt_paths],
        "weights": [round(x, 4) for x in w],
    })
    atomic_torch_save({"cfg": ref_cfg, "state_dict": merged_sd, "meta": meta}, out_path)
    print(f"Saved averaged checkpoint ({len(ckpt_paths)} inputs) -> {out_path}")
    return out_path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", nargs="+", required=True)
    ap.add_argument("--weights", nargs="+", type=float, default=None)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    average_checkpoints([Path(p) for p in args.ckpts], Path(args.out), weights=args.weights)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
