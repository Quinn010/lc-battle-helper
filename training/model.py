"""
LCTransformerNet: Transformer policy/value/opponent-policy/auxiliary network
modeled after Hog Clanker (~7.5M params default), Wolfe_Alt6767, and Tactigon.

Inputs (from lc_sim.Battle.encode):
  - tokens:       [B, 18, 64] float features (6 ours, 6 opp, 4 active moves w/ damage/KO, field, spread uncertainty)
  - token_ids:    [B, 18, 6]  categorical IDs (species, ability, item, move0..2)
  - global_feats: [B, 48]     global weather/terrain/hazards/speed/alive features
  - action_mask:  [B, 14]     legal action mask

Outputs:
  - policy_logits:     [B, 14] (masked to -inf on illegal actions)
  - value_logits:      [B, 51] (HL-Gauss distributional value over [0, 1])
  - value:             [B]     expected win probability in [0, 1]
  - opp_policy_logits: [B, 14]
  - aux_turns:         [B, 1]  (predicted remaining turns / 100)
  - aux_pp:            [B, 4]  (predicted PP pressure / usage)
  - aux_fate:          [B, 12] (predicted survival probability of all 12 mons)
  - aux_ko:            [B, 2]  (predicted KO next turn probabilities)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


class LCTransformerNet(nn.Module):
    def __init__(
        self,
        num_species: int = 1200,
        num_abilities: int = 300,
        num_items: int = 600,
        num_moves: int = 900,
        n_tokens: int = 18,
        token_dim: int = 64,
        global_dim: int = 48,
        n_actions: int = 14,
        d_model: int = 256,
        n_heads: int = 8,
        n_layers: int = 8,
        d_ff: int = 1024,
        dropout: float = 0.05,
        n_bins: int = 51,
    ):
        super().__init__()
        self.cfg = {
            "num_species": num_species,
            "num_abilities": num_abilities,
            "num_items": num_items,
            "num_moves": num_moves,
            "n_tokens": n_tokens,
            "token_dim": token_dim,
            "global_dim": global_dim,
            "n_actions": n_actions,
            "d_model": d_model,
            "n_heads": n_heads,
            "n_layers": n_layers,
            "d_ff": d_ff,
            "dropout": dropout,
            "n_bins": n_bins,
        }
        self.n_bins = n_bins
        self.register_buffer("bin_centers", torch.linspace(0.0, 1.0, n_bins))

        emb_d = 32
        self.emb_species = nn.Embedding(num_species + 4, emb_d, padding_idx=0)
        self.emb_ability = nn.Embedding(num_abilities + 4, emb_d, padding_idx=0)
        self.emb_item = nn.Embedding(num_items + 4, emb_d, padding_idx=0)
        self.emb_move = nn.Embedding(num_moves + 4, emb_d, padding_idx=0)

        self.in_proj = nn.Linear(token_dim + emb_d * 6, d_model)
        self.pos_emb = nn.Parameter(torch.randn(1, n_tokens, d_model) * 0.02)
        self.in_norm = nn.LayerNorm(d_model)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_ff,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=n_layers, enable_nested_tensor=False)

        self.trunk = nn.Sequential(
            nn.Linear(d_model * 3 + global_dim, d_model * 2),
            nn.GELU(),
            nn.LayerNorm(d_model * 2),
        )
        h = d_model * 2
        self.policy_head = nn.Linear(h, n_actions)
        self.opp_policy_head = nn.Linear(h, n_actions)
        self.value_head = nn.Linear(h, n_bins)

        # Hog Clanker auxiliary heads (stall/long games & variance reduction)
        self.aux_turns = nn.Linear(h, 1)
        self.aux_pp = nn.Linear(h, 4)
        self.aux_fate = nn.Linear(h, 12)
        self.aux_ko = nn.Linear(h, 2)

    def forward(
        self,
        tokens: torch.Tensor,
        token_ids: torch.Tensor,
        global_feats: torch.Tensor,
        action_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        # Clamp IDs safely against vocab size (accept int32 or int64)
        if token_ids.dtype != torch.long:
            token_ids = token_ids.long()
        s_id = token_ids[..., 0].clamp(0, self.cfg["num_species"])
        a_id = token_ids[..., 1].clamp(0, self.cfg["num_abilities"])
        i_id = token_ids[..., 2].clamp(0, self.cfg["num_items"])
        m0 = token_ids[..., 3].clamp(0, self.cfg["num_moves"])
        m1 = token_ids[..., 4].clamp(0, self.cfg["num_moves"])
        m2 = token_ids[..., 5].clamp(0, self.cfg["num_moves"])

        e = torch.cat([
            self.emb_species(s_id),
            self.emb_ability(a_id),
            self.emb_item(i_id),
            self.emb_move(m0),
            self.emb_move(m1),
            self.emb_move(m2),
        ], dim=-1)

        x = self.in_proj(torch.cat([tokens, e], dim=-1)) + self.pos_emb
        x = self.in_norm(x)
        x = self.encoder(x)

        # Pool: global token (16) + mean(ours 0..6) + mean(opp 6..12)
        p_ours = x[:, 0:6].mean(dim=1)
        p_opp = x[:, 6:12].mean(dim=1)
        p_glob = x[:, 16]
        feat = self.trunk(torch.cat([p_ours, p_opp, p_glob, global_feats], dim=-1))

        policy_logits = self.policy_head(feat).float()
        if action_mask is not None:
            policy_logits = policy_logits.masked_fill(~action_mask, -1e9)

        value_logits = self.value_head(feat).float()
        value_probs = F.softmax(value_logits, dim=-1)
        value = (value_probs * self.bin_centers.float().view(1, -1)).sum(dim=-1)

        return {
            "policy_logits": policy_logits,
            "opp_policy_logits": self.opp_policy_head(feat).float(),
            "value_logits": value_logits,
            "value": value,
            "aux_turns": self.aux_turns(feat).float(),
            "aux_pp": self.aux_pp(feat).float(),
            "aux_fate": self.aux_fate(feat).float(),
            "aux_ko": self.aux_ko(feat).float(),
        }

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())


def atomic_torch_save(payload: Any, path: Path) -> None:
    import os
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp_path)
    os.replace(tmp_path, path)


def save_checkpoint(model: LCTransformerNet, path: Path, meta: dict[str, Any] | None = None) -> None:
    atomic_torch_save({
        "cfg": model.cfg,
        "state_dict": model.state_dict(),
        "meta": meta or {},
    }, path)


def load_checkpoint(path: Path, device: torch.device | str = "cpu") -> tuple[LCTransformerNet, dict[str, Any]]:
    payload = torch.load(path, map_location=device, weights_only=False)
    model = LCTransformerNet(**payload["cfg"]).to(device)
    model.load_state_dict(payload["state_dict"])
    return model, payload.get("meta", {})


def hl_gauss_targets(values: torch.Tensor, n_bins: int = 51, sigma: float = 0.04) -> torch.Tensor:
    """Smooth scalar values in [0, 1] into Gaussian distributions over bins (HL-Gauss)."""
    centers = torch.linspace(0.0, 1.0, n_bins, device=values.device)
    diff = centers.unsqueeze(0) - values.clamp(0.0, 1.0).unsqueeze(1)
    logits = -0.5 * (diff / sigma) ** 2
    return F.softmax(logits, dim=-1)
