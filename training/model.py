"""
LCTransformerNet: Transformer policy/value/opponent-policy/auxiliary network.

Supports two checkpoint-compatible architectures:
  * arch_version=1 (legacy Hog Clanker / Wolfe_Alt6767 ~7.0M params):
      8 layers, d_model=256, n_heads=8, LayerNorm, learned pos_emb, obs_version=1.
  * arch_version=2 (ChangClef-inspired ~4.0M params, ~2x faster):
      4 layers, d_model=256, n_heads=4, d_ff=1024, emb_d=48, RMSNorm, no pos_emb,
      6x6x4 pairwise matchup attention bias, per-token move/switch/fate scoring heads, obs_version=2.

Inputs:
  - tokens:       [B, 18, 64] float features
  - token_ids:    [B, 18, 6]  categorical IDs (species, ability, item, move0..2)
  - global_feats: [B, 48]     global weather/terrain/hazards/speed/alive features
  - action_mask:  [B, 14]     legal action mask
  - pair_feats:   [B, 144]    optional v2 pairwise 6x6x4 matchup table (ignored in v1)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    """RMSNorm using PyTorch native nn.RMSNorm when available, else clean fallback."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self._native = nn.RMSNorm(dim, eps=eps) if hasattr(nn, "RMSNorm") else None
        if self._native is None:
            self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self._native is not None:
            return self._native(x)
        rms = torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x.float() * rms).to(x.dtype) * self.weight


class BiasedTransformerBlock(nn.Module):
    """Pre-RMSNorm Transformer block with additive pairwise attention bias."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.0):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.dropout_p = dropout

        self.norm1 = RMSNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.attn_drop = nn.Dropout(dropout)

        self.norm2 = RMSNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
        )
        self.resid_drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, attn_bias: torch.Tensor | None = None) -> torch.Tensor:
        B, T, C = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(B, T, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(dim=0)
        mask = attn_bias.to(dtype=q.dtype) if attn_bias is not None else None
        dp = self.attn_drop.p if self.training else 0.0
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=dp)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        x = x + self.resid_drop(self.proj(y))
        x = x + self.resid_drop(self.ffn(self.norm2(x)))
        return x


def obs_shapes(obs_version: int) -> tuple[int, int, int, int]:
    """Return (n_tokens, n_ids_per_token, pair_dim, pair_len) for obs_version 1, 2, or 3."""
    if obs_version >= 3:
        return 22, 7, 8, 288
    if obs_version == 2:
        return 18, 6, 4, 144
    return 18, 6, 0, 0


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
        arch_version: int = 1,
        obs_version: int = 1,
        pair_dim: int = 4,
        emb_d: int | None = None,
        n_ids_per_token: int | None = None,
    ):
        super().__init__()
        self.arch_version = int(arch_version)
        self.obs_version = int(obs_version)
        self.pair_dim = int(pair_dim)
        self.n_bins = int(n_bins)
        self.n_ids_per_token = int(n_ids_per_token) if n_ids_per_token is not None else (7 if self.arch_version >= 3 else 6)

        if self.arch_version == 1:
            e_dim = 32 if emb_d is None else int(emb_d)
            # Keep v1 cfg keys strictly compatible with existing saved checkpoints
            self.cfg: dict[str, Any] = {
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
            self.register_buffer("bin_centers", torch.linspace(0.0, 1.0, n_bins))

            self.emb_species = nn.Embedding(num_species + 4, e_dim, padding_idx=0)
            self.emb_ability = nn.Embedding(num_abilities + 4, e_dim, padding_idx=0)
            self.emb_item = nn.Embedding(num_items + 4, e_dim, padding_idx=0)
            self.emb_move = nn.Embedding(num_moves + 4, e_dim, padding_idx=0)

            self.in_proj = nn.Linear(token_dim + e_dim * 6, d_model)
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

            # Hog Clanker auxiliary heads
            self.aux_turns = nn.Linear(h, 1)
            self.aux_pp = nn.Linear(h, 4)
            self.aux_fate = nn.Linear(h, 12)
            self.aux_ko = nn.Linear(h, 2)
        elif self.arch_version == 2:
            e_dim = 48 if emb_d is None else int(emb_d)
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
                "arch_version": 2,
                "obs_version": 2,
                "pair_dim": self.pair_dim,
                "emb_d": e_dim,
            }
            self.register_buffer("bin_centers", torch.linspace(0.0, 1.0, n_bins))

            self.emb_species = nn.Embedding(num_species + 4, e_dim, padding_idx=0)
            self.emb_ability = nn.Embedding(num_abilities + 4, e_dim, padding_idx=0)
            self.emb_item = nn.Embedding(num_items + 4, e_dim, padding_idx=0)
            self.emb_move = nn.Embedding(num_moves + 4, e_dim, padding_idx=0)

            self.in_proj = nn.Linear(token_dim + e_dim * 6, d_model)
            self.in_norm = RMSNorm(d_model)
            self.pair_bias_proj = nn.Linear(self.pair_dim, n_heads)
            self.blocks = nn.ModuleList([
                BiasedTransformerBlock(d_model, n_heads, d_ff, dropout=dropout)
                for _ in range(n_layers)
            ])
            self.final_norm = RMSNorm(d_model)

            h = d_model * 2
            self.field_trunk = nn.Sequential(
                nn.Linear(d_model * 3 + global_dim, h),
                nn.GELU(),
                RMSNorm(h),
            )
            self.ctx_proj = nn.Linear(h, d_model)
            # Per-token policy heads (moves 0..3 & Z-moves 9..12 from x[:,12:16]; switches 4..8 from x[:,1:6])
            self.move_head = nn.Linear(d_model * 2, 2)
            self.switch_head = nn.Linear(d_model * 2, 1)
            self.struggle_head = nn.Linear(h, 1)

            self.opp_policy_head = nn.Linear(h, n_actions)
            self.opp_switch_head = nn.Linear(d_model * 2, 1)
            self.value_head = nn.Linear(h, n_bins)

            # Auxiliary heads (aux_fate scored per-mon from x[:, 0:12])
            self.aux_turns = nn.Linear(h, 1)
            self.aux_pp = nn.Linear(h, 4)
            self.aux_fate_head = nn.Linear(d_model, 1)
            self.aux_ko = nn.Linear(h, 2)
        else:
            # arch_version == 3: ChangClef-optimal (22 tokens, 7 IDs/tok, asymmetric 6x6x8 pair bias, opp active move heads)
            e_dim = 48 if emb_d is None else int(emb_d)
            n_ids = 7
            self.n_ids_per_token = n_ids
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
                "arch_version": 3,
                "obs_version": 3,
                "pair_dim": self.pair_dim,
                "emb_d": e_dim,
                "n_ids_per_token": n_ids,
            }
            self.register_buffer("bin_centers", torch.linspace(0.0, 1.0, n_bins))

            self.emb_species = nn.Embedding(num_species + 4, e_dim, padding_idx=0)
            self.emb_ability = nn.Embedding(num_abilities + 4, e_dim, padding_idx=0)
            self.emb_item = nn.Embedding(num_items + 4, e_dim, padding_idx=0)
            self.emb_move = nn.Embedding(num_moves + 4, e_dim, padding_idx=0)

            self.in_proj = nn.Linear(token_dim + e_dim * 7, d_model)
            self.in_norm = RMSNorm(d_model)
            self.pair_bias_our_to_opp = nn.Linear(self.pair_dim, n_heads)
            self.pair_bias_opp_to_our = nn.Linear(self.pair_dim, n_heads)
            self.blocks = nn.ModuleList([
                BiasedTransformerBlock(d_model, n_heads, d_ff, dropout=dropout)
                for _ in range(n_layers)
            ])
            self.final_norm = RMSNorm(d_model)

            h = d_model * 2
            self.field_trunk = nn.Sequential(
                nn.Linear(d_model * 3 + global_dim, h),
                nn.GELU(),
                RMSNorm(h),
            )
            self.ctx_proj = nn.Linear(h, d_model)
            # Our per-token action heads
            self.move_head = nn.Linear(d_model * 2, 2)
            self.switch_head = nn.Linear(d_model * 2, 1)
            self.struggle_head = nn.Linear(h, 1)

            # Opponent per-token action heads (residual on field-context prior so unrevealed moves stay calibrated)
            self.opp_policy_head = nn.Linear(h, n_actions)
            self.opp_move_head = nn.Linear(d_model * 2, 2)
            self.opp_switch_head = nn.Linear(d_model * 2, 1)

            self.value_head = nn.Linear(h, n_bins)
            # Training-only auxiliary heads (remaining turns + per-mon final HP)
            self.aux_turns = nn.Linear(h, 1)
            self.aux_fate_head = nn.Linear(d_model, 1)

    @staticmethod
    def v2_kwargs(
        num_species: int = 1200,
        num_abilities: int = 300,
        num_items: int = 600,
        num_moves: int = 900,
        compact: bool = False,
    ) -> dict[str, Any]:
        if compact:
            return {
                "num_species": num_species,
                "num_abilities": num_abilities,
                "num_items": num_items,
                "num_moves": num_moves,
                "d_model": 64,
                "n_heads": 4,
                "n_layers": 2,
                "d_ff": 128,
                "emb_d": 16,
                "dropout": 0.0,
                "arch_version": 2,
                "obs_version": 2,
                "pair_dim": 4,
            }
        return {
            "num_species": num_species,
            "num_abilities": num_abilities,
            "num_items": num_items,
            "num_moves": num_moves,
            "d_model": 256,
            "n_heads": 4,
            "n_layers": 4,
            "d_ff": 1024,
            "emb_d": 48,
            "dropout": 0.0,
            "arch_version": 2,
            "obs_version": 2,
            "pair_dim": 4,
        }

    @staticmethod
    def v3_kwargs(
        num_species: int = 1200,
        num_abilities: int = 300,
        num_items: int = 600,
        num_moves: int = 900,
        compact: bool = False,
    ) -> dict[str, Any]:
        if compact:
            return {
                "num_species": num_species,
                "num_abilities": num_abilities,
                "num_items": num_items,
                "num_moves": num_moves,
                "n_tokens": 22,
                "token_dim": 64,
                "global_dim": 48,
                "n_actions": 14,
                "d_model": 64,
                "n_heads": 4,
                "n_layers": 2,
                "d_ff": 128,
                "emb_d": 16,
                "dropout": 0.0,
                "arch_version": 3,
                "obs_version": 3,
                "pair_dim": 8,
                "n_ids_per_token": 7,
            }
        return {
            "num_species": num_species,
            "num_abilities": num_abilities,
            "num_items": num_items,
            "num_moves": num_moves,
            "n_tokens": 22,
            "token_dim": 64,
            "global_dim": 48,
            "n_actions": 14,
            "d_model": 256,
            "n_heads": 4,
            "n_layers": 4,
            "d_ff": 1024,
            "emb_d": 48,
            "dropout": 0.0,
            "arch_version": 3,
            "obs_version": 3,
            "pair_dim": 8,
            "n_ids_per_token": 7,
        }

    @staticmethod
    def human_opp_kwargs(
        num_species: int = 1200,
        num_abilities: int = 300,
        num_items: int = 600,
        num_moves: int = 900,
        compact: bool = False,
    ) -> dict[str, Any]:
        if compact:
            return LCTransformerNet.v3_kwargs(num_species, num_abilities, num_items, num_moves, compact=True)
        return {
            "num_species": num_species,
            "num_abilities": num_abilities,
            "num_items": num_items,
            "num_moves": num_moves,
            "n_tokens": 22,
            "token_dim": 64,
            "global_dim": 48,
            "n_actions": 14,
            "d_model": 128,
            "n_heads": 4,
            "n_layers": 2,
            "d_ff": 512,
            "emb_d": 32,
            "dropout": 0.1,
            "arch_version": 3,
            "obs_version": 3,
            "pair_dim": 8,
            "n_ids_per_token": 7,
        }

    def forward(
        self,
        tokens: torch.Tensor,
        token_ids: torch.Tensor,
        global_feats: torch.Tensor,
        action_mask: torch.Tensor | None = None,
        pair_feats: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        if token_ids.dtype != torch.long:
            token_ids = token_ids.long()
        s_id = token_ids[..., 0].clamp(0, self.cfg["num_species"])
        a_id = token_ids[..., 1].clamp(0, self.cfg["num_abilities"])
        i_id = token_ids[..., 2].clamp(0, self.cfg["num_items"])
        m0 = token_ids[..., 3].clamp(0, self.cfg["num_moves"])
        m1 = token_ids[..., 4].clamp(0, self.cfg["num_moves"])
        m2 = token_ids[..., 5].clamp(0, self.cfg["num_moves"])

        e_parts = [
            self.emb_species(s_id),
            self.emb_ability(a_id),
            self.emb_item(i_id),
            self.emb_move(m0),
            self.emb_move(m1),
            self.emb_move(m2),
        ]
        if self.arch_version >= 3:
            m3 = token_ids[..., 6].clamp(0, self.cfg["num_moves"])
            e_parts.append(self.emb_move(m3))
        e = torch.cat(e_parts, dim=-1)

        if self.arch_version == 1:
            x = self.in_proj(torch.cat([tokens, e], dim=-1)) + self.pos_emb
            x = self.in_norm(x)
            x = self.encoder(x)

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

        # arch_version == 2 or 3: RMSNorm + pairwise attention bias + per-token heads
        B, T, _ = tokens.shape
        x = self.in_norm(self.in_proj(torch.cat([tokens, e], dim=-1)))
        if pair_feats is None:
            pair_feats = torch.zeros((B, 36, self.pair_dim), dtype=x.dtype, device=x.device)
        pf = pair_feats.to(dtype=x.dtype).view(B, 6, 6, self.pair_dim)
        attn_bias = torch.zeros((B, self.cfg["n_heads"], T, T), dtype=x.dtype, device=x.device)
        if self.arch_version == 2:
            pb = self.pair_bias_proj(pf).permute(0, 3, 1, 2)  # [B, H, 6, 6]
            attn_bias[:, :, 0:6, 6:12] = pb
            attn_bias[:, :, 6:12, 0:6] = pb.transpose(-1, -2)
        else:
            pb_fwd = self.pair_bias_our_to_opp(pf).permute(0, 3, 1, 2)  # [B, H, 6, 6]
            pb_rev = self.pair_bias_opp_to_our(pf).permute(0, 3, 1, 2)  # [B, H, 6, 6]
            attn_bias[:, :, 0:6, 6:12] = pb_fwd
            attn_bias[:, :, 6:12, 0:6] = pb_rev.transpose(-1, -2)

        for blk in self.blocks:
            x = blk(x, attn_bias=attn_bias)
        x = self.final_norm(x)

        field_feat = self.field_trunk(torch.cat([x[:, 0], x[:, 6], x[:, 16], global_feats.to(x.dtype)], dim=-1))
        ctx = self.ctx_proj(field_feat)

        ctx_m = ctx.unsqueeze(1).expand(-1, 4, -1)
        mv_out = self.move_head(torch.cat([x[:, 12:16], ctx_m], dim=-1))  # [B, 4, 2]
        move_logits = mv_out[..., 0]
        zmove_logits = mv_out[..., 1]

        ctx_s = ctx.unsqueeze(1).expand(-1, 5, -1)
        sw_logits = self.switch_head(torch.cat([x[:, 1:6], ctx_s], dim=-1)).squeeze(-1)  # [B, 5]
        st_logit = self.struggle_head(field_feat)  # [B, 1]

        policy_logits = torch.cat([move_logits, sw_logits, zmove_logits, st_logit], dim=-1).float()
        if action_mask is not None:
            policy_logits = policy_logits.masked_fill(~action_mask, -1e9)

        opp_sw = self.opp_switch_head(torch.cat([x[:, 7:12], ctx_s], dim=-1)).squeeze(-1).float()
        opp_policy_logits = self.opp_policy_head(field_feat).float().clone()
        opp_policy_logits[:, 4:9] = opp_policy_logits[:, 4:9] + opp_sw
        if self.arch_version >= 3:
            opp_mv_out = self.opp_move_head(torch.cat([x[:, 18:22], ctx_m], dim=-1)).float()
            opp_policy_logits[:, 0:4] = opp_policy_logits[:, 0:4] + opp_mv_out[..., 0]
            opp_policy_logits[:, 9:13] = opp_policy_logits[:, 9:13] + opp_mv_out[..., 1]

        value_logits = self.value_head(field_feat).float()
        value_probs = F.softmax(value_logits, dim=-1)
        value = (value_probs * self.bin_centers.float().view(1, -1)).sum(dim=-1)

        aux_fate = self.aux_fate_head(x[:, 0:12]).squeeze(-1).float()

        out: dict[str, torch.Tensor] = {
            "policy_logits": policy_logits,
            "opp_policy_logits": opp_policy_logits,
            "value_logits": value_logits,
            "value": value,
            "aux_turns": self.aux_turns(field_feat).float(),
            "aux_fate": aux_fate,
        }
        if self.arch_version == 2:
            out["aux_pp"] = self.aux_pp(field_feat).float()
            out["aux_ko"] = self.aux_ko(field_feat).float()
        return out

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
