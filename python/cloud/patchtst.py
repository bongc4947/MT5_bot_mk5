"""patchtst.py — multi-task PatchTST (channel-independent patch transformer).

One architecture, sized by a ModelTier (S/M/L). Heads:
    direction   3-class  (down / flat / up)   — primary, deployed
    volatility  1        (next-horizon realized vol)  — auxiliary
    quantiles   5        (return p10/p25/p50/p75/p90) — auxiliary

The auxiliary heads exist to enrich the shared representation during training
(multi-task learning). The DEPLOYED onnx exports a single scalar p_up so it
drops straight into the existing live/onnx_session.py + strategy_adapter.py.

Pure torch. Imported lazily by train_cloud — never by the live loop.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn

from .model_tiers import ModelTier


@dataclass
class PatchTSTConfig:
    lookback:    int = 256          # bars per input window
    n_channels:  int = 8            # feature channels per bar
    patch_len:   int = 16
    d_model:     int = 64
    n_heads:     int = 4
    n_layers:    int = 2
    d_ff:        int = 128
    dropout:     float = 0.10
    n_dir_classes: int = 3
    n_quantiles:   int = 5

    @property
    def n_patches(self) -> int:
        if self.lookback % self.patch_len != 0:
            raise ValueError(f"lookback {self.lookback} not divisible by patch_len {self.patch_len}")
        return self.lookback // self.patch_len

    @classmethod
    def from_tier(cls, tier: ModelTier, *, lookback: int = 256,
                  n_channels: int = 8) -> "PatchTSTConfig":
        return cls(
            lookback=lookback, n_channels=n_channels, patch_len=tier.patch_len,
            d_model=tier.d_model, n_heads=tier.n_heads, n_layers=tier.n_layers,
            d_ff=tier.d_ff, dropout=tier.dropout,
        )


class PatchTSTMultiTask(nn.Module):
    """Channel-independent patch transformer with three task heads."""

    def __init__(self, cfg: PatchTSTConfig):
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model

        self.patch_embed = nn.Linear(cfg.patch_len, d)
        self.pos = nn.Parameter(torch.zeros(1, cfg.n_patches, d))
        nn.init.trunc_normal_(self.pos, std=0.02)
        self.in_drop = nn.Dropout(cfg.dropout)

        layer = nn.TransformerEncoderLayer(
            d_model=d, nhead=cfg.n_heads, dim_feedforward=cfg.d_ff,
            dropout=cfg.dropout, activation="gelu",
            batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=cfg.n_layers)
        self.norm = nn.LayerNorm(d)

        self.head_dir = nn.Linear(d, cfg.n_dir_classes)
        self.head_vol = nn.Linear(d, 1)
        self.head_q   = nn.Linear(d, cfg.n_quantiles)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, L, C) -> shared representation (B, d_model)."""
        B = x.shape[0]
        C = self.cfg.n_channels
        # (B, L, C) -> (B, C, L) -> (B, C, n_patches, patch_len)
        x = x.transpose(1, 2).reshape(B, C, self.cfg.n_patches, self.cfg.patch_len)
        # patch embed -> (B, C, n_patches, d)
        emb = self.patch_embed(x)
        # channel-independent: fold C into batch -> (B*C, n_patches, d)
        emb = emb.reshape(B * C, self.cfg.n_patches, self.cfg.d_model)
        emb = self.in_drop(emb + self.pos)
        z = self.encoder(emb)                       # (B*C, n_patches, d)
        z = self.norm(z).mean(dim=1)                # (B*C, d)  pool over patches
        z = z.reshape(B, C, self.cfg.d_model).mean(dim=1)   # (B, d) channel mean
        return z

    def forward(self, x: torch.Tensor) -> dict:
        z = self.encode(x)
        return {
            "dir":  self.head_dir(z),     # (B, 3) logits
            "vol":  self.head_vol(z),     # (B, 1)
            "quant": self.head_q(z),      # (B, 5)
        }


class DirectionExport(nn.Module):
    """Inference wrapper: outputs a single p_up scalar in [0,1].

    p_up = sigmoid(dir_logit_up - dir_logit_down) — log-odds of up vs down,
    ignoring the flat class. Compatible with strategy_adapter's expectation
    of a [B,1] probability where >0.5 => long.
    """

    def __init__(self, model: PatchTSTMultiTask):
        super().__init__()
        self.model = model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits = self.model(x)["dir"]                 # (B, 3): [down, flat, up]
        p_up = torch.sigmoid(logits[:, 2:3] - logits[:, 0:1])
        return p_up                                   # (B, 1)


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
