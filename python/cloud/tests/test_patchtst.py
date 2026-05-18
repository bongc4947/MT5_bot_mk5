"""Tests for the PatchTST multi-task model."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from cloud.patchtst import (
    PatchTSTConfig, PatchTSTMultiTask, DirectionExport, count_params,
)
from cloud.model_tiers import TIER_S, TIER_M, TIER_L


def test_config_from_tier_patches_evenly():
    cfg = PatchTSTConfig.from_tier(TIER_S, lookback=256)
    assert cfg.n_patches == 256 // cfg.patch_len


def test_config_rejects_indivisible_lookback():
    cfg = PatchTSTConfig(lookback=250, patch_len=16)
    with pytest.raises(ValueError):
        _ = cfg.n_patches


def test_forward_shapes():
    cfg = PatchTSTConfig.from_tier(TIER_S, lookback=128, n_channels=8)
    m = PatchTSTMultiTask(cfg).eval()
    x = torch.randn(5, 128, 8)
    out = m(x)
    assert out["dir"].shape == (5, 3)
    assert out["vol"].shape == (5, 1)
    assert out["quant"].shape == (5, 5)


def test_direction_export_outputs_probability():
    cfg = PatchTSTConfig.from_tier(TIER_S, lookback=128, n_channels=8)
    exp = DirectionExport(PatchTSTMultiTask(cfg)).eval()
    x = torch.randn(7, 128, 8)
    p = exp(x)
    assert p.shape == (7, 1)
    assert float(p.min()) >= 0.0 and float(p.max()) <= 1.0


def test_param_count_increases_with_tier():
    def n(tier):
        cfg = PatchTSTConfig.from_tier(tier, lookback=256, n_channels=8)
        return count_params(PatchTSTMultiTask(cfg))
    assert n(TIER_S) < n(TIER_M) < n(TIER_L)


def test_tier_param_estimate_is_in_the_right_ballpark():
    """The model_tiers estimate should be within 3x of the real count."""
    cfg = PatchTSTConfig.from_tier(TIER_L, lookback=256, n_channels=8)
    real = count_params(PatchTSTMultiTask(cfg))
    est = TIER_L.approx_params
    assert 0.33 < real / est < 3.0, f"real={real} est={est}"
