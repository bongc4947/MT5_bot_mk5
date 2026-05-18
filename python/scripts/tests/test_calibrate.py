"""Tests for cost-model calibration script."""

from __future__ import annotations

import numpy as np
import pandas as pd

from scripts.calibrate_cost_model import calibrate_one


def _synth_fills(n=300, true_spread=0.001, true_impact=0.0001, seed=0):
    rng = np.random.default_rng(seed)
    lots = rng.uniform(0.01, 1.0, size=n)
    vol = rng.uniform(0, 1, size=n)
    spread = true_spread * (1.0 + 1.5 * vol)
    impact = true_impact * lots
    noise = rng.normal(0, 0.0001, size=n)
    slip = spread + impact + np.abs(noise)
    fill = 100.0 + slip
    sig = np.full(n, 100.0)
    return pd.DataFrame({
        "symbol": "X", "fill_price": fill, "signal_price": sig,
        "lot": lots, "holding_bars": rng.integers(1, 200, size=n),
        "vol_state": vol, "swap_paid": rng.normal(-0.01, 0.005, size=n),
        "side": rng.choice([-1, 1], size=n),
    })


def test_calibrate_one_recovers_typical_spread():
    df = _synth_fills(true_spread=0.001)
    cal = calibrate_one(df)
    # Typical spread should be in the right ballpark (low-vol median)
    assert 0.0001 < cal["typical_spread"] < 0.005


def test_calibrate_one_recovers_vol_mult():
    df = _synth_fills(true_spread=0.001)
    cal = calibrate_one(df)
    assert 1.0 <= cal["spread_vol_mult"] <= 3.5


def test_calibrate_one_handles_small_samples():
    df = _synth_fills(n=20)
    cal = calibrate_one(df)
    # Should still produce a valid dict, just with default fallbacks
    assert "typical_spread" in cal
    assert "impact_coef" in cal
