"""Tests for the FeatureEncoder."""

from __future__ import annotations

import numpy as np
import pandas as pd

from live.feature_encoder import FeatureEncoder, DIR_FEATURE_DIM, BLOCK_DIMS


def _bars(n=100, seed=0):
    rng = np.random.default_rng(seed)
    rets = rng.normal(0, 0.001, size=n)
    close = 100.0 * np.exp(np.cumsum(rets))
    high = close * (1 + np.abs(rng.normal(0, 0.0005, n)))
    low = close * (1 - np.abs(rng.normal(0, 0.0005, n)))
    open_ = np.concatenate([[100.0], close[:-1]])
    return pd.DataFrame({"open": open_, "high": high, "low": low, "close": close})


def test_encoder_returns_correct_dim():
    enc = FeatureEncoder()
    bars = {"m5": _bars(100)}
    out = enc.encode(bars)
    assert out.shape == (DIR_FEATURE_DIM,)
    assert out.dtype == np.float32


def test_macro_block_is_zero():
    enc = FeatureEncoder()
    bars = {"m5": _bars(100)}
    out = enc.encode(bars)
    macro_offset = sum(d for k, d in BLOCK_DIMS.items() if k != "macro")
    macro_dim = BLOCK_DIMS["macro"]
    assert np.all(out[macro_offset:macro_offset + macro_dim] == 0.0)


def test_encoder_tolerates_missing_timeframes():
    enc = FeatureEncoder()
    out = enc.encode({})        # no bars at all
    assert out.shape == (DIR_FEATURE_DIM,)
    # All blocks gracefully zero on missing input
    assert np.all(out == 0.0)


def test_encoder_xasset_block_uses_correlation():
    enc = FeatureEncoder()
    main = _bars(100, seed=1)
    cross = {"GOLD": _bars(100, seed=2)}
    out = enc.encode({"m5": main}, cross_assets=cross)
    xasset_offset = sum(d for k, d in BLOCK_DIMS.items()
                        if k in ("m5", "h1", "h4", "h8", "d1",
                                 "spectral", "pattern", "statreg"))
    block = out[xasset_offset:xasset_offset + BLOCK_DIMS["xasset"]]
    # Correlation is in [-1, 1]; first slot should be a real number
    assert -1.0 <= float(block[0]) <= 1.0


def test_encoder_blocks_sum_to_total_dim():
    assert sum(BLOCK_DIMS.values()) == DIR_FEATURE_DIM
