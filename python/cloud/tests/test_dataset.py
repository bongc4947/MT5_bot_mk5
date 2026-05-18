"""Tests for cloud.dataset — feature channels + window/label construction."""

from __future__ import annotations

import numpy as np
import pytest

from cloud.dataset import build_training_arrays, load_bundle, N_CHANNELS
from data.synth import synth_ohlcv_bars


def test_build_arrays_shapes():
    bars = synth_ohlcv_bars(2000, seed=1)
    arr = build_training_arrays(bars, lookback=128, horizon=12)
    n = len(arr["X"])
    assert arr["X"].shape == (n, 128, N_CHANNELS)
    assert arr["y_dir"].shape == (n,)
    assert arr["y_vol"].shape == (n,)
    assert arr["y_ret"].shape == (n,)


def test_build_arrays_labels_are_three_class():
    bars = synth_ohlcv_bars(2000, seed=2)
    arr = build_training_arrays(bars, lookback=64, horizon=8)
    assert set(np.unique(arr["y_dir"])).issubset({0, 1, 2})


def test_build_arrays_no_nans():
    bars = synth_ohlcv_bars(1500, seed=3)
    arr = build_training_arrays(bars, lookback=64, horizon=8)
    assert not np.isnan(arr["X"]).any()
    assert not np.isnan(arr["y_vol"]).any()


def test_build_arrays_rejects_too_little_data():
    bars = synth_ohlcv_bars(100, seed=4)
    with pytest.raises(ValueError):
        build_training_arrays(bars, lookback=256, horizon=12)


def test_load_bundle_empty_dir_returns_empty(tmp_path):
    assert load_bundle(tmp_path) == {}


def test_load_bundle_reads_parquet(tmp_path):
    bars = synth_ohlcv_bars(500, seed=5)
    (tmp_path).mkdir(exist_ok=True)
    bars.to_parquet(tmp_path / "HYDRA5_FEAT_EURUSD_M5.parquet")
    bundle = load_bundle(tmp_path)
    assert "EURUSD" in bundle
    assert len(bundle["EURUSD"]) == 500
