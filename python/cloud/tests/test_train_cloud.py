"""End-to-end training test — trains a tiny Tier-S model and exports ONNX.

Marked slow-ish (a few seconds on CPU). It proves the whole cloud pipeline:
build arrays -> train -> export ONNX -> ONNX loads + runs.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from cloud.hardware import detect_environment
from cloud.model_tiers import TIER_S
from cloud.train_cloud import train_one
from data.synth import synth_ohlcv_bars


def test_train_one_tier_s_end_to_end(tmp_path):
    bars = synth_ohlcv_bars(2500, seed=7)
    env = detect_environment()
    res = train_one(
        bars=bars, tier=TIER_S, env=env, symbol="EURUSD", agent="PRISM",
        out_dir=tmp_path, epochs=1, lookback=64, horizon=8, verbose=False,
    )
    assert res.onnx_path.exists()
    assert res.meta_path.exists()
    assert res.tier == "S"
    assert 0.0 <= res.val_dir_acc <= 1.0
    assert res.params > 0
    assert res.n_train > 0 and res.n_val > 0


def test_trained_onnx_loads_and_runs(tmp_path):
    """The cloud artifact must drop straight into the live ONNX runtime."""
    ort = pytest.importorskip("onnxruntime")
    import numpy as np

    bars = synth_ohlcv_bars(2500, seed=8)
    env = detect_environment()
    res = train_one(
        bars=bars, tier=TIER_S, env=env, symbol="EURUSD", agent="PRISM",
        out_dir=tmp_path, epochs=1, lookback=64, horizon=8, verbose=False,
    )
    sess = ort.InferenceSession(str(res.onnx_path), providers=["CPUExecutionProvider"])
    x = np.random.randn(3, 64, 8).astype(np.float32)
    out = sess.run(None, {"x": x})[0]
    assert out.shape == (3, 1)
    assert float(out.min()) >= 0.0 and float(out.max()) <= 1.0


def test_trained_onnx_meta_has_tier_and_checksum(tmp_path):
    import json
    bars = synth_ohlcv_bars(2500, seed=9)
    env = detect_environment()
    res = train_one(
        bars=bars, tier=TIER_S, env=env, symbol="EURUSD", agent="PRISM",
        out_dir=tmp_path, epochs=1, lookback=64, horizon=8, verbose=False,
    )
    meta = json.loads(res.meta_path.read_text())
    assert meta["tier"] == "S"
    assert meta["output"] == "p_up"
    assert len(meta["checksum"]) == 16
    assert meta["lookback"] == 64
