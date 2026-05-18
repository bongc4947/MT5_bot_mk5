"""Tests for StrategyAdapter."""

from __future__ import annotations

import numpy as np
import pandas as pd

from live.strategy_adapter import StrategyAdapter, AdapterConfig
from live.onnx_session import StubSession
from live.hot_reload import HotReloadableSession
from live.feature_encoder import FeatureEncoder


def _bar_provider_factory(p_dir_signal: float):
    """Returns a bar_provider that emits synthetic recent OHLCV."""
    rng = np.random.default_rng(0)
    bars = pd.DataFrame({
        "open":  100 + rng.normal(0, 0.1, 100),
        "high":  100 + rng.normal(0.2, 0.1, 100),
        "low":   100 - rng.normal(0.2, 0.1, 100),
        "close": 100 + rng.normal(0, 0.1, 100),
    })
    def _get(symbol):
        return {"open": 100.0, "high": 100.5, "low": 99.5, "close": 100.0,
                "atr14": 0.5,
                "rates": bars.to_dict("records")}
    return _get


def _make_adapter(tmp_path, p_dir: float, conf_thr: float = 0.55,
                  unc_thr: float = 0.5):
    model_path = tmp_path / "stub.onnx"
    model_path.write_bytes(b"\x00")
    sess = HotReloadableSession(model_path,
                                 factory=lambda p: StubSession(
                                     lambda x: np.array([[p_dir]])))
    cfg = AdapterConfig(symbol="X", confidence_threshold=conf_thr,
                        uncertainty_threshold=unc_thr,
                        sl_atr_mult=1.0, tp_atr_mult=2.0,
                        use_mc_dropout=False)
    return StrategyAdapter(cfg, session=sess,
                           bar_provider=_bar_provider_factory(p_dir),
                           encoder=FeatureEncoder())


def test_adapter_emits_long_signal_on_high_p(tmp_path):
    a = _make_adapter(tmp_path, p_dir=0.85)
    sig = a.maybe_signal()
    assert sig is not None
    assert sig.side == 1
    assert sig.confidence >= 0.55
    assert sig.tp_price > sig.sl_price


def test_adapter_emits_short_signal_on_low_p(tmp_path):
    a = _make_adapter(tmp_path, p_dir=0.15)
    sig = a.maybe_signal()
    assert sig is not None
    assert sig.side == -1
    assert sig.tp_price < sig.sl_price


def test_adapter_rejects_when_below_confidence(tmp_path):
    a = _make_adapter(tmp_path, p_dir=0.52, conf_thr=0.55)
    sig = a.maybe_signal()
    # margin = 0.02, conf = 0.52 < 0.55
    assert sig is None


def test_adapter_as_signal_provider_callable(tmp_path):
    a = _make_adapter(tmp_path, p_dir=0.8)
    provider = a.as_signal_provider()
    sigs = provider()
    assert len(sigs) == 1


def test_adapter_provider_returns_empty_when_no_edge(tmp_path):
    a = _make_adapter(tmp_path, p_dir=0.50)
    provider = a.as_signal_provider()
    assert provider() == []
