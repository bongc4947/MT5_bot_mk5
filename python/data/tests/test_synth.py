"""Tests for synthetic data fixtures."""

from __future__ import annotations

import pandas as pd

from data.synth import synth_ohlcv_bars, synth_resolved_signals_csv, synth_tick_bars
from eval.sizer_replay import parse_resolved_signals_csv


def test_synth_ohlcv_has_required_columns():
    df = synth_ohlcv_bars(500)
    for c in ("open", "high", "low", "close", "tick_volume", "atr14"):
        assert c in df.columns
    assert len(df) == 500
    # high >= max(open,close); low <= min(open,close)
    assert (df["high"] >= df[["open", "close"]].max(axis=1) - 1e-9).all()
    assert (df["low"]  <= df[["open", "close"]].min(axis=1) + 1e-9).all()


def test_synth_ohlcv_deterministic_with_seed():
    a = synth_ohlcv_bars(200, seed=42)
    b = synth_ohlcv_bars(200, seed=42)
    pd.testing.assert_frame_equal(a, b)


def test_synth_resolved_signals_roundtrip(tmp_path):
    bars = synth_ohlcv_bars(500, seed=1)
    csv = synth_resolved_signals_csv(bars, tmp_path / "sigs.csv", every_n=20)
    sigs = parse_resolved_signals_csv(csv)
    assert len(sigs) > 0
    assert sigs[0].symbol == "EURUSD"
    assert sigs[0].rr > 0


def test_synth_tick_bars_basic_shape():
    df = synth_tick_bars(1000, seed=2)
    assert "volume" in df.columns
    assert (df["volume"] > 0).all()
    assert "n_ticks" in df.columns
