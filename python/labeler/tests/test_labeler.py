"""Tests for triple-barrier labeler and optimal-k Leung trailing."""

from __future__ import annotations

import numpy as np
import pandas as pd

from labeler.triple_barrier import triple_barrier_labels, BarrierConfig
from labeler.optimal_k import optimal_trailing_k


def _bars(closes, atr_val=0.5):
    n = len(closes)
    closes = np.array(closes, dtype=float)
    return pd.DataFrame({
        "open": closes, "high": closes + 0.1, "low": closes - 0.1,
        "close": closes, "atr14": [atr_val] * n,
    })


def test_triple_barrier_tp_fires():
    # Long entry at 100. TP barrier = 100 + 2*0.5 = 101 → hit at bar 5.
    closes = [100, 100.5, 101.5, 100.0, 100.0, 102.0, 100.0]
    bars = _bars(closes, atr_val=0.5)
    bars["high"] = [100.5, 101.0, 102.0, 100.5, 100.5, 102.5, 100.5]
    bars["low"]  = [99.5, 99.5, 100.0, 99.0, 99.0, 99.0, 99.0]
    labels = triple_barrier_labels(bars, entry_indices=np.array([0]),
                                   sides=np.array([1]),
                                   config=BarrierConfig(upper_tp_mult=2.0,
                                                        lower_sl_mult=2.0,
                                                        time_barrier_bars=10))
    assert len(labels) == 1
    lab = labels[0]
    assert lab.barrier_type == "tp"
    assert lab.realized_R > 0


def test_triple_barrier_sl_fires():
    closes = [100, 99.0, 99.0, 99.0]
    bars = _bars(closes, atr_val=0.5)
    bars["low"] = [99.5, 98.5, 99.0, 99.0]
    labels = triple_barrier_labels(bars, entry_indices=np.array([0]),
                                   sides=np.array([1]),
                                   config=BarrierConfig(upper_tp_mult=5.0,
                                                        lower_sl_mult=2.0,
                                                        time_barrier_bars=10))
    assert len(labels) == 1
    assert labels[0].barrier_type == "sl"
    assert labels[0].realized_R < 0


def test_triple_barrier_time_fires():
    # No barrier hit; expect 'time'
    closes = [100, 100.05, 100.05, 100.05, 100.05, 100.05]
    bars = _bars(closes, atr_val=0.5)
    bars["high"] = [100.1] * 6
    bars["low"]  = [99.9] * 6
    labels = triple_barrier_labels(bars, entry_indices=np.array([0]),
                                   sides=np.array([1]),
                                   config=BarrierConfig(upper_tp_mult=5.0,
                                                        lower_sl_mult=5.0,
                                                        time_barrier_bars=3))
    assert len(labels) == 1
    assert labels[0].barrier_type == "time"


def test_optimal_k_recovers_obvious_optimum():
    # Path: rises sharply, then collapses. The optimal k is small (tight trail).
    entry = 100.0
    forward_high = np.array([100.5, 101.0, 102.0, 102.0, 100.0])
    forward_low  = np.array([99.5,  100.0, 101.0, 100.5, 95.0])
    forward_close = np.array([100.5, 101.0, 102.0, 100.7, 95.0])
    best_k, pnl = optimal_trailing_k(
        entry_price=entry, side=1,
        forward_highs=forward_high, forward_lows=forward_low,
        forward_closes=forward_close, atr_at_entry=0.5,
        candidate_ks=np.linspace(0.5, 4.0, 8),
    )
    # The optimal exit is right after the peak (k small).
    # Fallback exit (no trail) would yield -5 PnL; the trailing should yield > 0.
    assert pnl > 0
