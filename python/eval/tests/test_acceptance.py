"""Tests for Phase 1 / Phase 2 acceptance harnesses."""

from __future__ import annotations

import numpy as np
import pandas as pd

from eval.acceptance import phase1_sizer_gate, phase2_exit_gate
from eval.backtester import BacktestRequest
from eval.exits import FixedSLTPExit, TripleBarrierEVExit
from eval.simulator import Signal
from eval.slippage import SymbolCostModel


def _bars(n=600, seed=1, drift=0.0001):
    rng = np.random.default_rng(seed)
    rets = rng.normal(drift, 0.001, size=n)
    close = 100.0 * np.exp(np.cumsum(rets))
    high = close * (1 + np.abs(rng.normal(0, 0.0005, n)))
    low = close * (1 - np.abs(rng.normal(0, 0.0005, n)))
    open_ = np.concatenate([[100.0], close[:-1]])
    atr = pd.Series(close).pct_change().abs().rolling(14).mean().fillna(0.001).to_numpy() * close
    return pd.DataFrame({"open": open_, "high": high, "low": low,
                         "close": close, "atr14": atr})


def _signals(bars, every_n=20):
    sigs = []
    for i in range(40, len(bars) - 40, every_n):
        c = float(bars.iloc[i]["close"])
        a = float(bars.iloc[i]["atr14"])
        sigs.append(Signal(bar_idx=i, symbol="X", side=1, confidence=0.62,
                           rr=2.0, sl_price=c - a, tp_price=c + 2 * a))
    return sigs


def test_phase1_gate_runs_and_returns_decision():
    bars = _bars(600)
    sigs = _signals(bars)
    cm = SymbolCostModel(symbol="X", typical_spread=0.005)

    fixed_sizer = lambda s, a: 0.01
    kelly_sizer = lambda s, a: 0.05    # bigger lots = more risk

    base = BacktestRequest(symbol="X", bars=bars, signals=sigs,
                           cost_model=cm, sizer=fixed_sizer,
                           exit_policy=FixedSLTPExit(),
                           splits="purged_kfold", n_folds=3, label_horizon=20)
    treat = BacktestRequest(symbol="X", bars=bars, signals=sigs,
                            cost_model=cm, sizer=kelly_sizer,
                            exit_policy=FixedSLTPExit(),
                            splits="purged_kfold", n_folds=3, label_horizon=20)
    result = phase1_sizer_gate(baseline=base, treatment=treat)
    # Decision should always populate fields, regardless of pass/fail
    assert isinstance(result.pass_gate, bool)
    assert isinstance(result.reason, str)
    assert result.n_trades_baseline > 0
    assert result.n_trades_treatment > 0


def test_phase2_gate_compares_exit_policies():
    bars = _bars(600)
    sigs = _signals(bars)
    cm = SymbolCostModel(symbol="X", typical_spread=0.005)
    sizer = lambda s, a: 0.01

    base = BacktestRequest(symbol="X", bars=bars, signals=sigs,
                           cost_model=cm, sizer=sizer,
                           exit_policy=FixedSLTPExit(),
                           splits="purged_kfold", n_folds=3, label_horizon=20)
    treat = BacktestRequest(symbol="X", bars=bars, signals=sigs,
                            cost_model=cm, sizer=sizer,
                            exit_policy=TripleBarrierEVExit(time_barrier_bars=48,
                                                             ev_check=False),
                            splits="purged_kfold", n_folds=3, label_horizon=20)
    result = phase2_exit_gate(baseline=base, treatment=treat)
    assert isinstance(result.pass_gate, bool)
    assert isinstance(result.reason, str)
