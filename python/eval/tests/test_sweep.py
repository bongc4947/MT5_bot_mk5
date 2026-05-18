"""Tests for the multi-symbol sweep runner."""

from __future__ import annotations

import numpy as np
import pandas as pd

from eval.sweep import sweep_phase1, sweep_phase2, SymbolSweepInput
from eval.exits import FixedSLTPExit, TripleBarrierEVExit
from eval.simulator import Signal
from eval.slippage import SymbolCostModel


def _bars(n=400, seed=1):
    rng = np.random.default_rng(seed)
    rets = rng.normal(0.0001, 0.001, size=n)
    close = 100.0 * np.exp(np.cumsum(rets))
    high = close * (1 + np.abs(rng.normal(0, 0.0005, n)))
    low = close * (1 - np.abs(rng.normal(0, 0.0005, n)))
    open_ = np.concatenate([[100.0], close[:-1]])
    atr = pd.Series(close).pct_change().abs().rolling(14).mean().fillna(0.001).to_numpy() * close
    return pd.DataFrame({"open": open_, "high": high, "low": low,
                         "close": close, "atr14": atr})


def _sigs(bars, every_n=20):
    out = []
    for i in range(40, len(bars) - 40, every_n):
        c = float(bars.iloc[i]["close"])
        a = float(bars.iloc[i]["atr14"])
        out.append(Signal(i, "X", 1, 0.62, 2.0, c - a, c + 2 * a))
    return out


def test_sweep_phase1_runs_across_multiple_symbols():
    inputs = []
    for sym in ("A", "B", "C"):
        bars = _bars(seed=ord(sym))
        sigs = _sigs(bars)
        inputs.append(SymbolSweepInput(symbol=sym, bars=bars, signals=sigs,
                                       cost_model=SymbolCostModel(symbol=sym,
                                                                  typical_spread=0.005)))
    rep = sweep_phase1(
        inputs,
        baseline_sizer=lambda s, a: 0.01,
        treatment_sizer=lambda s, a: 0.05,
        exit_policy=FixedSLTPExit(),
        n_folds=3, n_pass_required_pct=0.5,
    )
    assert rep.phase == "phase1"
    assert len(rep.per_symbol) == 3
    assert rep.n_pass + rep.n_fail == 3


def test_sweep_phase2_compares_exit_policies():
    inputs = []
    for sym in ("A", "B"):
        bars = _bars(seed=ord(sym))
        sigs = _sigs(bars)
        inputs.append(SymbolSweepInput(symbol=sym, bars=bars, signals=sigs,
                                       cost_model=SymbolCostModel(symbol=sym,
                                                                  typical_spread=0.005)))
    rep = sweep_phase2(
        inputs, sizer=lambda s, a: 0.01,
        baseline_exit=FixedSLTPExit(),
        treatment_exit=TripleBarrierEVExit(time_barrier_bars=48, ev_check=False),
        n_folds=3, n_pass_required_pct=0.5,
    )
    assert rep.phase == "phase2"
    assert len(rep.per_symbol) == 2


def test_sweep_overall_pass_threshold():
    """If only 1 of 3 passes and threshold is 60%, overall must fail."""
    inputs = []
    for sym in ("A", "B", "C"):
        bars = _bars(seed=ord(sym))
        sigs = _sigs(bars)
        inputs.append(SymbolSweepInput(symbol=sym, bars=bars, signals=sigs,
                                       cost_model=SymbolCostModel(symbol=sym,
                                                                  typical_spread=0.005)))
    # Use thresholds so high that nothing passes
    rep = sweep_phase1(
        inputs,
        baseline_sizer=lambda s, a: 0.01,
        treatment_sizer=lambda s, a: 0.01,    # identical → no improvement
        exit_policy=FixedSLTPExit(),
        sharpe_delta_threshold=10.0,
        mdd_reduction_threshold=10.0,
        n_pass_required_pct=0.6,
    )
    assert not rep.overall_pass
