"""Tests for parallel_sweep — uses serial fallback to avoid Windows fork issues in CI."""

from __future__ import annotations

import numpy as np
import pandas as pd

from eval.parallel_sweep import parallel_sweep_phase1
from eval.sweep import SymbolSweepInput
from eval.exits import FixedSLTPExit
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
    return [Signal(i, "X", 1, 0.62, 2.0,
                   float(bars.iloc[i]["close"]) - float(bars.iloc[i]["atr14"]),
                   float(bars.iloc[i]["close"]) + 2 * float(bars.iloc[i]["atr14"]))
            for i in range(40, len(bars) - 40, every_n)]


def test_parallel_sweep_serial_path():
    inputs = []
    for sym in ("A", "B", "C"):
        b = _bars(seed=ord(sym))
        inputs.append(SymbolSweepInput(symbol=sym, bars=b, signals=_sigs(b),
                                       cost_model=SymbolCostModel(symbol=sym,
                                                                  typical_spread=0.005)))
    rep = parallel_sweep_phase1(
        inputs,
        baseline_sizer=lambda s, a: 0.01,
        treatment_sizer=lambda s, a: 0.05,
        exit_policy=FixedSLTPExit(),
        n_folds=3, n_workers=1,        # force serial path
    )
    assert rep.phase == "phase1"
    assert len(rep.per_symbol) == 3
    assert rep.n_pass + rep.n_fail == 3
