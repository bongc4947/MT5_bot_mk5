"""Tests for the metrics catalog."""

from __future__ import annotations

import numpy as np

from ops.metrics import (
    sharpe, sortino, calmar, max_drawdown_pct, profit_factor,
    expectancy, hit_rate, payoff_ratio, ulcer_index, recovery_factor,
    full_metrics_dict,
)


def test_sharpe_positive_on_drift():
    rng = np.random.default_rng(0)
    rets = rng.normal(0.001, 0.005, size=1000)
    s = sharpe(rets, bar="M5")
    assert s > 0


def test_sharpe_handles_zero_variance():
    s = sharpe(np.array([0.001] * 100))
    assert np.isnan(s)


def test_max_drawdown_pct_simple():
    eq = np.array([100, 110, 90, 95, 100])
    mdd = max_drawdown_pct(eq)
    # peak=110, trough=90 → 20/110 ≈ 0.1818
    assert mdd == np.float64(20 / 110)


def test_profit_factor_basic():
    pnls = np.array([1.0, -0.5, 2.0, -1.0])
    pf = profit_factor(pnls)
    # gross_win = 3.0, gross_loss = 1.5 → PF = 2.0
    assert abs(pf - 2.0) < 1e-9


def test_full_metrics_dict_runs():
    rng = np.random.default_rng(0)
    pnls = rng.normal(0.05, 1.0, size=200)
    eq = 10_000 + np.cumsum(pnls)
    d = full_metrics_dict(per_trade_pnl=pnls, equity=eq)
    assert d["n_trades"] == 200
    assert "sharpe" in d and "calmar" in d and "ulcer_index" in d
