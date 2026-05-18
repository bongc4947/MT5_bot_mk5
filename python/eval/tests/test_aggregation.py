"""Tests for the fixed _aggregate_folds reconstruction of profit factor + sharpe."""

from __future__ import annotations

import math

from eval.backtester import _aggregate_folds, FoldMetrics, BacktestRequest
import pandas as pd


def _req() -> BacktestRequest:
    return BacktestRequest(
        symbol="X", bars=pd.DataFrame(), signals=[],
        cost_model=None, sizer=lambda s, a: 0.0,
        exit_policy=None, n_trials=1,
    )


def test_aggregate_recovers_profit_factor_from_folds():
    # Two folds, each with PF=2.0, EV=0.5, n_trades=10, win_rate=0.5
    f = FoldMetrics(n_trades=10, win_rate=0.5, profit_factor=2.0,
                    expected_value=0.5, sharpe=1.5, sortino=1.7,
                    max_drawdown=2.0, calmar=0.8, total_return=5.0)
    agg, ds = _aggregate_folds([f, f], _req())
    assert agg.n_trades == 20
    # PF = 2.0 from each fold, reconstructed gross_w/gross_l = 2.0
    assert abs(agg.profit_factor - 2.0) < 1e-6
    assert agg.total_return == 10.0
    assert agg.max_drawdown == 2.0
    assert math.isfinite(agg.sharpe)
    assert math.isfinite(ds)


def test_aggregate_handles_inf_pf_gracefully():
    f = FoldMetrics(n_trades=5, win_rate=1.0, profit_factor=float("inf"),
                    expected_value=1.0, sharpe=2.0, sortino=2.0,
                    max_drawdown=0.0, calmar=float("nan"), total_return=5.0)
    agg, _ = _aggregate_folds([f], _req())
    # No finite PFs to reconstruct from → nan PF (not crash)
    assert math.isinf(agg.profit_factor) or math.isnan(agg.profit_factor)


def test_aggregate_handles_no_trades():
    f = FoldMetrics(n_trades=0, win_rate=float("nan"), profit_factor=float("nan"),
                    expected_value=0.0, sharpe=float("nan"), sortino=float("nan"),
                    max_drawdown=0.0, calmar=float("nan"), total_return=0.0)
    agg, ds = _aggregate_folds([f], _req())
    assert agg.n_trades == 0
    assert math.isnan(agg.sharpe)


def test_aggregate_max_dd_is_pessimistic():
    f1 = FoldMetrics(10, 0.5, 1.5, 0.1, 1.0, 1.0, 5.0, 0.5, 1.0)
    f2 = FoldMetrics(10, 0.5, 1.5, 0.1, 1.0, 1.0, 9.0, 0.5, 1.0)
    agg, _ = _aggregate_folds([f1, f2], _req())
    assert agg.max_drawdown == 9.0
