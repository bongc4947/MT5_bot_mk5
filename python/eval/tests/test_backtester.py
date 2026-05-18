"""Acceptance tests for the backtester package. All ten tests must pass."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from eval.splits import purged_kfold_splits, combinatorial_purged_splits
from eval.slippage import SymbolCostModel, realized_cost
from eval.statistics import (
    deflated_sharpe, probabilistic_sharpe, diebold_mariano, reality_check,
)
from eval.exits import FixedSLTPExit, TripleBarrierEVExit
from eval.simulator import simulate, Signal
from eval.backtester import BacktestRequest, run_backtest, metrics_from_simresult


# ---- helpers ----------------------------------------------------------------

def _synthetic_bars(n: int, seed: int = 0, drift: float = 0.0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rets = rng.normal(drift, 0.001, size=n)
    close = 100.0 * np.exp(np.cumsum(rets))
    high = close * (1 + np.abs(rng.normal(0, 0.0005, n)))
    low  = close * (1 - np.abs(rng.normal(0, 0.0005, n)))
    open_ = np.concatenate([[100.0], close[:-1]])
    atr = pd.Series(close).pct_change().abs().rolling(14).mean().fillna(0.001).to_numpy() * close
    return pd.DataFrame({"open": open_, "high": high, "low": low, "close": close, "atr14": atr})


def _flat_sizer(_sig, _acct):
    return 0.01


def _baseline_cost():
    return SymbolCostModel(symbol="X", typical_spread=0.01, impact_coef=0.0,
                           commission_per_lot=0.0)


# ---- 1. splits --------------------------------------------------------------

def test_purged_kfold_no_overlap():
    n = 1000
    horizon = 20
    embargo_pct = 0.01
    embargo = int(n * embargo_pct)
    folds = list(purged_kfold_splits(n, n_folds=5, label_horizon=horizon, embargo_pct=embargo_pct))
    assert len(folds) == 5
    for tr, va in folds:
        assert np.intersect1d(tr, va).size == 0
        forbidden = set(range(va.min() - horizon, va.max() + 1 + embargo))
        assert all(t not in forbidden for t in tr), "purge violation"


def test_cpcv_path_count():
    paths = list(combinatorial_purged_splits(
        1000, n_groups=6, n_test_groups=2, label_horizon=20))
    assert len({p[2] for p in paths}) == 15


# ---- 2. costs ---------------------------------------------------------------

def test_costs_strictly_reduce_return():
    cm0 = SymbolCostModel(symbol="X", typical_spread=0.0)
    cm1 = SymbolCostModel(symbol="X", typical_spread=0.01)
    bars = _synthetic_bars(500, seed=1, drift=0.0001)
    sigs = [Signal(bar_idx=i, symbol="X", side=1, confidence=0.6, rr=2.0,
                   sl_price=float(bars.iloc[i]["close"]) - 0.5,
                   tp_price=float(bars.iloc[i]["close"]) + 1.0)
            for i in range(50, 450, 20)]
    r0 = simulate(bars=bars, signals=sigs, cost_model=cm0, sizer=_flat_sizer,
                  exit_policy=FixedSLTPExit())
    r1 = simulate(bars=bars, signals=sigs, cost_model=cm1, sizer=_flat_sizer,
                  exit_policy=FixedSLTPExit())
    assert r1.equity_curve[-1] < r0.equity_curve[-1]


# ---- 3. simulator equality with hand-rolled --------------------------------

def test_sized_simulator_matches_hand_rolled():
    bars = pd.DataFrame({
        "open":  [100.0, 100.5, 101.0, 102.0, 101.0],
        "high":  [100.5, 101.0, 102.5, 102.5, 101.5],
        "low":   [99.5, 100.0, 100.5, 100.5, 100.5],
        "close": [100.5, 101.0, 102.0, 101.0, 100.5],
        "atr14": [0.5] * 5,
    })
    cm = SymbolCostModel(symbol="X", typical_spread=0.0, commission_per_lot=0.0)
    # Single signal at bar 0; SL hit at bar 4 (low=100.5 ≤ 100.5)
    # Wait — let's pick clean barriers. Long at close=100.5; SL=99.0; TP=102.5 (hit at bar 2 high).
    sigs = [Signal(bar_idx=0, symbol="X", side=1, confidence=0.6, rr=2.0,
                   sl_price=99.0, tp_price=102.5)]
    sizer = lambda s, a: 1.0
    res = simulate(bars=bars, signals=sigs, cost_model=cm, sizer=sizer,
                   exit_policy=FixedSLTPExit())
    assert len(res.trades) == 1
    t = res.trades[0]
    # Entry at bar 0 close=100.5. TP=102.5. PnL = (102.5 - 100.5) * 1 lot * 1 side = 2.0
    assert t.exit_reason == "tp"
    assert t.exit_price == pytest.approx(102.5)
    assert t.realized_pnl == pytest.approx(2.0)


# ---- 4. exits ---------------------------------------------------------------

def test_triple_barrier_fires_correct_reason():
    bars = pd.DataFrame({
        "open":  [100.0, 100.0, 100.0, 100.0, 100.0],
        "high":  [100.5, 100.5, 100.5, 100.5, 100.5],
        "low":   [99.5,  99.5,  99.5,  99.5,  99.5],
        "close": [100.0, 100.0, 100.0, 100.0, 100.0],
        "atr14": [0.5] * 5,
    })
    cm = SymbolCostModel(symbol="X", typical_spread=0.0)
    # Long, SL=99.0 (won't hit, low=99.5), TP=101.0 (won't hit, high=100.5).
    # Time barrier set to 2 bars → expect 'time' exit.
    sigs = [Signal(bar_idx=0, symbol="X", side=1, confidence=0.6, rr=2.0,
                   sl_price=99.0, tp_price=101.0)]
    res = simulate(bars=bars, signals=sigs, cost_model=cm,
                   sizer=lambda s, a: 0.01,
                   exit_policy=TripleBarrierEVExit(time_barrier_bars=2, ev_check=False))
    assert len(res.trades) == 1
    assert res.trades[0].exit_reason == "time"


# ---- 5. statistics ----------------------------------------------------------

def test_dm_identical_strategies():
    rng = np.random.default_rng(0)
    losses = rng.normal(0.5, 0.1, size=200)
    stat, p = diebold_mariano(losses, losses.copy(), h=1)
    # Identical → DM stat ≈ 0, p ≈ 1
    assert abs(stat) < 1e-9 or math.isnan(stat)


def test_dm_oracle_vs_random():
    rng = np.random.default_rng(0)
    n = 300
    # A is much lower loss than B
    a = rng.normal(0.10, 0.05, size=n)
    b = rng.normal(0.50, 0.10, size=n)
    stat, p = diebold_mariano(a, b, h=1)
    assert stat < 0     # mean(a)-mean(b) < 0
    assert p < 0.01


def test_deflated_sharpe_more_trials_lower():
    """More trials → DSR penalises more."""
    n = 500
    sr = 1.5
    ds_1 = deflated_sharpe(sr, n_observations=n, n_trials=1)
    ds_100 = deflated_sharpe(sr, n_observations=n, n_trials=100)
    assert ds_1 > ds_100
    assert 0.0 <= ds_1 <= 1.0
    assert 0.0 <= ds_100 <= 1.0


def test_reality_check_random_strategies():
    """100 random strategies vs random benchmark → max-RC p > 0.05 (not significant)."""
    rng = np.random.default_rng(0)
    n_periods, n_strats = 200, 100
    cand = rng.normal(0, 0.01, size=(n_strats, n_periods))
    bench = rng.normal(0, 0.01, size=n_periods)
    p_vals = reality_check(cand, bench, n_bootstrap=300, rng=rng)
    # No strategy should be flagged significant after correcting
    min_p = min(p_vals.values())
    assert min_p > 0.05


# ---- 6. cost model behaviour ------------------------------------------------

def test_realized_cost_scales_with_vol():
    cm = SymbolCostModel(symbol="X", typical_spread=0.01, spread_vol_mult=1.5)
    c_low  = realized_cost(cost_model=cm, side=1, lot=0.1, vol_state=0.0, holding_bars=10)
    c_high = realized_cost(cost_model=cm, side=1, lot=0.1, vol_state=1.0, holding_bars=10)
    assert c_high > c_low
    # vol=0 spread cost = 0.01; vol=1 spread cost = 0.025
    assert c_low == pytest.approx(0.01, rel=1e-6)
    assert c_high == pytest.approx(0.025, rel=1e-6)


# ---- 7. end-to-end backtester run -------------------------------------------

def test_backtester_runs_end_to_end():
    bars = _synthetic_bars(500, seed=42, drift=0.0001)
    sigs = [Signal(bar_idx=i, symbol="X", side=1, confidence=0.6, rr=2.0,
                   sl_price=float(bars.iloc[i]["close"]) - 0.5,
                   tp_price=float(bars.iloc[i]["close"]) + 1.0)
            for i in range(40, 460, 20)]
    cm = _baseline_cost()
    req = BacktestRequest(
        symbol="X", bars=bars, signals=sigs,
        cost_model=cm, sizer=_flat_sizer, exit_policy=FixedSLTPExit(),
        splits="purged_kfold", n_folds=4, label_horizon=20,
    )
    report = run_backtest(req)
    assert report.n_total_trades > 0
    assert len(report.per_fold_metrics) >= 1
    assert isinstance(report.aggregate.sharpe, float)
