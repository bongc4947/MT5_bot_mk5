"""metrics.py — single source for performance metrics.

All functions accept plain numpy arrays. Annualization is configurable.
Used by both backtester and live monitor.
"""

from __future__ import annotations

import math
from typing import Iterable

import numpy as np

ANNUALIZATION = {"M1": 525_600, "M5": 105_120, "M15": 35_040,
                 "H1": 8_760, "H4": 2_190, "D1": 252}


def sharpe(returns: np.ndarray, *, bar: str = "M5", risk_free_per_period: float = 0.0) -> float:
    r = np.asarray(returns, dtype=np.float64).reshape(-1)
    if r.size < 2:
        return float("nan")
    excess = r - risk_free_per_period
    sd = excess.std(ddof=1)
    if sd <= 1e-12:
        return float("nan")
    ann = ANNUALIZATION.get(bar, 105_120)
    return float(excess.mean() / sd * math.sqrt(ann))


def sortino(returns: np.ndarray, *, bar: str = "M5", target: float = 0.0) -> float:
    r = np.asarray(returns, dtype=np.float64).reshape(-1)
    if r.size < 2:
        return float("nan")
    downside = r[r < target] - target
    if downside.size < 2:
        return float("nan")
    sd = downside.std(ddof=1)
    if sd <= 1e-12:
        return float("nan")
    ann = ANNUALIZATION.get(bar, 105_120)
    return float((r.mean() - target) / sd * math.sqrt(ann))


def max_drawdown_pct(equity: np.ndarray) -> float:
    eq = np.asarray(equity, dtype=np.float64).reshape(-1)
    if eq.size == 0:
        return 0.0
    peak = np.maximum.accumulate(eq)
    dd = (peak - eq) / np.maximum(peak, 1e-9)
    return float(dd.max())


def calmar(equity: np.ndarray, *, bar: str = "M5") -> float:
    eq = np.asarray(equity, dtype=np.float64).reshape(-1)
    if eq.size < 2:
        return float("nan")
    rets = np.diff(eq) / np.maximum(eq[:-1], 1e-9)
    ann = ANNUALIZATION.get(bar, 105_120)
    cagr = rets.mean() * ann
    mdd = max_drawdown_pct(eq)
    if mdd <= 1e-12:
        return float("nan")
    return float(cagr / mdd)


def profit_factor(per_trade_pnl: np.ndarray) -> float:
    p = np.asarray(per_trade_pnl, dtype=np.float64)
    if p.size == 0:
        return float("nan")
    wins = p[p > 0].sum()
    losses = -p[p < 0].sum()
    if losses <= 1e-12:
        return float("inf") if wins > 0 else float("nan")
    return float(wins / losses)


def expectancy(per_trade_pnl: np.ndarray) -> float:
    p = np.asarray(per_trade_pnl, dtype=np.float64)
    if p.size == 0:
        return float("nan")
    return float(p.mean())


def hit_rate(per_trade_pnl: np.ndarray) -> float:
    p = np.asarray(per_trade_pnl, dtype=np.float64)
    if p.size == 0:
        return float("nan")
    return float((p > 0).mean())


def payoff_ratio(per_trade_pnl: np.ndarray) -> float:
    p = np.asarray(per_trade_pnl, dtype=np.float64)
    wins = p[p > 0]
    losses = -p[p < 0]
    if losses.size == 0 or wins.size == 0:
        return float("nan")
    return float(wins.mean() / losses.mean())


def ulcer_index(equity: np.ndarray) -> float:
    eq = np.asarray(equity, dtype=np.float64).reshape(-1)
    if eq.size == 0:
        return float("nan")
    peak = np.maximum.accumulate(eq)
    dd_pct = (peak - eq) / np.maximum(peak, 1e-9)
    return float(math.sqrt(np.mean(dd_pct ** 2)))


def recovery_factor(equity: np.ndarray) -> float:
    eq = np.asarray(equity, dtype=np.float64).reshape(-1)
    if eq.size < 2:
        return float("nan")
    total = eq[-1] - eq[0]
    mdd = (np.maximum.accumulate(eq) - eq).max()
    if mdd <= 1e-12:
        return float("nan")
    return float(total / mdd)


def mar_ratio(equity: np.ndarray, *, bar: str = "M5") -> float:
    """MAR = CAGR / MaxDD; same as Calmar in our convention."""
    return calmar(equity, bar=bar)


def full_metrics_dict(
    *,
    per_trade_pnl: np.ndarray,
    equity:        np.ndarray,
    bar:           str = "M5",
) -> dict:
    rets = np.diff(equity) / np.maximum(equity[:-1], 1e-9) if equity.size > 1 else np.array([])
    return {
        "n_trades":       int(per_trade_pnl.size),
        "sharpe":         sharpe(rets, bar=bar),
        "sortino":        sortino(rets, bar=bar),
        "calmar":         calmar(equity, bar=bar),
        "max_dd_pct":     max_drawdown_pct(equity),
        "profit_factor":  profit_factor(per_trade_pnl),
        "expectancy":     expectancy(per_trade_pnl),
        "hit_rate":       hit_rate(per_trade_pnl),
        "payoff_ratio":   payoff_ratio(per_trade_pnl),
        "ulcer_index":    ulcer_index(equity),
        "recovery_factor": recovery_factor(equity),
        "mar":            mar_ratio(equity, bar=bar),
        "total_return":   float(equity[-1] - equity[0]) if equity.size else 0.0,
    }
