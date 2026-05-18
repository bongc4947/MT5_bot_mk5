"""acceptance.py — Phase 1 & Phase 2 acceptance gates.

Phase 1 gate (sizer):  Sharpe Δ ≥ +0.15  OR  MDD reduction ≥ 20% with Sharpe Δ ≥ 0
Phase 2 gate (exits):  PF Δ ≥ +0.15      OR  payoff-ratio Δ ≥ +0.20 with PF Δ ≥ 0

Both gates run the same signal set through baseline vs treatment and compare
aggregate metrics from `BacktestReport`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

from .backtester import BacktestRequest, run_backtest, FoldMetrics


@dataclass
class GateResult:
    pass_gate:        bool
    reason:           str
    sharpe_baseline:  float
    sharpe_treatment: float
    sharpe_delta:     float
    mdd_baseline:     float
    mdd_treatment:    float
    mdd_reduction:    float
    pf_baseline:      float
    pf_treatment:     float
    pf_delta:         float
    payoff_baseline:  float
    payoff_treatment: float
    payoff_delta:     float
    n_trades_baseline: int
    n_trades_treatment: int


def _payoff_ratio_from_metrics(m: FoldMetrics) -> float:
    """Approximate payoff ratio from FoldMetrics."""
    pf = m.profit_factor
    wr = m.win_rate
    if not math.isfinite(pf) or not (0 < wr < 1):
        return float("nan")
    # PF = (wr * avg_win) / ((1-wr) * avg_loss) → payoff = avg_win/avg_loss = pf * (1-wr)/wr
    return pf * (1.0 - wr) / wr


def phase1_sizer_gate(
    *,
    baseline: BacktestRequest,
    treatment: BacktestRequest,
    sharpe_delta_threshold: float = 0.15,
    mdd_reduction_threshold: float = 0.20,
) -> GateResult:
    """Run baseline vs treatment with same signals; apply Phase 1 acceptance criteria."""
    base = run_backtest(baseline)
    treat = run_backtest(treatment)

    bagg = base.aggregate
    tagg = treat.aggregate

    sharpe_delta = _safe_sub(tagg.sharpe, bagg.sharpe)
    mdd_reduction = _safe_reduction(bagg.max_drawdown, tagg.max_drawdown)
    pf_delta = _safe_sub(tagg.profit_factor, bagg.profit_factor)
    pb = _payoff_ratio_from_metrics(bagg)
    pt = _payoff_ratio_from_metrics(tagg)
    payoff_delta = _safe_sub(pt, pb)

    if sharpe_delta >= sharpe_delta_threshold:
        passed, reason = True, "sharpe_delta_above_threshold"
    elif mdd_reduction >= mdd_reduction_threshold and sharpe_delta >= 0.0:
        passed, reason = True, "mdd_reduction_with_no_sharpe_loss"
    else:
        passed, reason = False, "neither_sharpe_nor_mdd_threshold_met"

    return GateResult(
        pass_gate=passed, reason=reason,
        sharpe_baseline=bagg.sharpe, sharpe_treatment=tagg.sharpe,
        sharpe_delta=sharpe_delta,
        mdd_baseline=bagg.max_drawdown, mdd_treatment=tagg.max_drawdown,
        mdd_reduction=mdd_reduction,
        pf_baseline=bagg.profit_factor, pf_treatment=tagg.profit_factor,
        pf_delta=pf_delta,
        payoff_baseline=pb, payoff_treatment=pt, payoff_delta=payoff_delta,
        n_trades_baseline=bagg.n_trades, n_trades_treatment=tagg.n_trades,
    )


def phase2_exit_gate(
    *,
    baseline: BacktestRequest,
    treatment: BacktestRequest,
    pf_delta_threshold: float = 0.15,
    payoff_delta_threshold: float = 0.20,
) -> GateResult:
    """Run baseline vs treatment with same sizer; apply Phase 2 acceptance criteria."""
    base = run_backtest(baseline)
    treat = run_backtest(treatment)

    bagg = base.aggregate
    tagg = treat.aggregate

    sharpe_delta = _safe_sub(tagg.sharpe, bagg.sharpe)
    mdd_reduction = _safe_reduction(bagg.max_drawdown, tagg.max_drawdown)
    pf_delta = _safe_sub(tagg.profit_factor, bagg.profit_factor)
    pb = _payoff_ratio_from_metrics(bagg)
    pt = _payoff_ratio_from_metrics(tagg)
    payoff_delta = _safe_sub(pt, pb)

    if pf_delta >= pf_delta_threshold:
        passed, reason = True, "pf_delta_above_threshold"
    elif payoff_delta >= payoff_delta_threshold and pf_delta >= 0.0:
        passed, reason = True, "payoff_improved_with_no_pf_loss"
    else:
        passed, reason = False, "neither_pf_nor_payoff_threshold_met"

    return GateResult(
        pass_gate=passed, reason=reason,
        sharpe_baseline=bagg.sharpe, sharpe_treatment=tagg.sharpe,
        sharpe_delta=sharpe_delta,
        mdd_baseline=bagg.max_drawdown, mdd_treatment=tagg.max_drawdown,
        mdd_reduction=mdd_reduction,
        pf_baseline=bagg.profit_factor, pf_treatment=tagg.profit_factor,
        pf_delta=pf_delta,
        payoff_baseline=pb, payoff_treatment=pt, payoff_delta=payoff_delta,
        n_trades_baseline=bagg.n_trades, n_trades_treatment=tagg.n_trades,
    )


def _safe_sub(a: float, b: float) -> float:
    if not (math.isfinite(a) and math.isfinite(b)):
        return float("nan")
    return float(a - b)


def _safe_reduction(baseline: float, treatment: float) -> float:
    """Returns positive value when treatment is lower (reduction in drawdown)."""
    if not (math.isfinite(baseline) and math.isfinite(treatment)) or baseline <= 0:
        return float("nan")
    return float((baseline - treatment) / baseline)
