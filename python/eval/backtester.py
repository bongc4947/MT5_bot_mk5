"""backtester.py — top-level orchestrator + CLI."""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Literal, Optional

import numpy as np
import pandas as pd

from .splits import purged_kfold_splits, combinatorial_purged_splits
from .slippage import SymbolCostModel, load_cost_models
from .simulator import simulate, SimResult, Signal
from .exits import ExitPolicy, FixedSLTPExit, TripleBarrierEVExit
from .statistics import deflated_sharpe
from .sizer_replay import parse_resolved_signals_csv

ANNUALIZATION = {"M1": 525_600, "M5": 105_120, "M15": 35_040,
                 "H1": 8_760, "H4": 2_190, "D1": 252}


# -----------------------------------------------------------------------------

@dataclass
class FoldMetrics:
    n_trades:      int
    win_rate:      float
    profit_factor: float
    expected_value: float
    sharpe:        float
    sortino:       float
    max_drawdown:  float
    calmar:        float
    total_return:  float

    def as_dict(self) -> dict:
        return {k: (None if (isinstance(v, float) and (math.isnan(v) or math.isinf(v))) else v)
                for k, v in self.__dict__.items()}


def metrics_from_simresult(result: SimResult, *, bar_size: str = "M5") -> FoldMetrics:
    pnls, _ = result.to_pnl_arrays()
    n = pnls.size
    if n == 0:
        return FoldMetrics(0, float("nan"), float("nan"), 0.0,
                           float("nan"), float("nan"), 0.0, float("nan"), 0.0)
    wins = pnls > 0
    win_rate = float(wins.mean())
    gp = float(pnls[wins].sum())
    gl = float(-pnls[~wins].sum())
    pf = (gp / gl) if gl > 1e-12 else float("inf")
    eq = result.equity_curve
    peak = np.maximum.accumulate(eq)
    dd = peak - eq
    max_dd = float(dd.max()) if dd.size else 0.0

    # Period-return Sharpe on equity curve diffs
    rets = np.diff(eq) / np.maximum(eq[:-1], 1e-9)
    if rets.size > 1 and rets.std(ddof=1) > 1e-12:
        ann = ANNUALIZATION.get(bar_size, 105_120)
        sharpe = float(rets.mean() / rets.std(ddof=1) * math.sqrt(ann))
        downside = rets[rets < 0]
        sd = downside.std(ddof=1) if downside.size > 1 else 0.0
        sortino = float(rets.mean() / sd * math.sqrt(ann)) if sd > 1e-12 else float("nan")
    else:
        sharpe = float("nan")
        sortino = float("nan")

    total_ret = float(eq[-1] - eq[0])
    if max_dd > 1e-12 and not math.isnan(sharpe):
        cagr = rets.mean() * ANNUALIZATION.get(bar_size, 105_120) * eq[0]
        calmar = cagr / max_dd
    else:
        calmar = float("nan")

    return FoldMetrics(
        n_trades=int(n),
        win_rate=round(win_rate, 4),
        profit_factor=round(pf, 4) if math.isfinite(pf) else float("inf"),
        expected_value=round(float(pnls.mean()), 6),
        sharpe=round(sharpe, 4) if math.isfinite(sharpe) else float("nan"),
        sortino=round(sortino, 4) if math.isfinite(sortino) else float("nan"),
        max_drawdown=round(max_dd, 6),
        calmar=round(calmar, 4) if math.isfinite(calmar) else float("nan"),
        total_return=round(total_ret, 6),
    )


# -----------------------------------------------------------------------------

@dataclass
class BacktestRequest:
    symbol:       str
    bars:         pd.DataFrame
    signals:      list[Signal]
    cost_model:   SymbolCostModel
    sizer:        Callable
    exit_policy:  ExitPolicy
    splits:       Literal["walk_forward", "purged_kfold", "cpcv"] = "purged_kfold"
    n_folds:      int = 5
    n_groups:     int = 6
    n_test_groups: int = 2
    label_horizon: int = 20
    embargo_pct:  float = 0.01
    n_trials:     int = 1
    initial_equity: float = 10_000.0
    bar_size:     str = "M5"


@dataclass
class BacktestReport:
    request_summary:  dict
    per_fold_metrics: list[FoldMetrics]
    aggregate:        FoldMetrics
    deflated_sharpe:  float
    cost_breakdown:   dict[str, float]
    n_total_trades:   int

    def to_json(self) -> str:
        return json.dumps({
            "request": self.request_summary,
            "per_fold": [m.as_dict() for m in self.per_fold_metrics],
            "aggregate": self.aggregate.as_dict(),
            "deflated_sharpe": self.deflated_sharpe,
            "cost_breakdown": self.cost_breakdown,
            "n_total_trades": self.n_total_trades,
        }, indent=2, default=str)


def _aggregate_folds(per_fold: list[FoldMetrics],
                     req: BacktestRequest) -> tuple[FoldMetrics, float]:
    """Sensible per-fold metric aggregation.

    - n_trades        = sum
    - win_rate        = trade-weighted mean of fold win rates
    - profit_factor   = (sum of gross_profits) / (sum of gross_losses), reconstructed
                        from per-fold (PF, win_rate, EV, n_trades) — finite folds only
    - expected_value  = trade-weighted mean
    - sharpe / sortino = trade-weighted mean of fold values, ignoring NaN
    - max_drawdown    = max across folds (worst single-fold drawdown — pessimistic)
    - calmar          = trade-weighted mean ignoring NaN
    - total_return    = sum
    - deflated_sharpe = computed on the aggregated sharpe with N = total trades
    """
    weights = np.array([max(0, m.n_trades) for m in per_fold], dtype=np.float64)
    wsum = float(weights.sum())

    def wmean(values, mask=None):
        v = np.array(values, dtype=np.float64)
        w = weights.copy()
        if mask is not None:
            keep = np.array(mask, dtype=bool)
            v = v[keep]; w = w[keep]
        finite = np.isfinite(v)
        v = v[finite]; w = w[finite]
        ws = w.sum()
        return float((v * w).sum() / ws) if ws > 0 else float("nan")

    n_trades = int(wsum)
    win_rate = wmean([m.win_rate for m in per_fold])
    ev       = wmean([m.expected_value for m in per_fold])
    sharpe   = wmean([m.sharpe for m in per_fold])
    sortino  = wmean([m.sortino for m in per_fold])
    calmar   = wmean([m.calmar for m in per_fold])
    total    = float(sum(m.total_return for m in per_fold))
    max_dd   = float(max((m.max_drawdown for m in per_fold), default=0.0))

    # Profit factor reconstructed from per-fold gross win/loss
    gross_w = 0.0; gross_l = 0.0
    for m in per_fold:
        if not (math.isfinite(m.profit_factor) and m.n_trades > 0
                and 0 < m.win_rate < 1):
            continue
        # gross_loss * pf == gross_win, and gross_win - gross_loss == ev * n_trades
        # let L = gross_loss; W = pf * L; W - L = ev*n => L*(pf-1) = ev*n
        if abs(m.profit_factor - 1.0) < 1e-9:
            continue
        L = (m.expected_value * m.n_trades) / (m.profit_factor - 1.0)
        if L <= 0:
            # Sign flip means losing fold; reconstruct via |EV| accounting
            L = abs(m.expected_value * m.n_trades) / max(1e-9, abs(m.profit_factor - 1.0))
        W = m.profit_factor * L
        gross_w += W
        gross_l += L
    if gross_l > 1e-12:
        pf = gross_w / gross_l
    elif gross_w > 0:
        pf = float("inf")
    else:
        pf = float("nan")

    agg = FoldMetrics(
        n_trades=n_trades,
        win_rate=round(win_rate, 4) if math.isfinite(win_rate) else float("nan"),
        profit_factor=round(pf, 4) if math.isfinite(pf) else pf,
        expected_value=round(ev, 6) if math.isfinite(ev) else float("nan"),
        sharpe=round(sharpe, 4) if math.isfinite(sharpe) else float("nan"),
        sortino=round(sortino, 4) if math.isfinite(sortino) else float("nan"),
        max_drawdown=round(max_dd, 6),
        calmar=round(calmar, 4) if math.isfinite(calmar) else float("nan"),
        total_return=round(total, 6),
    )
    ds = (deflated_sharpe(agg.sharpe, n_observations=max(n_trades, 2),
                          n_trials=req.n_trials)
          if math.isfinite(agg.sharpe) else float("nan"))
    return agg, ds


def run_backtest(req: BacktestRequest) -> BacktestReport:
    n = len(req.bars)
    sig_by_bar: dict[int, list[Signal]] = {}
    for s in req.signals:
        if 0 <= s.bar_idx < n:
            sig_by_bar.setdefault(s.bar_idx, []).append(s)

    if req.splits == "purged_kfold":
        split_iter = list(purged_kfold_splits(
            n, n_folds=req.n_folds, label_horizon=req.label_horizon,
            embargo_pct=req.embargo_pct))
        folds = [(tr, va) for tr, va in split_iter]
    elif req.splits == "cpcv":
        split_iter = list(combinatorial_purged_splits(
            n, n_groups=req.n_groups, n_test_groups=req.n_test_groups,
            label_horizon=req.label_horizon, embargo_pct=req.embargo_pct))
        folds = [(tr, va) for tr, va, _ in split_iter]
    else:  # walk_forward — simple expanding val
        folds = []
        edges = np.linspace(int(n * 0.30), n, req.n_folds + 1, dtype=int)
        all_idx = np.arange(n)
        for k in range(req.n_folds):
            val_lo, val_hi = int(edges[k]), int(edges[k + 1])
            train_end = max(0, val_lo - req.label_horizon)
            yield_train = all_idx[:train_end]
            yield_val = all_idx[val_lo:val_hi]
            if yield_val.size:
                folds.append((yield_train, yield_val))

    per_fold: list[FoldMetrics] = []
    cost_total = {"spread_impact_commission": 0.0, "swap": 0.0}
    n_trades_total = 0
    aggregated_equity: list[float] = []

    for tr_idx, va_idx in folds:
        if va_idx.size == 0:
            continue
        va_lo, va_hi = int(va_idx.min()), int(va_idx.max()) + 1
        bars_slice = req.bars.iloc[va_lo:va_hi].reset_index(drop=True)
        # remap signal bar_idx into the slice
        sigs = []
        for j in range(va_lo, va_hi):
            for s in sig_by_bar.get(j, []):
                sigs.append(Signal(
                    bar_idx=j - va_lo, symbol=s.symbol, side=s.side,
                    confidence=s.confidence, rr=s.rr,
                    sl_price=s.sl_price, tp_price=s.tp_price, extras=s.extras,
                ))
        result = simulate(
            bars=bars_slice, signals=sigs, cost_model=req.cost_model,
            initial_equity=req.initial_equity, sizer=req.sizer,
            exit_policy=req.exit_policy, bar_size=req.bar_size,
        )
        m = metrics_from_simresult(result, bar_size=req.bar_size)
        per_fold.append(m)
        cost_total["spread_impact_commission"] += result.cost_breakdown.get("spread_impact_commission", 0.0)
        cost_total["swap"] += result.cost_breakdown.get("swap", 0.0)
        n_trades_total += m.n_trades
        aggregated_equity.extend(result.equity_curve.tolist())

    # Aggregate across folds — proper, non-double-counting computation.
    if per_fold:
        agg, ds = _aggregate_folds(per_fold, req)
    else:
        agg = FoldMetrics(0, float("nan"), float("nan"), 0.0,
                          float("nan"), float("nan"), 0.0, float("nan"), 0.0)
        ds = float("nan")

    return BacktestReport(
        request_summary={
            "symbol": req.symbol, "splits": req.splits,
            "n_folds_run": len(per_fold), "n_signals": len(req.signals),
            "label_horizon": req.label_horizon,
        },
        per_fold_metrics=per_fold,
        aggregate=agg,
        deflated_sharpe=ds,
        cost_breakdown=cost_total,
        n_total_trades=n_trades_total,
    )


# -----------------------------------------------------------------------------
# CLI
# -----------------------------------------------------------------------------

def _parse_args(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="HYDRA mk5 backtester")
    p.add_argument("--symbol", required=True)
    p.add_argument("--bars",    type=Path, required=True, help="parquet of OHLCV")
    p.add_argument("--signals", type=Path, required=True, help="signals CSV")
    p.add_argument("--cost-models", type=Path, default=Path("configs/cost_models.yaml"))
    p.add_argument("--sizer",  choices=["fixed_001", "kelly"], default="kelly")
    p.add_argument("--exits",  choices=["fixed_sltp", "triple_barrier"], default="triple_barrier")
    p.add_argument("--splits", choices=["walk_forward", "purged_kfold", "cpcv"], default="purged_kfold")
    p.add_argument("--n-folds", type=int, default=5)
    p.add_argument("--n-groups", type=int, default=6)
    p.add_argument("--k",        type=int, default=2)
    p.add_argument("--label-horizon", type=int, default=20)
    p.add_argument("--initial-equity", type=float, default=10_000.0)
    p.add_argument("--bar", default="M5")
    p.add_argument("--out",    type=Path, default=Path("backtest_report.json"))
    return p.parse_args(argv)


def _build_sizer(name: str):
    if name == "fixed_001":
        return lambda sig, acct: 0.01
    # kelly default
    import sys as _sys
    from pathlib import Path as _Path
    _root = _Path(__file__).resolve().parents[1]
    if str(_root) not in _sys.path:
        _sys.path.insert(0, str(_root))
    from sizing.risk_aware_sizer import RiskAwareSizer
    sizer_obj = RiskAwareSizer()
    return lambda sig, acct: sizer_obj.size_trade(
        model_p=sig.confidence, rr=sig.rr,
        equity=acct.equity, sl_distance=abs(sig.sl_price - sig.tp_price) / max(1e-9, sig.rr),
        drm_mode="FULL", current_dd=acct.current_drawdown,
        max_dd_target=acct.peak_equity * 0.10,
        portfolio_corr_sum=0.0, vol_std_estimate=0.01,
    )


def _build_exit(name: str):
    if name == "fixed_sltp":
        return FixedSLTPExit()
    return TripleBarrierEVExit(time_barrier_bars=288)


def _main(argv: list[str]) -> int:
    args = _parse_args(argv)
    bars = pd.read_parquet(args.bars)
    signals = parse_resolved_signals_csv(args.signals)
    cost_models = load_cost_models(args.cost_models)
    if args.symbol not in cost_models:
        raise SystemExit(f"no cost model for {args.symbol} in {args.cost_models}")
    req = BacktestRequest(
        symbol=args.symbol, bars=bars, signals=signals,
        cost_model=cost_models[args.symbol],
        sizer=_build_sizer(args.sizer),
        exit_policy=_build_exit(args.exits),
        splits=args.splits, n_folds=args.n_folds,
        n_groups=args.n_groups, n_test_groups=args.k,
        label_horizon=args.label_horizon,
        initial_equity=args.initial_equity, bar_size=args.bar,
    )
    report = run_backtest(req)
    args.out.write_text(report.to_json())
    print(report.to_json())
    return 0


if __name__ == "__main__":
    raise SystemExit(_main(sys.argv[1:]))
