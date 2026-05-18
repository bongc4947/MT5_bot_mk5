"""sweep.py — multi-symbol acceptance-gate sweep + master report.

Runs Phase 1 (or Phase 2) gates across all 12 active symbols and emits a
single JSON report with per-symbol decisions. Used to make a "system-wide"
go/no-go call before rolling out a new sizer or exit policy.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Iterable

import pandas as pd

from .acceptance import phase1_sizer_gate, phase2_exit_gate, GateResult
from .backtester import BacktestRequest
from .exits import ExitPolicy
from .slippage import SymbolCostModel


@dataclass
class SymbolSweepInput:
    symbol:         str
    bars:           pd.DataFrame
    signals:        list
    cost_model:     SymbolCostModel
    label_horizon:  int = 20


@dataclass
class SweepReport:
    phase:        str           # "phase1" | "phase2"
    per_symbol:   dict[str, dict] = field(default_factory=dict)
    n_pass:       int = 0
    n_fail:       int = 0
    overall_pass: bool = False

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2, default=str)


def sweep_phase1(
    inputs: Iterable[SymbolSweepInput],
    *,
    baseline_sizer: Callable,
    treatment_sizer: Callable,
    exit_policy: ExitPolicy,
    splits: str = "purged_kfold",
    n_folds: int = 5,
    sharpe_delta_threshold: float = 0.15,
    mdd_reduction_threshold: float = 0.20,
    n_pass_required_pct: float = 0.60,
) -> SweepReport:
    """Run Phase 1 gate per symbol; overall pass if >=N% of symbols pass."""
    report = SweepReport(phase="phase1")
    for inp in inputs:
        base = BacktestRequest(
            symbol=inp.symbol, bars=inp.bars, signals=inp.signals,
            cost_model=inp.cost_model, sizer=baseline_sizer,
            exit_policy=exit_policy, splits=splits, n_folds=n_folds,
            label_horizon=inp.label_horizon,
        )
        treat = BacktestRequest(
            symbol=inp.symbol, bars=inp.bars, signals=inp.signals,
            cost_model=inp.cost_model, sizer=treatment_sizer,
            exit_policy=exit_policy, splits=splits, n_folds=n_folds,
            label_horizon=inp.label_horizon,
        )
        result = phase1_sizer_gate(
            baseline=base, treatment=treat,
            sharpe_delta_threshold=sharpe_delta_threshold,
            mdd_reduction_threshold=mdd_reduction_threshold,
        )
        _record(report, inp.symbol, result)
    n_total = report.n_pass + report.n_fail
    report.overall_pass = bool(n_total > 0 and (report.n_pass / n_total) >= n_pass_required_pct)
    return report


def sweep_phase2(
    inputs: Iterable[SymbolSweepInput],
    *,
    sizer: Callable,
    baseline_exit: ExitPolicy,
    treatment_exit: ExitPolicy,
    splits: str = "purged_kfold",
    n_folds: int = 5,
    pf_delta_threshold: float = 0.15,
    payoff_delta_threshold: float = 0.20,
    n_pass_required_pct: float = 0.60,
) -> SweepReport:
    """Run Phase 2 gate per symbol; overall pass if >=N% of symbols pass."""
    report = SweepReport(phase="phase2")
    for inp in inputs:
        base = BacktestRequest(
            symbol=inp.symbol, bars=inp.bars, signals=inp.signals,
            cost_model=inp.cost_model, sizer=sizer,
            exit_policy=baseline_exit, splits=splits, n_folds=n_folds,
            label_horizon=inp.label_horizon,
        )
        treat = BacktestRequest(
            symbol=inp.symbol, bars=inp.bars, signals=inp.signals,
            cost_model=inp.cost_model, sizer=sizer,
            exit_policy=treatment_exit, splits=splits, n_folds=n_folds,
            label_horizon=inp.label_horizon,
        )
        result = phase2_exit_gate(
            baseline=base, treatment=treat,
            pf_delta_threshold=pf_delta_threshold,
            payoff_delta_threshold=payoff_delta_threshold,
        )
        _record(report, inp.symbol, result)
    n_total = report.n_pass + report.n_fail
    report.overall_pass = bool(n_total > 0 and (report.n_pass / n_total) >= n_pass_required_pct)
    return report


def _record(report: SweepReport, symbol: str, gate: GateResult) -> None:
    report.per_symbol[symbol] = asdict(gate)
    if gate.pass_gate:
        report.n_pass += 1
    else:
        report.n_fail += 1
