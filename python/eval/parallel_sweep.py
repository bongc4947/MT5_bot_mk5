"""parallel_sweep.py — multi-process variant of sweep_phase{1,2}.

Uses ProcessPoolExecutor so the Python-bound numpy work in each backtester
run actually scales across cores. Falls back to serial when n_workers=1 or
when forking is unavailable.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from typing import Callable, Iterable

from .acceptance import phase1_sizer_gate, phase2_exit_gate
from .backtester import BacktestRequest
from .exits import ExitPolicy
from .sweep import SweepReport, SymbolSweepInput, _record


def _phase1_one(args: tuple) -> tuple[str, dict]:
    inp, baseline_sizer, treatment_sizer, exit_policy, splits, n_folds, sd, mr = args
    base = BacktestRequest(symbol=inp.symbol, bars=inp.bars, signals=inp.signals,
                           cost_model=inp.cost_model, sizer=baseline_sizer,
                           exit_policy=exit_policy, splits=splits, n_folds=n_folds,
                           label_horizon=inp.label_horizon)
    treat = BacktestRequest(symbol=inp.symbol, bars=inp.bars, signals=inp.signals,
                            cost_model=inp.cost_model, sizer=treatment_sizer,
                            exit_policy=exit_policy, splits=splits, n_folds=n_folds,
                            label_horizon=inp.label_horizon)
    res = phase1_sizer_gate(baseline=base, treatment=treat,
                            sharpe_delta_threshold=sd,
                            mdd_reduction_threshold=mr)
    return inp.symbol, asdict(res)


def parallel_sweep_phase1(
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
    n_workers: int = 4,
) -> SweepReport:
    inputs = list(inputs)
    report = SweepReport(phase="phase1")

    if n_workers <= 1:
        # Serial fallback
        for inp in inputs:
            _, res_dict = _phase1_one((inp, baseline_sizer, treatment_sizer,
                                       exit_policy, splits, n_folds,
                                       sharpe_delta_threshold,
                                       mdd_reduction_threshold))
            _record_dict(report, inp.symbol, res_dict)
    else:
        args_list = [(inp, baseline_sizer, treatment_sizer, exit_policy,
                      splits, n_folds, sharpe_delta_threshold,
                      mdd_reduction_threshold) for inp in inputs]
        try:
            with ProcessPoolExecutor(max_workers=n_workers) as ex:
                for sym, res_dict in ex.map(_phase1_one, args_list):
                    _record_dict(report, sym, res_dict)
        except Exception:
            # Fork can fail on Windows + closures; degrade gracefully
            for args in args_list:
                sym, res_dict = _phase1_one(args)
                _record_dict(report, sym, res_dict)

    n_total = report.n_pass + report.n_fail
    report.overall_pass = bool(n_total > 0 and (report.n_pass / n_total) >= n_pass_required_pct)
    return report


def _record_dict(report: SweepReport, symbol: str, res_dict: dict) -> None:
    report.per_symbol[symbol] = res_dict
    if res_dict.get("pass_gate"):
        report.n_pass += 1
    else:
        report.n_fail += 1
