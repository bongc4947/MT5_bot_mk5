"""
mk5 evaluation package — extends mk4/python/eval_harness.py.

Public surface (see each submodule for docstrings):
    splits.purged_kfold_splits
    splits.combinatorial_purged_splits
    slippage.SymbolCostModel
    slippage.realized_cost
    simulator.Trade
    simulator.SimResult
    simulator.simulate
    statistics.deflated_sharpe
    statistics.probabilistic_sharpe
    statistics.diebold_mariano
    statistics.reality_check
    exits.ExitPolicy
    exits.TripleBarrierEVExit
    exits.TrailingKExit
    exits.FixedSLTPExit
    sizer_replay.replay_signals_with_sizer
    backtester.BacktestRequest
    backtester.BacktestReport
    backtester.run_backtest
"""

from __future__ import annotations
