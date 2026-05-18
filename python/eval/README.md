# `python/eval/` — backtesting & validation package

Implements **CC.1** from the Proposal B execution plan. Full specification:
[`../../docs/design/12_backtester_spec.md`](../../docs/design/12_backtester_spec.md).

## Status

**Implemented and tested.** Every module below is complete; the package is
exercised by the test suite under `tests/` and by `tools/run_smoke.py`.

## Modules

| File | Purpose |
|---|---|
| `splits.py`        | Purged k-fold + combinatorial-purged cross-validation |
| `slippage.py`      | Per-symbol cost model (spread, impact, swap, commission) |
| `simulator.py`     | Bar-by-bar trade-level equity simulator |
| `statistics.py`    | Deflated Sharpe, probabilistic Sharpe, Diebold-Mariano, Reality Check |
| `exits.py`         | Exit policies — fixed SL/TP, triple-barrier, trailing-k |
| `sizer_replay.py`  | Replay historical signals through a candidate sizer |
| `backtester.py`    | Top-level orchestrator + CLI |
| `acceptance.py`    | Phase 1 / Phase 2 acceptance gates |
| `sweep.py`         | Multi-symbol acceptance sweep |
| `parallel_sweep.py`| Multi-process variant of the sweep |

## How it relates to mk4

This package **wraps** `MT5_bot_mk4/python/eval_harness.py` where that file is
available; it does not modify it. All metrics and the leakage audit are
re-exported and extended here.
