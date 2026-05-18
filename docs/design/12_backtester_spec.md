# 12 — Backtester Specification (CC.1)

**Purpose:** every Proposal B acceptance gate — Phase 1 sizer, Phase 2 exits, Phase 3 drift-DRM coupling, Phase 4 replay-trained vs baseline comparison — depends on a backtester that produces statistically defensible numbers. This doc specifies what to build.

**Foundation:** extends [`mk4/python/eval_harness.py`](../../MT5_bot_mk4/python/eval_harness.py). Do **not** rewrite that module; it already has solid PnL metrics, walk-forward splits with gap, and per-regime breakdown. Add new modules around it.

---

## What's missing today

`eval_harness.py` provides:
- ✅ `PnLMetrics` (Sharpe / Sortino / Calmar / MDD / PF / EV / total return)
- ✅ `compute_pnl_metrics()` (per-bar, with flat commission/slippage)
- ✅ `regime_breakdown()` (metrics keyed by regime tag)
- ✅ `walk_forward_splits()` (expanding train, time-ordered val, with gap)
- ✅ `audit_split()` (basic leakage sanity)

Gaps for Proposal B:
- ❌ **Purged k-fold CV** with embargo (Lopez de Prado) — current walk-forward doesn't purge overlapping labels
- ❌ **Combinatorial Purged CV (CPCV)** — multi-path resampling, the gold standard for non-stationary CV
- ❌ **Trade-level simulator** (positions, lots, partial fills, swaps) — current code is per-bar prediction × forward return
- ❌ **Realistic slippage model** — per-symbol spread + linear/sqrt price-impact, not flat constant
- ❌ **Reality Check / Deflated Sharpe / PSR** — multiple-testing bias correction when comparing N candidate models
- ❌ **Diebold-Mariano test** — pairwise statistical significance for champion/challenger gate
- ❌ **Sized-position equity simulation** — needed to validate Phase 1 sizer
- ❌ **Triple-barrier / EV-exit simulator** — needed to validate Phase 2 modify-net

---

## Module layout

```
python/eval/                         (NEW package — extends eval_harness.py)
├── __init__.py
├── splits.py                        ◄ purged k-fold + CPCV
├── slippage.py                      ◄ per-symbol cost models
├── simulator.py                     ◄ trade-level equity simulator
├── statistics.py                    ◄ Reality Check, Deflated Sharpe, PSR, DM test
├── exits.py                         ◄ triple-barrier + EV-exit replay
├── sizer_replay.py                  ◄ replay live signals through Phase 1 sizer
└── backtester.py                    ◄ top-level orchestrator + CLI
```

`eval_harness.py` is **imported as-is**, never edited. The new package wraps it.

---

## Public API

### 1. Splits — `eval/splits.py`

```python
def purged_kfold_splits(
    n_samples: int,
    *,
    n_folds: int = 5,
    label_horizon: int,             # bars the label looks ahead — purged from train
    embargo_pct: float = 0.01,      # extra purge after val to prevent serial-corr leakage
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """
    Lopez de Prado purged k-fold CV.

    For each fold:
      val   = block of ~n_samples/n_folds contiguous bars
      train = everything OUTSIDE [val_start - label_horizon, val_end + embargo]
    Prevents train labels from depending on val period observations.
    """

def combinatorial_purged_splits(
    n_samples: int,
    *,
    n_groups: int = 6,              # split timeline into N groups
    n_test_groups: int = 2,         # test paths use k of N groups
    label_horizon: int,
    embargo_pct: float = 0.01,
) -> Iterator[tuple[np.ndarray, np.ndarray, int]]:
    """
    Lopez de Prado CPCV. Yields (train_idx, val_idx, path_id).
    With (N=6, k=2): C(6,2)=15 paths, each fold uses 4 train + 2 val groups.
    Aggregating per-path PnL produces a distribution of equity curves —
    the gold standard for non-stationary CV.
    """
```

### 2. Slippage — `eval/slippage.py`

```python
@dataclass
class SymbolCostModel:
    symbol:           str
    typical_spread:   float        # in price units, NOT pips
    spread_vol_mult:  float = 1.5  # spread widens by this factor in high-vol regimes
    impact_coef:      float = 0.0  # linear price-impact: extra_slippage = coef * (lot / typical_lot)
    swap_long_per_lot_per_day:  float = 0.0
    swap_short_per_lot_per_day: float = 0.0
    commission_per_lot:         float = 0.0

def realized_cost(
    *,
    cost_model: SymbolCostModel,
    side: int,                       # +1 long, -1 short
    lot: float,
    vol_state: float,                # 0..1; 1 = max-vol regime
    holding_bars: int,
    bar: str = "M5",
) -> float:
    """
    Returns total cost in price units for one round-trip:
      spread cost + impact slippage + swap (if held overnight) + commission.
    """
```

A YAML or JSON file (`configs/cost_models.yaml`) defines per-symbol values calibrated from historical broker fills.

### 3. Trade-level simulator — `eval/simulator.py`

```python
@dataclass
class Trade:
    symbol:       str
    side:         int                # +1 / -1
    entry_time:   int                # bar index
    entry_price:  float
    sl_price:     float
    tp_price:     float
    lot:          float
    exit_time:    Optional[int] = None
    exit_price:   Optional[float] = None
    exit_reason:  Optional[str] = None  # "tp", "sl", "time", "ev_neg", "trail", "manual"
    realized_pnl: Optional[float] = None

@dataclass
class SimResult:
    trades:        list[Trade]
    equity_curve:  np.ndarray         # equity in account currency, per-bar
    metrics:       PnLMetrics         # from eval_harness.compute_pnl_metrics
    cost_breakdown: dict[str, float]  # 'spread', 'impact', 'swap', 'commission'

def simulate(
    *,
    bars:          pd.DataFrame,      # OHLCV indexed by time, with 'high','low','close'
    signals:       Iterable[Signal],  # produced by your strategy at bar timestamps
    cost_model:    SymbolCostModel,
    initial_equity: float = 10000.0,
    sizer:         Callable[[Signal, AccountState], float],   # Phase 1 plug-in
    exit_policy:   ExitPolicy,                                 # Phase 2 plug-in
) -> SimResult:
    """
    Bar-by-bar simulator. For each bar:
      1. If open positions: check SL/TP/time/EV-exit (via exit_policy)
      2. If new signal: run sizer; if lot>0, open position with cost
      3. Update equity from open positions' MTM
    """
```

### 4. Statistical tests — `eval/statistics.py`

```python
def deflated_sharpe(
    sharpe: float,
    *,
    n_observations: int,
    n_trials: int = 1,                # number of strategies tried in selection
    skew: float = 0.0,
    kurt: float = 3.0,
) -> float:
    """
    Bailey & Lopez de Prado Deflated Sharpe Ratio: probability that the observed
    Sharpe is significantly > 0 after correcting for non-normality and the number
    of strategies you tried before picking this one. Returns probability in [0,1].
    Threshold for production: > 0.95.
    """

def probabilistic_sharpe(sharpe: float, n_observations: int, target: float = 0.0) -> float:
    """P(true Sharpe > target | observed)."""

def diebold_mariano(
    losses_a: np.ndarray,
    losses_b: np.ndarray,
    *,
    h: int = 1,                      # forecast horizon
) -> tuple[float, float]:
    """
    Tests H0: forecast accuracy of A and B is equal.
    Returns (DM_statistic, p_value). For champion/challenger:
      promote challenger if loss_challenger < loss_champion AND p < 0.05.
    """

def reality_check(
    candidate_returns: np.ndarray,    # shape (n_strategies, n_periods)
    benchmark_returns: np.ndarray,    # shape (n_periods,)
    *,
    n_bootstrap: int = 5000,
) -> dict[int, float]:
    """
    White's Reality Check / Hansen's SPA: for each candidate strategy, p-value that
    its outperformance over the benchmark is real and not chance. Returns
    {strategy_idx: p_value}.
    """
```

### 5. Exit-policy replay — `eval/exits.py`

```python
class ExitPolicy(Protocol):
    def check(self, trade: Trade, bar_idx: int, bars: pd.DataFrame,
              live_signals: dict) -> Optional[tuple[float, str]]:
        """
        Return (exit_price, reason) if the trade should close on this bar, else None.
        Called every bar for every open position.
        """

class TripleBarrierEVExit:
    """Phase 2 reference exit policy."""
    def __init__(self, *, time_barrier_bars: int, ev_check_threshold: float = 0.0): ...
    def check(self, trade, bar_idx, bars, live_signals): ...
```

Reference implementations:
- `FixedSLTPExit` — baseline (mk4 behavior)
- `TripleBarrierEVExit` — Phase 2 target
- `TrailingKExit` — Phase 2 target trailing-k component

### 6. Sizer replay — `eval/sizer_replay.py`

```python
def replay_signals_with_sizer(
    *,
    signals_csv: Path,                # historical HYDRA4_resolved_signals.csv
    bars:        pd.DataFrame,
    cost_model:  SymbolCostModel,
    sizer:       Callable,            # Phase 1 risk_aware_sizer
    exit_policy: ExitPolicy,
) -> SimResult:
    """
    Replay 12 months of historical signals through the new sizer + exit policy.
    Used for Phase 1 acceptance: compare Sharpe/MDD vs the existing CalcLotDRM result.
    """
```

### 7. Top-level orchestrator — `eval/backtester.py`

```python
@dataclass
class BacktestRequest:
    symbol:       str
    bars_path:    Path
    signals_src:  Path | Callable     # historical CSV OR live signal generator
    cost_model:   SymbolCostModel
    sizer:        Callable
    exit_policy:  ExitPolicy
    splits:       Literal["walk_forward", "purged_kfold", "cpcv"]
    cv_kwargs:    dict

@dataclass
class BacktestReport:
    request:           BacktestRequest
    per_fold_metrics:  list[PnLMetrics]
    aggregate_metrics: PnLMetrics
    deflated_sharpe:   float
    regime_breakdown:  dict[int, PnLMetrics]
    cost_breakdown:    dict[str, float]
    leakage_audit:     list[LeakageReport]   # one per fold

def run_backtest(req: BacktestRequest) -> BacktestReport: ...
```

CLI:
```
python -m eval.backtester --symbol EURUSD --signals data/signals/EURUSD_2024.csv \
    --sizer kelly --exits triple_barrier --splits cpcv --n-groups 6 --k 2
```

---

## Acceptance tests for the backtester itself

These must pass before any Phase 1+ work uses backtester output as evidence.

| Test | Synthetic input | Expected output |
|---|---|---|
| Random predictions | Random ±1 over zero-mean bars | Sharpe ≈ 0; deflated_sharpe < 0.5 |
| Perfect oracle predictions | Sign of next-bar return | Sharpe → very high; deflated_sharpe > 0.99 |
| Constant prediction | Always +1 | Equals buy-and-hold equity curve |
| Cost = 0 vs cost > 0 | Same predictions, vary cost | Cost > 0 strictly reduces total return by `n_trades × cost` |
| Purged CV vs naive CV | Labels with `horizon=20` | Naive CV inflates val Sharpe vs purged on overlapping data |
| Reality Check on N random strategies | 100 random strategies vs random benchmark | Best strategy's reality-check p-value > 0.05 (i.e., NOT significant) |
| DM test, identical strategies | A == B | p-value > 0.5 |
| DM test, A clearly better | A = oracle, B = random | p-value < 0.01 |
| Sized-equity simulator vs hand-rolled | Single-trade scenario | Equity matches manually computed value to 1e-6 |
| Triple-barrier exit | Synthetic bar series with planted barriers | Exit fires at correct bar with correct reason |

A `tests/test_backtester.py` file with these as `pytest` cases must be green before the backtester is trusted in any acceptance gate.

---

## Calibration of the cost model (one-shot, before Phase 1)

For each of the 12 active symbols, calibrate `SymbolCostModel`:

1. Pull 90 days of `mt5.history_deals_get()`.
2. For each filled trade: `realized_slippage = fill_price - signal_price` at the moment the signal was sent.
3. Median by (symbol × session × vol-bucket) → `typical_spread`.
4. Regress `slippage` on `lot` → `impact_coef`.
5. From `mt5.symbol_info(symbol).swap_long / swap_short` → swap.
6. Persist to `configs/cost_models.yaml`.

Re-calibrate quarterly.

---

## How each Phase consumes the backtester

| Phase | Backtester usage | Pass criterion |
|---|---|---|
| **0** (drift + champion/challenger) | DM test on shadow vs live model loss series | DM p < 0.05 AND Sharpe Δ > ε before promotion |
| **1** (risk-aware sizer) | `replay_signals_with_sizer()` on 12 months of historical signals | Sharpe Δ ≥ +0.15 vs old sizer, OR MDD reduction ≥ 20% with Sharpe Δ ≥ 0 |
| **2** (triple-barrier exit) | `run_backtest()` with `exit_policy=TripleBarrierEVExit` vs `FixedSLTPExit` | PF Δ ≥ +0.15 OR avg-winner-to-loser ratio Δ ≥ +20% with PF Δ ≥ 0 |
| **3** (drift→DRM) | Replay synthetic regime-shift; check DRM mode flips before drawdown | Mode flip precedes DD by ≥ N bars in ≥ 80% of synthetic shifts |
| **4** (reservoir replay) | `run_backtest()` on held-out crisis episodes, replay-trained vs baseline | Replay-trained loses ≤ 50% of normal-period Sharpe during crisis |

Every phase's evidence is a backtester report, never an ad-hoc spreadsheet.

---

## Definition of "backtester done"

- All public-API functions implemented in their respective modules.
- All 10 acceptance tests pass.
- `cost_models.yaml` calibrated for all 12 symbols.
- CLI runs end-to-end on EURUSD historical signals and emits a JSON report.
- One backtester report archived as the **baseline** snapshot of mk4's pre-Phase-1 performance — every later Phase compares to this baseline.

---

## What this spec deliberately defers

- Per-tick execution simulation (mk6 territory; needs L2)
- Multi-asset portfolio simulator (Proposal B is per-symbol)
- Stress-test engine with synthetic regimes (Phase 4 work, separate doc)
- Distributed backtest sweeps (one symbol at a time is fine for Proposal B's volume)
