# 11 — Proposal B Execution Plan (Capital Efficiency)

**Decision locked:** building Proposal B from `10_design_guidelines_and_proposals.md`. mk4 chassis stays in production; intelligence-stack layers L6a/c → L4 → L5 → L7/8 ship incrementally. No headless migration, no new data sources, no TLOB in this plan.

**Parallel side-quest:** broker L2 validation script (1 hour, week 1) — informs whether the future Proposal A is even viable, but does not gate any Proposal B work.

---

## Phase map

| Phase | Calendar | Deliverable | PnL impact |
|---|---|---|---|
| **0 — Foundations** | week 1 | Drift detector + champion/challenger framework | None directly; safety net for everything after |
| **1 — Risk math** | weeks 2–3 | Risk-aware sizer (closed-form Kelly chain) | +0.2–0.4 Sharpe (research baseline) |
| **2 — Exit math** | weeks 3–5 | Triple-barrier + EV-based adversity exit | +10–25% PnL (better win retention, smaller losers) |
| **3 — Regime refinements** | weeks 5–6 | Kalman-residual on HMM + DDM/Page-Hinkley/KL-div drift | Reduces tail-risk events; preserves Sharpe in regime shifts |
| **4 — Replay buffer** | weeks 6–8 | Reservoir replay for retraining | Stabilizes retrain cycles; less weight thrash |
| **5 — Optional** | weeks 8–10 | Trade-type router (L2) and self-state worker (L1) | Marginal at this stage; only if metrics justify |
| **Side quest** | week 1 | L2 validation script | Decides Proposal A viability |

Total: ~6–8 weeks for core, ~10 weeks with optional. ~15–20 dev-days actual code.

---

## Phase 0 — Foundations (week 1)

**Goal:** every model change after this point passes through drift detection and a Sharpe-gated promotion mechanism. No alpha work yet — pure safety net.

### 0.1 Drift detector
**Module:** `python/self_update/drift.py`

Implements three independent signals on the existing live trade stream:
- **DDM** (Drift Detection Method) on rolling 100-trade error rate. Warning at +2σ baseline, drift trigger at +3σ.
- **Page-Hinkley test** on prediction residuals; catches gradual drift DDM misses.
- **KL-divergence sliding window** between distribution of `predicted_p` and `actual_outcome`; catches calibration decay even when accuracy looks fine.

**Wires into:** existing `live_monitor.py`. Writes new `HYDRA4_drift_state.json` (timestamp, signal, severity, model affected). EA does not consume this directly in Phase 0; it only logs. The DRM-mode coupling comes in Phase 3.

**Test plan:** synthetic regime-shift backtest where the underlying joint distribution flips at a known timestamp; all three signals must fire within their expected detection windows.

### 0.2 Champion/Challenger framework
**Modules:**
- `python/self_update/shadow_runner.py` — runs a candidate model alongside the live model, logs predictions with `lot=0` flag, accumulates Sharpe over a rolling 252-trade window.
- `python/self_update/promotion_gate.py` — applies the promotion criteria (Sharpe Δ > ε, Diebold-Mariano p<0.05, ≥200 trades, no drift signals on either model during the window).
- Extension to existing `meta_controller.py`: shadow models enter Sharpe-softmax pool with weight 0.05 when promoted, scaling up over 50 trades.

**Wires into:** existing exporter writes new candidate ONNX to `models/candidates/` instead of `Common Files`. Promotion gate, on pass, copies it into Common Files where the EA's hot-reload will pick it up.

**Manual override:** CLI script `python/ops/force_promote.py SYMBOL AGENT VERSION` and `force_demote.py` for emergencies.

### 0.3 L2 validation side quest
**Module:** `python/scripts/validate_broker_l2.py` (one-shot)

```python
# Pseudocode
mt5.initialize()
for sym in ["EURUSD", "GBPUSD", "XAUUSD", "BTCUSD"]:
    mt5.symbol_select(sym, True)
    mt5.market_book_add(sym)
    time.sleep(2)
    book = mt5.market_book_get(sym)
    print(f"{sym}: {len(book) if book else 0} levels")
```

Reports per-symbol L2 depth. **Result determines whether mk6 / Proposal A is feasible**, not anything in Proposal B. Write outcome to `12_l2_validation_result.md`.

**Phase 0 acceptance:** drift detector fires correctly on synthetic data; champion/challenger can promote a no-op identity model end-to-end without manual intervention; L2 validation result documented.

---

## Phase 1 — Risk-aware sizer (weeks 2–3)

**Goal:** replace `PositionSizer.CalcLotDRM` with a closed-form Kelly chain. Every entry sized by explicit math, all inputs auditable.

### 1.1 The chain
**Module:** `python/sizing/risk_aware_sizer.py`

```python
def size_trade(model_p, rr, equity, sl_distance, drm_mode,
               current_dd, max_dd_target, portfolio_state, vol_state) -> float:
    raw_kelly       = (model_p * rr - (1 - model_p)) / rr
    fractional      = 0.25 * raw_kelly
    cvar_capped     = apply_cvar_cap(fractional, vol_state, daily_cvar_budget=0.02)
    dd_adjusted     = cvar_capped * max(0.0, 1.0 - current_dd / max_dd_target)
    corr_capped     = dd_adjusted * portfolio_heat_factor(portfolio_state)
    drm_scaled      = corr_capped * drm_mode_multiplier(drm_mode)
    final_lot       = round_to_step(drm_scaled * equity / sl_distance)
    return final_lot
```

Each helper is a pure function, individually unit-tested. Total module ~150 lines.

### 1.2 Wiring into mk4 EA
- Sizer runs in Python, writes `HYDRA4_sizing_decision.json` per-tick when EA requests sizing for a candidate signal.
- Or simpler: sizer is exposed via a thin Python service the EA polls; alternatively, all inputs the sizer needs are written by Python workers and the EA computes the chain in MQL5 directly.
- **Recommended:** port the chain to MQL5 as `PositionSizer.CalcLotKelly()`, since all inputs (`vol_state`, `portfolio_state`, `drm_mode`) are already JSON-published. Pure formula port; ~80 lines of MQL5. Avoids per-tick IPC.

### 1.3 Backtest validation
- Replay 12 months of `HYDRA4_resolved_signals.csv` through the new sizer; compare equity curve, max DD, Sharpe vs the existing fixed-fractional+DRM scaler.
- Acceptance: Sharpe Δ ≥ +0.15 OR max DD reduction ≥ 20% with Sharpe Δ ≥ 0. If neither, debug before deploying.

### 1.4 Production rollout
- Enable on **2 of 12 symbols** (one PRISM, one CE) for 14 days.
- Compare live vs paper-shadow runs of the old sizer.
- If PnL impact within ±15% of backtest expectation: roll out to all symbols. Else: investigate divergence first.

**Phase 1 acceptance:** new sizer live on all symbols; old `CalcLotDRM` removed; meta logs show per-trade size attribution (which step in the chain bound the size).

---

## Phase 2 — Triple-barrier + EV exit (weeks 3–5)

**Goal:** rewrite the exit logic from "fixed SL/TP + reactive trail" to "triple-barrier + EV-based continuation check + optimal-k trailing."

### 2.1 Modify-net head rewrite
**Module:** `python/models/modify_net.py` (existing; rewrite the head)

Old head: `1008 → 256 → 128 → 3` outputs `{move_to_BE, trail_sl_pips, close_now}`.

New head: `1008 → 256 → 128 → 5` outputs:
- `dynamic_TP_mult` (multiplier on ATR for upper barrier)
- `dynamic_SL_mult` (multiplier on ATR for lower barrier)
- `time_barrier_bars` (max hold)
- `trail_k` (Leung-style optimal trailing coefficient)
- `p_dir_now` (refreshed direction probability for EV check)

The EA's existing `ModifyAgent.mqh` reads the new 5-output schema.

### 2.2 EV-based adversity exit
EA-side logic addition (no new ONNX needed):
```mql5
double remaining_TP = upper_barrier - current_price;
double remaining_SL = current_price - lower_barrier;
double EV_continue = p_dir_now * remaining_TP - (1.0 - p_dir_now) * remaining_SL;
if (EV_continue < 0.0) ClosePosition(reason="EV_negative");
```

Replaces the existing "75% SL consumed + reversal" rule. Strictly more general — when `p_dir_now ≈ 0.5` and `remaining_SL << remaining_TP`, the old rule still effectively holds; when EV math says exit, it exits earlier or later per actual edge.

### 2.3 Trailing with optimal k
Existing `TrailingManager.mqh` consumes the new `trail_k` output. Trail distance = `trail_k × ATR(14)`. The model learns `k` per-bar from labels derived via Leung's optimal-stopping formulation against historical MFE paths.

### 2.4 Label generation
**Module:** `python/labeler_modify.py` (existing; extend)

Recompute training labels against historical trades:
- `dynamic_TP_mult*` = optimal TP multiplier in hindsight (max realized MFE divided by ATR at entry, capped)
- `dynamic_SL_mult*` = SL that would have minimized regret (smallest SL not stopped by noise on winning trades)
- `time_barrier_bars*` = bars-to-MFE-peak (or session close, whichever first)
- `trail_k*` = optimal Leung k computed analytically per trade (closed-form given vol, drift, time)

### 2.5 Validation
- Backtest new exit logic against the existing entry signals on 12 months of held-out data.
- Acceptance: profit factor Δ ≥ +0.15, OR average winner-to-loser ratio Δ ≥ +20% with PF Δ ≥ 0.

**Phase 2 acceptance:** new modify-net live on all symbols, EV-based exit firing in production logs, trailing distances visibly tracking volatility regime.

---

## Phase 3 — Regime + drift refinements (weeks 5–6)

**Goal:** turn drift detection from a passive log into an active risk-mode trigger.

### 3.1 Kalman-residual on HMM posteriors
**Module:** `python/quant/regime_worker.py` (existing; extend)

Add a Kalman filter on the HMM state probability vector. When residual norm exceeds 3σ over the last 30 days, set `regime_unstable=True` in the state JSON. DRM consumes this and drops to `REDUCED` mode for the next N hours.

### 3.2 Drift → DRM coupling
- `dynamic_risk_manager.py` reads `HYDRA4_drift_state.json` from Phase 0.
- DDM warning → DRM = `REDUCED`. DDM trigger → DRM = `DEFENSIVE` AND enqueue retrain via `live_monitor.py`.
- KL-divergence breach → DRM = `REDUCED` only (calibration decay rarely warrants full defensive).

### 3.3 VPIN early-warning hook (preview)
Even though full L1 OFI/VPIN is out of scope for Proposal B, a *cheap* tick-volume-based VPIN proxy can be computed from the existing tick buffer. Single value per symbol per minute. If proxy spikes above the 95th percentile of the trailing 7 days → DRM = `DEFENSIVE` for next 30 min.

This is the minimum-viable microstructure signal that fits in Proposal B's no-new-data constraint.

**Phase 3 acceptance:** drift signals visibly modulate DRM mode in live logs; at least one regime-shift event in the validation period correctly triggers `DEFENSIVE` ahead of a drawdown.

---

## Phase 4 — Reservoir replay buffer (weeks 6–8)

**Goal:** stop the model from forgetting rare regimes during routine retrains.

### 4.1 Reservoir construction
**Module:** `python/self_update/replay.py`

- 100k-sample reservoir spanning all available history.
- Curated buckets: 30% normal, 40% medium-vol, 20% high-vol, 10% explicit crisis episodes (2020-03 COVID, 2022-09 sterling crisis, 2024-08 yen carry unwind, etc.).
- Sampling: weighted reservoir sampling on stream, with bucket quotas enforced.

### 4.2 Trainer integration
- Each retrain mixes 80% recent (last 90 days) + 20% reservoir.
- EWC penalty term added to the loss to preserve weights important on the reservoir distribution.
- ~50 lines added to existing `trainer.py`.

### 4.3 Validation
- Compare model trained with replay vs without on a held-out crisis episode.
- Acceptance: replay-trained model loses ≤ 50% of normal-period Sharpe during the held-out crisis; no-replay baseline often loses 80%+.

**Phase 4 acceptance:** replay buffer live; nightly retrains use it; metric showing replay-trained model is more robust on regime shifts.

---

## Phase 5 — Optional layers (weeks 8–10)

Only if metrics from Phases 1–4 justify further investment. Default decision: stop after Phase 4 and let the system accumulate trade data for 4–6 weeks before adding more complexity.

### 5.1 Trade-type router (L2)
Tiny softmax classifier `{SCALP, MOMENTUM, REVERSION, SKIP}` (no HEDGE class without cointegration data, which is part of mk6). Routes to per-class SL/TP profiles.

### 5.2 Self-state worker (L1)
13-dim vector of agent's own state, written every 30s, consumed as exec features 1132–1144.

---

## Cross-cutting work

### CC.1 Backtesting harness (Phase 1 prerequisite)
**Module:** `python/eval/backtester.py` (extend existing `eval_harness.py`)

- Walk-forward analysis with purged k-fold CV (Lopez de Prado purge + embargo).
- Regime-stratified evaluation (compute Sharpe separately for each HMM regime).
- Slippage simulation: per-tick spread + linear price-impact model.
- Reality Check / Deflated Sharpe applied automatically when comparing N configurations.

This must exist before Phase 1 sizer rollout — every acceptance gate above depends on it.

### CC.2 Metrics catalog
**Module:** `python/ops/metrics.py`

Single source for: Sharpe, Sortino, Calmar, MAR, recovery factor, expectancy, hit rate, profit factor, max DD, ulcer index, time-in-market, average winner/loser, payoff ratio. Used by backtester and live `live_monitor.py` identically.

### CC.3 Runbook for emergencies
**Doc:** `13_emergency_runbook.md` (write before Phase 1 production deploy)

One page per failure: model goes haywire, sizer divides by zero, drift detector flapping, broker disconnect, terminal crash, VPS outage. Each entry: detection signal → first action → recovery procedure → postmortem template.

---

## Hard gates (do not skip)

| Gate | Before | Why |
|---|---|---|
| Backtester (CC.1) passes synthetic-data sanity tests | Phase 1 production deploy | All acceptance gates depend on it |
| Drift detector + champion/challenger live (Phase 0) | Any model promotion in Phase 2+ | No model ships without the gate |
| Risk-aware sizer 14-day shadow on 2 symbols | Sizer rollout to all symbols | Catches divergence between backtest and live |
| New modify-net 14-day shadow on 2 symbols | Modify-net rollout to all symbols | Same |
| Emergency runbook (CC.3) written | Phase 1 production deploy | Required before code touches sizing in production |
| Drift → DRM coupling tested on synthetic regime shift | Phase 3 production | Risk-mode automation must be proven before unsupervised |

---

## Definition of "Phase 1+ done"

mk4 still runs the EA and the JSON IPC layer. What changes:
- `PositionSizer` uses the new Kelly chain.
- `ModifyAgent` consumes the new 5-output ONNX.
- `RegimeWorker` and `DRM` are tied to drift signals.
- Trainer uses reservoir replay for nightly retrains.
- Champion/challenger gates every model promotion.

External symptoms users/observers will see:
- Per-trade size becomes more variable (larger on high-conviction, smaller on weak).
- Average winner size grows; average loser size shrinks.
- Drawdowns recover faster (DRM tightens earlier in regime shifts).
- New ONNX deploys happen silently, with no observable PnL discontinuity.

---

## What this plan deliberately does NOT do

- ❌ Headless Python migration (deferred to mk6)
- ❌ TLOB / fill-probability head / new model classes (deferred to mk6)
- ❌ Tick + L2 capture daemons (no — would imply mk6 work)
- ❌ Macro / fundamentals / news (locked-out by feedback memory)
- ❌ Full L1 OFI/VPIN workers (only the cheap proxy in Phase 3.3)
- ❌ Anything requiring a broker change

---

## What success looks like at week 8

- Live PnL Sharpe up by ≥ 0.2 vs pre-Phase-1 baseline (closed-form sizer + EV exits).
- Max drawdown reduced by ≥ 20%.
- Zero unsupervised model promotions that weren't gated by the champion/challenger framework.
- One documented case where drift detection correctly flipped DRM ahead of a regime shift.
- L2 validation result on file (informs the mk6 decision).

If those five hold, Proposal B has paid for itself and mk6 (= Proposal A) becomes a confident next bet rather than a leap of faith.
