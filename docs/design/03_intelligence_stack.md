# 03 — The Intelligence Stack (six layers of awareness)

mk4 has strong **perception** (1000-dim features, QTW state) and strong **execution** (exec model + modify model + DRM + 3-tier authority). What's missing for true awareness is a coherent **reasoning loop** that ties them together with explicit beliefs about (a) what kind of trade this is, (b) what regime we're in, (c) the agent's own current health, and (d) when to update itself.

The six layers below build on top of mk4 — they do **not** rewrite it.

---

## Layer 1 — Perception (what the agent sees)

The agent is only as smart as its state representation. Critical additions on top of the existing 1000-dim feature stack:

| Signal | What it adds | Module |
|---|---|---|
| **OFI (Order Flow Imbalance)** | Single most predictive microstructure feature — ~43% feature importance, AUC ≈0.88 in 2025 LOB ML benchmarks | `quant/ofi_worker.py` |
| **VPIN** | Detects toxic flow 30–120s **before** regime transitions to toxic state | `quant/vpin_worker.py` |
| **Kyle's λ** | Price impact per unit volume — tells you how much your own order moves the market | extend `quant/liquidity_worker.py` |
| **Queue position estimate** | For limit orders: am I 1st or 50th in line at this level? | field on `live/position_manager.py` |
| **Self-state vector** | Open exposure, current DD, model uncertainty, time-since-last-trade, recent hit-rate | `quant/self_state_worker.py` |

**Why self-state matters most:** an agent that doesn't see its own equity curve cannot reason "I'm in a losing streak — be more conservative." Right now this is implicit (CRO suspends after 3 losses) but never enters the model's input. Wire it in as exec slots 1132–1144.

## Layer 2 — Trade-type router (scalp vs hedge vs swing)

Most retail systems lump all trades into one bucket. Intelligent systems classify *intent* first because risk parameters are completely different.

A tiny **TradeTypeRouter** model — single layer, ~100 params, ONNX-able:

```
inputs:  [vol_regime, OFI, VPIN, M5/H1/H4 alignment, session, spread]
outputs: softmax over {SCALP, MOMENTUM, REVERSION, HEDGE, SKIP}
```

Per-class specialization:

| Class | Hold | SL/TP profile | Sizing | Specialist |
|---|---|---|---|---|
| **SCALP** | 30s–10min | 0.5–1.5×ATR SL, 1×ATR TP, R:R 1:1 | Small lot, high freq | TLOB + LiT |
| **MOMENTUM** | 1h–1day | 1.5–3×ATR SL, 2–5×ATR TP, R:R 2:1+ | Standard Kelly | PRISM/APEX |
| **REVERSION** | 30min–4h | Tight SL above resistance | Reduced size | CE agent |
| **HEDGE** | weeks, pair-aware | Per-leg SL, exit on convergence | Beta-neutral pair | NEW `models/hedge_net.py` |

This is the **HedgeAgents** pattern (arxiv 2502.13165) — central allocator + specialist hedging experts — applied to your existing four-agent stack.

## Layer 3 — Regime + drift awareness (knowing when YOU are wrong)

Two separate detectors, both online, both writing state the live loop reads:

### 3a. Market regime
Existing `regime_worker.py` already does HMM (Quiet/Trending/Toxic). Augment with:
- **Kalman residual on HMM posteriors**: residual > 3σ vs the last 30 days → flag `regime_unstable`.
- VPIN spike → preemptive `DEFENSIVE` mode (research shows VPIN leads regime by 30–120s).

### 3b. Concept drift on the model itself
- **DDM (Drift Detection Method)**: monitor rolling 100-trade error rate. Warning at +2σ above baseline, drift trigger at +3σ.
- **Page-Hinkley test** on residuals — catches gradual drift that DDM misses.
- **Prediction-actual KL divergence** sliding window — model decalibration check even when accuracy looks fine.

When drift fires:
1. DRM drops to `REDUCED`.
2. Live monitor enqueues a retrain on the most recent N bars.
3. Champion/challenger gate (Layer 6) decides whether to deploy the new weights.

## Layer 4 — Risk-aware sizing

Replace fixed-fractional + DRM scaling with a **risk-constrained Kelly** stack. Closed-form, no neural net needed — the intelligence is in the inputs:

```
1. raw_kelly       = (p·b − q) / b                           # from model conf p, R:R b
2. fractional      = 0.25 × raw_kelly                        # always fractional (Busseti)
3. cvar_capped     = min(fractional, k where CVaR_95 ≤ budget)
4. dd_adjusted     = cvar_capped × max(0, 1 − DD / max_DD_target)
5. corr_capped     = dd_adjusted × portfolio_heat_factor
6. drm_scaled      = corr_capped × DRM.mode_multiplier
7. final_lot       = round_to_broker_step(drm_scaled × equity / sl_distance)
```

Each step grounded:
- **1–3** — risk-constrained Kelly with CVaR (Busseti 2016, Procedia CS 2025)
- **4** — drawdown-aware throttling
- **5** — `portfolio_heat_factor = 1 / (1 + Σ |ρ_ij|·|w_i|·|w_j|)`; penalizes adding correlated risk
- **6** — DRM mode multiplier (existing)

Implement as `python/sizing/risk_aware_sizer.py`. Replaces `PositionSizer.CalcLotDRM`.

## Layer 5 — Entry / exit as separate optimal-stopping problems

### Entry — fill-probability EV
```
EV(market)        = p_dir · (TP − slippage_market)
EV(limit at d)    = p_fill(d, T) · p_dir|filled · (TP − d) − (1 − p_fill) · 0
```

Add a tiny survival-analysis model (`models/fill_prob.py`) — convolutional-transformer on LOB → P(fill within T ticks given offset d). ONNX-able, ~50k params.

### Exit — triple barrier + trailing
```
upper_barrier = entry + dynamic_TP(MFE, vol_now)
lower_barrier = entry − dynamic_SL(MAE, vol_now)
time_barrier  = entry_time + max_hold(trade_class)

trail_ratchet = max(MFE) − k(σ_price)·ATR     # k from optimal-stopping (Leung 2017)
if price < trail_ratchet AND MFE > min_profit: exit
```

Optimal trailing-stop theory shows the optimal `k` is a function of vol AND drift, not a fixed pip count. Modify model learns this `k` directly.

### Adversity exit — EV-based
```
if EV_continue = p_dir_now · remaining_TP − (1 − p_dir_now) · remaining_SL < 0:
    close
```

Strengthens the existing "close at 75% SL if model reverses" rule with explicit expected-value reasoning.

## Layer 6 — Self-update loop

Five mechanisms, layered. None of them are "retrain from scratch" — that's brittle and burns alpha during the gap.

### 6a. Online incremental learning with EWC
**Elastic Weight Consolidation** (IFF-DRL 2025): when fine-tuning on recent bars, penalize changes to weights that were important on the prior task. Prevents catastrophic forgetting of older regimes you might revisit. ~50 lines on top of the existing trainer.

### 6b. Replay buffer with reservoir sampling
Maintain a 100k-sample reservoir spanning years. Each retrain: 80% recent + 20% reservoir. Reservoir contains rare regimes (2020 COVID, 2022 inflation spike, 2024 yen carry unwind). Without it, the model forgets how to behave in tail events.

### 6c. Champion/challenger via shadow trading
Every retrained model goes live in **shadow mode** (predicts, logs, but `lot=0`) for K=200 trades. Sharpe over the shadow period must:
- exceed the live model by `+ε`, AND
- have a Diebold-Mariano test p-value < 0.05

before promotion. Plug into `meta_controller.py` Sharpe-softmax: challenger enters with weight 0.05, scales up over 50 trades if profitable.

### 6d. EMA weight averaging
`θ_deployed = 0.95 · θ_deployed + 0.05 · θ_new` after each retrain. Smooths overnight overfitting. 3 lines in `exporter.py` before ONNX export.

### 6e. Self-supervised pretraining for cold start
When you add a new symbol, pretrain the encoder on **masked-tick prediction** (BERT-style: hide 15% of features, predict them) using just that symbol's history. Then fine-tune supervised. Lifts sample efficiency 3–5× on cold-start symbols.

---

## Why this counts as "intelligence" and not just more features

Three properties mk4 does not have, that mk5 will:

1. **Self-modeling** — the agent sees its own state (open exposure, recent calibration, drift) and conditions decisions on it. Without this it cannot do "I am wrong today, stop trading."
2. **Type-aware decisions** — instead of one policy fitting all trades, the router classifies the situation first. This is how human traders actually think.
3. **Bounded autonomy in updates** — the system retrains itself, but every weight change passes through (drift detection → shadow mode → Sharpe gate → EMA smoothing) before touching real money. This is what separates "self-updating" from "drifting into oblivion."

## Build order (different from layer numbering)

1. **L6a + L6c** — drift detection + champion/challenger. Cheapest, biggest safety gain. Can keep existing models as-is and still benefit immediately.
2. **L1 OFI/VPIN** — biggest predictive lift per dev hour. Plug into 1120-dim exec.
3. **L4 risk-aware sizer** — replace `CalcLotDRM`. Single file, isolated, testable in backtest.
4. **L5 triple-barrier + EV exit** — rewrite `modify_net.py` head. Big PnL improvement.
5. **L2 trade-type router** — last; most invasive (touches every entry path).
