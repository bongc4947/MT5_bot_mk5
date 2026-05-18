# 09 — Build Order (recommended sequence of work)

Three streams run in parallel. Within each, do steps in order. Across streams, the gating dependencies are flagged.

---

## Stream A — Data foundation (start day 1)

| # | Task | Module | Why first |
|---|---|---|---|
| A1 | **Start tick capture** against current broker | `data/tick_capture.py` | Days are non-recoverable for live FX L2 |
| A2 | **Validate L2 depth** on broker (`market_book_add` / `market_book_get`) | one-shot script | Gates whether T3 is FX-feasible |
| A3 | **Backfill bar+tick from Dukascopy** | `data/dukascopy_fetch.py` | 8+ years of clean tick history per symbol |
| A4 | **Build canonical symbol map** | `data/symbol_map.py` | Prevents silent name-mismatch bugs |
| A5 | If A2 passed: start LOB capture daemon | `data/lob_capture.py` | Need ≥30 days before TLOB training |
| A6 | Cross-asset T4 derivations (rolling corr, lead-lag, cointegration, cross-OFI) | `quant/cross_asset_state.py` | Replaces deprecated macro block; pure compute |
| A7 | Volume profile T5 derivation | `data/volume_profile.py` | 30 free features from existing tick data |

## Stream B — Headless Python migration (start week 1)

| # | Task | Module | Depends on |
|---|---|---|---|
| B1 | Stand up headless MT5 terminal on VPS in broker region | infra | — |
| B2 | Port `OnTick` orchestrator to Python | `live/executor.py` | A1 (need tick stream) |
| B3 | Port hot-reload from `ModelWatcher.mqh` | `live/hot_reload.py` | — |
| B4 | Port reconnection state machine | `live/session_keepalive.py` | B2 |
| B5 | Port position management | `live/position_manager.py` | B2 |
| B6 | Port risk authority (CRO/Supervisor/Worker) | `live/risk_engine.py` | B5 |
| B7 | Port broker-scan + symbol-filter | `data/broker_scan.py`, `data/symbol_filter.py` | — |
| B8 | Supervisor process | `ops/supervisor.py` | B2–B7 |
| B9 | Dashboard (read-only) | `ops/dashboard.py` | B8 |
| B10 | **Cutover dry-run** — run executor in `lot=0` shadow mode against live ticks for ≥7 days | — | B1–B9 |
| B11 | **Cutover** — disable mk4 EA, switch to mk5 executor with reduced sizing | — | B10 + manual sign-off |

## Stream C — Intelligence stack (overlapping with B; ramp up after B10)

Build order from intelligence-stack doc, NOT layer numbering:

| # | Task | Module | Why ordered this way |
|---|---|---|---|
| C1 | **L6a + L6c** — drift detection + champion/challenger | `self_update/drift.py`, `self_update/champion_challenger.py` | Safety first; works with existing models unchanged |
| C2 | **L1 OFI/VPIN/Kyle's λ workers** | `quant/ofi_worker.py`, `vpin_worker.py`, extend `liquidity_worker.py` | Biggest predictive lift per dev hour; needs A5 |
| C3 | **L4 risk-aware sizer** (closed-form Kelly chain) | `sizing/risk_aware_sizer.py` | Single file, isolated, testable in backtest |
| C4 | **L5 triple-barrier + EV exit** | rewrite `models/modify_net.py` head | Big PnL improvement; modest effort |
| C5 | **L2 trade-type router** | `models/trade_type_router.py` | Most invasive; saved for last |
| C6 | **L1 self-state worker** | `quant/self_state_worker.py` | Adds 13-dim block; depends on C1 metrics |
| C7 | **L3 regime + Kalman residual + DDM/Page-Hinkley** | extend `quant/regime_worker.py`, `live_monitor.py` | Builds on C1 drift framework |
| C8 | **L6b** reservoir replay buffer | `self_update/replay.py` | Once C1 is in production for 30+ days |
| C9 | **L6d** EMA weight averaging | `training/exporter.py` | 3 lines; flip on once champion/challenger has stabilized |
| C10 | **L6e** self-supervised pretraining | `training/ssl_pretrain.py` | Only when adding new symbols |

## Stream D — Models (gated by data availability)

| # | Task | Module | Depends on |
|---|---|---|---|
| D1 | Port existing PRISM/GNN/APEX/CE training onto mk5 cache layout | `training/train.py` | A3 (history) |
| D2 | Add **TLOB** as 5th specialist | `models/tlob.py`, `train.py tlob` | A5 (≥30 days L2) |
| D3 | Add **fill-probability** head (survival analysis on LOB) | `models/fill_prob.py` | A5 |
| D4 | Add **hedge_net** (pair-aware) | `models/hedge_net.py` | A6 (cointegration) |
| D5 | Cloud nightly retrain pipeline | `training/cloud_runner.py` | D1 baseline working locally |
| D6 | EWC online incremental fine-tune | `training/ewc.py` | D5 + C8 (replay buffer) |

---

## Hard gates (do not skip)

| Gate | Before | Why |
|---|---|---|
| L2 validation passes (A2) | starting LOB capture (A5) or TLOB (D2) | Don't burn capture cycles on broker that won't deliver |
| Shadow run ≥7 days (B10) | live cutover (B11) | mk5 has new code paths in critical positions |
| Reduced sizing for ≥30 days post-cutover (B11) | full sizing | Production validation |
| Champion/challenger framework live (C1) | any retrained model going to production (D5) | No model ships without the gate |
| Drift detector live (C1) | EWC fine-tune (D6) | Online learning needs drift signals to trigger / pause it |
| Audit-leakage tests pass on TLOB (D2) | TLOB enters meta-controller pool | Microstructure label leakage is silent and devastating |

## What can run in parallel

- **Stream A and Stream B** are fully independent except A1 → B2.
- **Stream C** depends on B10 (need executor running to wire in workers), but C1+C2 can be built and unit-tested in isolation before that.
- **Stream D2 (TLOB)** is the slowest item because it waits 30+ days on A5 capture. Start everything else while A5 accumulates.

## What we are explicitly NOT building

- ❌ Macro features, fundamentals, FRED, COT, economic calendar, news scraping
- ❌ MQL5 EA / .mqh files (everything moves to Python)
- ❌ JSON IPC layer between processes
- ❌ FPGA / colocation / sub-µs infrastructure (wrong game for HYDRA)
- ❌ LLM in the live decision loop (too slow, too expensive, brittle)

---

## Time/effort sketch (rough)

| Phase | Calendar time | Dev effort |
|---|---|---|
| Stream A (data foundation) | 2–3 weeks (A5 needs 30+ days for capture) | ~5 dev-days code; rest is waiting |
| Stream B (headless migration) | 3–4 weeks | ~10–15 dev-days code |
| Stream B10 shadow run | 7 days | passive |
| Stream C (intelligence layers) | 4–6 weeks rolling | ~15–20 dev-days code |
| Stream D2 (TLOB to production) | 6–8 weeks (gated by capture) | ~5 dev-days code + training time |

**Earliest realistic mk5 production cutover:** 6–8 weeks from start (assuming Stream B finishes in parallel with Stream A capture). TLOB and full intelligence stack come online over the following 2–3 months.
