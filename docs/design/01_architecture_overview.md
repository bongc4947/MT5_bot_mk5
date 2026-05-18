# 01 — Architecture Overview

## The mk4 → mk5 jump in one diagram

```
mk4 (split brain):
    Python (training + JSON workers)  ──files──►  MT5 EA (MQL5 execution)
        │                                              │
        ├─ writes .onnx                                ├─ OnnxRun
        ├─ writes HYDRA4_*.json (~10 files)            ├─ ModelWatcher polls
        └─ reads HYDRA4_ea_signals.csv                 └─ writes signal CSVs

mk5 (single process):
    Python (training + workers + EXECUTION)
        │
        ├─ MetaTrader5 pkg ──► headless terminal ──► broker
        │     (or FIX direct ──► broker)
        ├─ in-process onnxruntime sessions, hot-reloaded by mtime
        ├─ in-process state objects, no file IPC
        └─ training runs on cloud GPU; weights rsynced back
```

## Why this is better

| Concern | mk4 | mk5 |
|---|---|---|
| Languages to maintain | MQL5 + Python | Python only |
| Files to compile | 3 `.mq5` + 32 `.mqh` | 0 |
| Cross-process state sync | 10+ JSON files via Common Files | in-memory objects |
| Latency overhead per JSON file | 5–60s polling | n/a |
| Reproducibility | EA + Python versions must match | single repo, single SHA |
| Cloud deploy | requires Windows + Wine + MT5 | requires Windows VPS for MT5; rest cloud-portable |
| Debug | MetaEditor + Python debugger | one Python debugger |

## What's lost vs what's gained

**Lost:**
- MT5's `OnTick()` µs-class callback — replaced by Python polling at 50–100ms.
- MT5's `OnTradeTransaction` callback — replaced by polling `mt5.history_deals_get` and diffing.
- MQL5's reconnection state machine — must be reimplemented in Python (~50 lines).

**Gained:**
- Single deploy unit, single language, single debugger.
- Native ONNX runtime with full Python tooling (profiling, async batching, multi-session).
- Trivial containerization (terminal in headless WINE container, Python in companion container).
- The whole "Common Files JSON IPC" layer disappears — every state read becomes an attribute access.

## Why the latency loss doesn't matter for HYDRA

Your fastest decision today is M5 bar close (~300,000ms cadence). Even your scalp class targets seconds-to-minutes hold times. The 50–100ms polling overhead in Python is:
- 0.03% of the M5 cadence
- 1–10% of the fastest scalp's hold time
- Three orders of magnitude faster than the model's confidence in any signal

True HFT (sub-millisecond competition for the same price level) is a different game requiring FPGAs, colocated servers, and raw FIX. mk5 is not in that game and shouldn't try to be. It plays the **microsecond-tolerant scalp / momentum / hedge** game where the moat is signal quality, not pipe latency.

## Process layout

```
mt5_bot_mk5/                                  worker process layout
│
├─ python/
│   ├─ live/
│   │   ├─ executor.py            ◄ MAIN — replaces OnTick orchestrator
│   │   │     ├─ tick_loop()                  100ms cadence
│   │   │     ├─ on_bar_close()               per-symbol M5/H1 events
│   │   │     ├─ on_position_event()          via deals diff polling
│   │   │     └─ shutdown()                   signal-handler graceful drain
│   │   ├─ tick_loop.py           ─ tick subscriber + ring buffer
│   │   ├─ position_manager.py    ─ open/close/modify orders via mt5.order_send
│   │   ├─ risk_engine.py         ─ CRO/Supervisor/Worker authority + DD pause
│   │   ├─ hot_reload.py          ─ filesystem watcher → atomic session swap
│   │   └─ session_keepalive.py   ─ MT5 reconnection state machine
│   │
│   ├─ models/                    ─ PRISM, GNN, APEX, CE, TLOB, fill_prob, modify_net
│   ├─ quant/                     ─ vol/corr/regime/momentum/liquidity + OFI/VPIN/Kyle
│   ├─ data/                      ─ tick_capture, lob_capture, dukascopy, parquet io
│   ├─ training/                  ─ trainer, dataset, exporter, _seeding
│   ├─ sizing/                    ─ risk_aware_sizer (closed-form Kelly chain)
│   ├─ self_update/               ─ drift detector, EWC, replay buffer, champion/challenger
│   └─ ops/
│       ├─ supervisor.py          ─ process supervisor (replaces hydra_control.py)
│       ├─ dashboard.py           ─ TUI / metrics
│       └─ live_monitor.py        ─ rolling Sharpe / WR / PF / drift signals
│
├─ data/                          ─ parquet caches; mmap float16 features
├─ models_out/                    ─ .onnx + meta.json (per symbol per agent)
├─ docs/                          ─ this folder
└─ deploy/                        ─ headless terminal config, systemd unit, Dockerfile
```

There is **no `ea/` folder** in mk5. There is no MQL5 anywhere in the repo.

## Single supervisor process

`ops/supervisor.py` replaces the mk4 `hydra_control.py` control center. One Python process spawns:

- **Live executor** (the only process touching the broker)
- **Workers** (vol/corr/regime/momentum/liquidity + OFI/VPIN) as in-process asyncio tasks (not subprocesses) — no file IPC needed
- **Tick / LOB capture daemon** as a separate process (different lifecycle, can crash without taking down trading)
- **Drift detector** as in-process task on the executor
- **Dashboard** as a separate process (read-only, can crash freely)

Two processes total in the critical path: executor + capture. Everything else is async tasks inside the executor.
