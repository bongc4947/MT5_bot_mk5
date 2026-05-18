# 02 — Headless Python Migration (scrubbing the MT5 terminal/EA)

## Hard fact

The official `MetaTrader5` Python package is **not** a standalone broker connector. It's an IPC client that talks to a running MT5 terminal process via a local pipe.

What this means: you cannot literally remove the terminal. But you **can** remove charts, EAs, the GUI as a workflow surface, and the entire MQL5 codebase.

## Three execution-surface options

### Option A — Headless terminal + pure-Python execution  ◄ chosen for mk5

- Terminal runs minimized to tray on a VPS in the broker's region.
- No charts attached. No EA loaded. Just a logged-in terminal sitting idle.
- Python becomes the only execution surface: `mt5.initialize()` → `mt5.symbol_info_tick()` → `mt5.order_send()` → `mt5.positions_get()`.
- The `OnTick()` orchestrator becomes a Python `while True` loop on 50–100ms cadence.

**Pros:** keeps broker compatibility, keeps reconnection safety of the terminal backend, single language.
**Cons:** still needs a Windows host (WINE works, but adds risk).

### Option B — FIX API direct to broker

- Bypass MT5 entirely. Speak FIX 4.4 to brokers that publish it (Pepperstone, IC Markets, LMAX, Saxo).
- Python libs: `quickfix-python`, `simplefix`.

**Pros:** real µs latency, real L2 depth, no Windows requirement.
**Cons:** retail FIX is rare; usually requires institutional account or higher minimums; you rebuild order routing, reconnection, and symbol mapping from scratch.

**Verdict for mk5:** Option B is a future migration target if the broker permits; not a launch requirement.

### Option C — Cloud broker bridge (MetaApi, ctrader-open-api)

- MetaApi runs the terminal for you in their cloud and exposes REST/WS.

**Pros:** cloud-native, no Windows host needed.
**Cons:** adds vendor + 50–200ms hop. Defeats some of the latency rationale.

**Verdict for mk5:** rejected. Not worth a vendor dependency.

## Migration plan: mk4 → mk5

### What gets deleted from the codebase

```
ea/                                          DELETE (entire folder)
├── MT5_Bot_mk4_BrokerScan.mq5               ├── ported into python/data/broker_scan.py
├── MT5_Bot_mk4_CalendarExport.mq5           ├── deprecated (no calendar in mk5)
├── MT5_Bot_mk4_HYDRA.mq5                    ├── ported into python/live/executor.py
└── includes/                                └── all .mqh files DELETED
```

### What each `.mqh` becomes in Python

| mk4 (MQL5) | mk5 (Python) |
|---|---|
| `FeatureEncoder.mqh` | `quant/feature_engine.py` (already exists; expand) |
| `OnnxAgent.mqh` | `live/onnx_session.py` (wraps `onnxruntime.InferenceSession`) |
| `ExecAgent.mqh` | `live/onnx_session.py` (same wrapper, different model) |
| `ModifyAgent.mqh` | `live/onnx_session.py` |
| `ModelWatcher.mqh` | `live/hot_reload.py` |
| `RunLogger.mqh` | `ops/run_logger.py` |
| `MarketHours.mqh` | `data/market_hours.py` (already exists) |
| `LimitOrderManager.mqh` | `live/position_manager.py` |
| `MCDropout.mqh` | `live/onnx_session.py` (T=20 forward-pass loop) |
| `StateMachine.mqh` | `live/executor.py` (state enum) |
| `Dashboard.mqh` | `ops/dashboard.py` |
| `BrokerScanner.mqh` | `data/broker_scan.py` |
| `BrokerConfig.mqh` | `data/broker_config.py` |
| `SymbolFilter.mqh` | `data/symbol_filter.py` |
| `MetaController.mqh` | `live/meta_controller.py` (already exists in `models/`) |
| `RiskManager.mqh` | `live/risk_engine.py` |
| `PositionSizer.mqh` | `sizing/risk_aware_sizer.py` |
| `TradeStacker.mqh` | `live/position_manager.py` |
| `TrailingManager.mqh` | `live/position_manager.py` (triple-barrier exit logic) |
| `MicroScalper.mqh` | rolled into TLOB scalp class (intelligence-stack L2) |
| `TickBuffer.mqh` | `data/tick_buffer.py` |
| `*Loader.mqh` (5 enterprise loaders) | gone — workers are in-process now |
| `EconomicCalendar.mqh` | DELETED — no calendar in mk5 |

### What dies entirely (no replacement)

- Common Files JSON IPC — all 10 `HYDRA4_*.json` files
- All file-based hot-reload watching with mtime diffing — handled by Python `watchdog` library or simple mtime poll inside `hot_reload.py`
- The Defines.mqh ↔ config.py sync burden — only one source of truth now
- Per-symbol `.mq5` recompilation cycle

## Hot reload in pure Python

```python
# live/hot_reload.py — sketch
import threading, os, onnxruntime as ort

class HotReloadableSession:
    def __init__(self, path):
        self._lock = threading.RLock()
        self._sess = ort.InferenceSession(path, providers=['CPUExecutionProvider'])
        self._mtime = os.path.getmtime(path)
        self._path = path

    def maybe_reload(self):
        m = os.path.getmtime(self._path)
        if m == self._mtime:
            return False
        new = ort.InferenceSession(self._path, providers=['CPUExecutionProvider'])
        with self._lock:
            self._sess, self._mtime = new, m
        return True

    def run(self, x):
        with self._lock:
            return self._sess.run(None, {"x": x})
```

Atomic session swap, zero dropped ticks. `executor.py` calls `maybe_reload()` once per second on each model.

## Reconnection state machine

`live/session_keepalive.py` runs as an asyncio task:

```
INIT → AUTH → READY ↔ TRADING ↔ DISCONNECTED → RECONNECT → AUTH → READY
                          │
                          └─ on disconnect: position_manager.freeze_new_entries(),
                                            log to ops, page on >60s outage
```

State transitions logged for post-mortem. Trading resumes only after a clean ping round-trip.

## Risks of going pure-Python

1. **Python GIL** — addressed by keeping the hot path single-threaded (one event loop per executor process); workers run in asyncio tasks, not threads.
2. **GC pauses** — addressed by pre-allocating numpy arrays for ticks/features, reusing buffers, calling `gc.disable()` during the tight tick loop and `gc.collect()` once per minute.
3. **MetaTrader5 package thread-safety** — it's not. Wrap all `mt5.*` calls behind a single asyncio lock. Performance hit is negligible at our cadence.
4. **Terminal crash recovery** — the terminal can crash; Python won't notice until the next call returns an error. Detect via `mt5.terminal_info()` heartbeat every 5s; restart terminal via `subprocess` if `last_ping_age > 30s`.
5. **Order idempotency** — `order_send` can succeed at the broker but fail to return. Always reconcile by querying `positions_get` after a send, never trust the return alone.
