# 15 — Cloud Training, Data Sourcing & Hardware Tiers

How mk5 trains a transformer it could never train locally, and deploys a
model that always fits the hardware in front of it.

## The constraint that drives this design

Local box (detected): **17 GB RAM · 8 cores · NVIDIA MX250, 2 GB VRAM.**

The MX250 is an entry-level laptop GPU. It can *run* inference all day, but
it would need hours per epoch to *train* a transformer. So:

- **Training → cloud** (Kaggle free T4 = 16 GB VRAM, ~40× the MX250's throughput).
- **Inference → local** (the MX250, or CPU, runs the exported ONNX in milliseconds).

Everything below makes that split automatic and safe.

---

## 1. The model: PatchTST, in three tiers

One architecture (PatchTST — channel-independent patch transformer, see doc 05
lineage), three sizes. Same code, same ONNX graph shape, different width/depth.

| Tier | Label | d_model | layers | heads | ~params | ONNX | infer RAM | trains on |
|---|---|---|---|---|---|---|---|---|
| **S** | Scout  | 64  | 2 | 4 | ~0.1 M | ~0.3 MB | ~2 MB  | GPU_TINY / CPU |
| **M** | Hunter | 128 | 4 | 8 | ~0.5 M | ~2 MB   | ~9 MB  | GPU_SMALL (4-8 GB) |
| **L** | Apex   | 256 | 6 | 8 | ~3.2 M | ~13 MB  | ~51 MB | GPU_MEDIUM (Kaggle T4) |

**Key fact:** PatchTST is *small*. Even Tier-L is ~3 M params — its inference
working set (~51 MB) fits the 2 GB MX250 with 40× headroom. The binding
constraint on a weak GPU is **training throughput**, not memory. That is why
training is gated on device *class*, not raw VRAM.

### The two guarantees

1. **Local-first floor.** The pipeline *always* produces Tier-S. There is
   always a model the current hardware can both train (as a fallback) and run.
2. **Auto-upgrade.** `cloud/model_tiers.select_inference_tier()` loads the
   *largest tier present on disk that the local box can run*. Train Tier-L in
   the cloud, sync the ONNX down, and the live loop picks it up — **no code
   change**. The day you buy a better GPU, the same detector selects a bigger
   tier on the next start. Profit funds hardware; hardware unlocks the next tier;
   the software already knows how to use it.

`python/cloud/model_tiers.py` encodes both. `python/cloud/hardware.py` is the
single detector used by *both* the cloud trainer and the local inference loop.

---

## 2. Data — what to feed

Price + microstructure only. **No macro, no fundamentals, no calendar** (locked).

### Input channels (per symbol, per bar)

| Channel group | Fields | Source |
|---|---|---|
| OHLCV | open, high, low, close, tick_volume | MT5 `copy_rates_*` |
| Spread | spread (points) | MT5 rates struct |
| Real volume | real_volume (if broker provides) | MT5 rates struct |
| Derived (in-pipeline) | log-return, true range, range/ATR, body/range, up/down tick ratio, rolling z-score | computed by the feature pipeline — *not* fetched |

### Timeframes

The transformer is fed a **multi-timeframe stack**: M5 (primary) + M15 + H1 +
H4 + D1, each as its own patch sequence. M5 carries the entry-grain signal;
higher TFs carry regime. The tick-bar parquets (`HYDRA4_TBARS_*`) feed the
scalp path.

### Volume / history needed

| Purpose | Minimum | Comfortable |
|---|---|---|
| Tier-S train | 1 yr M5 / symbol | 3 yr |
| Tier-M train | 3 yr M5 / symbol | 5 yr |
| Tier-L train | 5 yr M5 / symbol | 8 yr, multi-symbol pooled |
| Backtest holdout | last 6 months, never trained on | — |

Multi-symbol pooling (one model, symbol id as a covariate) multiplies
effective data and is the recommended path for Tier-M/L.

---

## 3. Data — how to source it

Two sources, both free, both already used by mk4.

### A. MT5 export (recent + live truth)

The `MetaTrader5` Python package on the local box pulls bars straight from the
broker terminal:

```python
import MetaTrader5 as mt5
mt5.initialize(login=..., server=..., password=...)
rates = mt5.copy_rates_from_pos("EURUSD", mt5.TIMEFRAME_M5, 0, 500_000)
# → structured array → parquet
```

This is ground truth for the broker you actually trade on. Good for the most
recent ~3-5 years (brokers prune old history).

### B. Dukascopy (deep history backfill)

For 8+ years, free, high quality:

```bash
npx dukascopy-node -i eurusd -from 2017-01-01 -to 2025-12-31 -t m5 -f csv
```

→ convert to the same parquet schema, splice behind the MT5 data.

### C. Package as a Kaggle Dataset

```
1. Locally: export parquets → data/parquet/HYDRA5_FEAT_{SYMBOL}_{TF}.parquet
2. Zip → HYDRA5_data_bundle.zip
3. kaggle datasets create -p ./bundle      (or the website upload)
   → dataset slug e.g. bongcruz/hydra5-data-bundle
4. The training notebook attaches that dataset; it mounts at /kaggle/input/
```

Re-upload as a new dataset *version* whenever you refresh data. The notebook
auto-detects the newest version.

---

## 4. The run script is environment-aware

`python/cloud/hardware.py :: detect_environment()` answers two questions on
*every* box, with no configuration:

1. **Where** — Kaggle / Colab / generic cloud / local (`Platform` enum).
2. **What** — CPU-only / tiny / small / medium / large GPU / Apple-MPS
   (`DeviceClass` enum), with VRAM, RAM, core count.

From that, automatically:

| Decision | Function |
|---|---|
| Which tier to **train** | `tier_for_training(env, requested="auto")` |
| Batch size | `suggest_batch_size(env)` — power-of-two from the VRAM/RAM budget |
| Mixed precision | `env.amp_ok` |
| Which tier to **load for inference** | `select_inference_tier(env, available_onnx)` |

The Kaggle notebook calls `tier_for_training(env)` → on a T4 it trains Tier-L;
if Kaggle gives you a P100 it still trains L; if you run the same notebook on
Colab's weaker instance it silently drops to M. **One notebook, every platform.**

`TRAIN_TIER` knob: `"auto"` (default — biggest the box supports) or force
`"S"/"M"/"L"`. A forced tier is capped down to what the box can practically do,
never up.

---

## 5. The EA / inference loop is hardware-aware too

The live loop (`live/strategy_adapter.py` + `live/onnx_session.py`) is the
"EA" side. At start-up and after every model sync it runs:

```python
from cloud.hardware import detect_environment
from cloud.model_tiers import select_inference_tier

env = detect_environment()
available = [t for t in ("S","M","L")
             if (models_dir / f"HYDRA5_{agent}_{sym}_dir_{t}.onnx").exists()]
tier = select_inference_tier(env, available)      # largest the box can run
session = HotReloadableSession.from_path(
    models_dir / f"HYDRA5_{agent}_{sym}_dir_{tier.name}.onnx")
```

So:

- On the **MX250 today** → it finds `S/M/L` on disk, confirms the MX250 can run
  L's ~51 MB working set, loads **Tier-L**.
- On a **CPU-only VPS** → same logic, still loads the largest that fits RAM.
- After a **GPU upgrade** → next restart, `select_inference_tier` returns the
  same or bigger tier automatically. Zero code change.

The ONNX-Runtime provider is also chosen from `env`: `CUDAExecutionProvider`
when `env.torch_cuda or env.vram_gb>0`, else `CPUExecutionProvider`.

---

## 6. End-to-end flow

```
   LOCAL (MX250)                         CLOUD (Kaggle T4)
   ─────────────                         ─────────────────
   1. export bars via MT5  ─┐
   2. backfill Dukascopy   ─┤
   3. zip → Kaggle Dataset ─┘──upload──►  4. notebook attaches dataset
                                          5. detect_environment() → T4/MEDIUM
                                          6. tier_for_training()  → Tier-L
                                          7. train PatchTST multi-task
                                          8. ALSO export Tier-S (floor)
                                          9. ONNX export + purged-CV gate
                                         10. zip HYDRA5_onnx_*.zip
   11. download onnx bundle  ◄──────────────┘
   12. select_inference_tier() → loads Tier-L (fits MX250 inference)
   13. live loop runs
```

Steps 5-9 are the run script being environment-aware. Step 12 is the EA being
hardware-aware. Step 8 is the local-first guarantee.

---

## 7. git / repo

mk5 is its own standalone repository: `github.com/bongc4947/MT5_bot_mk5`. The
Kaggle notebook clones it directly — the repo root *is* the project. If the
repo is private, store a GitHub PAT as a Kaggle Secret named `GH_PAT`.

---

## 8. Build status — the full pipeline is live

**Built + tested (163 tests pass):**
- `cloud/hardware.py` — platform + device detection, batch-size heuristic
- `cloud/model_tiers.py` — Tier-S/M/L registry, training gate, inference selector
- `cloud/patchtst.py` — multi-task PatchTST (direction / volatility / quantile heads)
- `cloud/dataset.py` — 8-channel OHLCV features + 3-class labels + parquet loader
- `cloud/train_cloud.py` — hardware-aware training driver, purged split, ONNX export
- `cloud/notebook_entry.py` — `run()`, the function the notebook cell calls
- `cloud/CELLS_TEMPLATE.md` — the single copy-paste Kaggle/Colab cell

**Verified on the actual local hardware (MX250, 2 GB):**
Tier-S trained end-to-end — 3 epochs, 143 s, produced
`HYDRA5_PRISM_EURUSD_dir_S.onnx` (240 KB), which `onnxruntime` loads and runs
batched. The local-first floor literally ran on the user's laptop GPU.

**To run on Kaggle:** copy the cell from `CELLS_TEMPLATE.md` into one Kaggle
cell. With a T4 it auto-picks Tier-L, also trains Tier-S, exports both.

**Still deferred:** exporting the volatility + quantile heads as extra ONNX
outputs so the risk-aware sizer can consume the forecast distribution
(currently only the direction head `p_up` is exported).
