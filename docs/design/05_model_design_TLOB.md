# 05 — Model Design Deep Dive: TLOB as a New Microstructure Agent

TLOB (Transformer with Dual Attention on Limit Order Book, arxiv 2502.15757) slots into HYDRA mk5 as a **fifth specialist** alongside PRISM/GNN/APEX/CE — a tick-microstructure agent.

Picked because: (a) open PyTorch code, (b) small enough for ONNX, (c) solves a real gap (mk4 has no L2 signal), (d) can be added without touching existing agents.

## Architecture (textual diagram)

```
                          TLOB ─ Tick-Microstructure Agent

   MT5 L2 book (mt5.market_book_get)
       │
       │ 10-level snapshots @ 100ms
       ▼
   ┌─────────────────────────────────┐
   │  LOB normalizer                 │   per-symbol mid-price normalization
   │  (40 features × T snapshots)    │   z-score over rolling 1h window
   └────────────┬────────────────────┘
                │  (B, T=128, F=40)
                ▼
   ┌─────────────────────────────────┐
   │  Patch embedder                 │   1D conv stride=4 → (B, T/4=32, d=64)
   └────────────┬────────────────────┘
                ▼
   ┌─────────────────────────────────┐
   │  Spatial attention block        │   attention across 40 LOB features
   │  (depth-wise across F)          │   per snapshot
   └────────────┬────────────────────┘
                ▼
   ┌─────────────────────────────────┐
   │  Temporal attention block       │   attention across time tokens
   │  (causal mask)                  │
   └────────────┬────────────────────┘
                ▼  stacked × N_layers (4–6)
   ┌─────────────────────────────────┐
   │  Mean-pool over time            │
   │  Linear(d → 1)                  │   logit (or 3-way for {down,flat,up})
   └────────────┬────────────────────┘
                ▼
        TLOB output: (dir_prob, conf)
                │
                │  fused as a NEW exec block:
                ▼  exec slots 1120–1131 (12-dim TLOB block)
       [HYDRA exec model bumps to 1132-dim]
       → meta.json publishes new exec_feature_dim
       → live executor picks it up (hot-reload handles dim changes)
```

Total params at this size: ~5–8M. Inference on CPU: ~0.5–1.5ms per snapshot. On GPU: <0.1ms.

## ONNX export feasibility

**Verdict: clean export, no surgery needed.**

- TLOB is vanilla PyTorch `nn.Module`: `MultiheadAttention` + `LayerNorm` + `Conv1d` + `Linear`. Every op in ONNX opset 17.
- **Bump opset 12 → 17** for native `LayerNormalization` op (mk4 used 12 which decomposes — works but slower).
- Export:
  ```python
  torch.onnx.export(model, dummy, "HYDRA5_TLOB_{SYM}_dir_det.onnx",
                    opset_version=17, dynamic_axes={'x': {0: 'B'}})
  ```
- Existing `python/exporter.py` → `onnxsim` → OnnxRuntime validation pipeline catches any unsupported op (same as it does today for PRISM/APEX).
- **MC Dropout variant**: TLOB doesn't natively use dropout in attention; add `Dropout(p=0.1)` after each attention block, export with `training=True` retained as constant nodes. Get T=20 epistemic uncertainty.
- **Output shape choice**: keep `[1, 1]` logit (sigmoid → P(up vs down within H ticks)) to match other direction models.

## Plan against the Hydra pipeline

| Phase | Existing | TLOB addition |
|---|---|---|
| Data fetch | `fetch_deep_history.py` (M5+ bars) | NEW `data/lob_capture.py` — `mt5.market_book_add()` daemon |
| Feature cache | `feature_cache.py` (float16 mmap) | NEW `data/lob_cache.py` — float16 mmap of `(N, T=128, F=40)` |
| Labels | `labeler.py` (Sharpe + early-onset) | REUSE — same forward-return labels at LOB sample timestamps |
| Model | `models/{prism,gnn,apex,ce}.py` | NEW `models/tlob.py` |
| Training | `train.py {agent}` | NEW `train.py tlob` subcommand |
| Export | `exporter.py` | REUSE — opset bump to 17 |
| Live exec | exec slots 0–1119 | EXTEND to 1131 with TLOB direction+confidence+per-level imbalance |
| Hot reload | `live/hot_reload.py` | REUSE — TLOB is just another `.onnx` |
| Meta-controller | `meta_controller.py` Sharpe-softmax | EXTEND — TLOB enters as 5th worker |

Estimated effort: ~3–5 dev days for integration, separate from training time.

## Data requirements

| Item | Need | Notes |
|---|---|---|
| L2 book depth | 10 levels per side (40 floats per snapshot) | Broker must support. Many MT5 brokers expose only top-of-book — verify before committing. |
| Snapshot rate | 100ms or every-tick | Polling vs `BookEvent`. |
| History | 1–3 months per symbol minimum | 70k–200k snapshots/day per symbol → 6M–18M samples for 3 months. |
| Storage | ~3–10 GB per symbol per 3 months | Parquet+zstd, float16. |
| Sync | LOB timestamp aligned with M5 bar clock | Critical for label alignment. |

**Day-1 go/no-go:** run `mt5.market_book_add("EURUSD"); mt5.market_book_get("EURUSD")` against your broker. If you get only 1 level, fall back to top-of-book features (still useful, but weaker).

Brokers known for full L2: Pepperstone (cTrader Pro), IC Markets, Tickmill, FXOpen, Darwinex.

## Hardware requirements

### Training

| Tier | GPU | RAM | Disk | Time per symbol per 3-mo dataset |
|---|---|---|---|---|
| Minimum | GTX 1660 Super (6 GB) | 16 GB | 200 GB SSD | ~2–4 h |
| Recommended | RTX 4070/4080 (12–16 GB) | 32 GB | 500 GB NVMe | ~30–60 min |
| Enterprise | A100 40 GB / H100 / RTX 6000 Ada | 64 GB+ | 1 TB+ | ~10–20 min |

Bottleneck is **disk I/O on the LOB cache**, not GPU compute. The float16 mmap pattern from `feature_cache.py` carries over.

### Inference (live)

- CPU-only is fine. ~0.5–1.5ms per inference on a modern x86 core. M5 cadence has 300,000ms of headroom.
- 12 symbols × MC T=20 × 100ms cadence is still <500ms/sec on one core.

## Cloud training feasibility

Fully cloud-trainable. mk4 already has `HYDRA_COLAB_TRAINING.ipynb` — TLOB drops in as another `train.py tlob` invocation.

Best fit options ranked:
1. **Vast.ai / RunPod / Lambda Labs** spot — RTX 4090 at $0.30–0.50/hr. Full TLOB retrain across 12 symbols ~2–4 h = $1–2.
2. **Modal / Replicate** — serverless GPU; pay only for the 30 min of compute; great for nightly retrain crons.
3. **Colab Pro+** — A100 access, but session limits make scheduled retrains awkward.
4. **Own RTX 4070 box** — once data is on disk, cheapest long-term.

### Workflow that fits the architecture
- LOB capture daemon runs **on the VPS next to MT5** (must — book events are local to terminal session).
- Daily `rclone sync` of LOB parquet → cloud bucket (S3/R2).
- Cron-triggered training job pulls data, trains, exports ONNX, pushes back to VPS.
- Hot-reload picks up the new `.onnx` automatically — no restart.

## Hot reload feasibility

Already solved by mk4's pattern, ported to Python in mk5:

```python
# python/live/hot_reload.py
class HotReloadableSession:
    def __init__(self, path):
        self._lock = threading.RLock()
        self._sess = ort.InferenceSession(path)
        self._mtime = os.path.getmtime(path)
        self._path = path

    def maybe_reload(self):
        m = os.path.getmtime(self._path)
        if m == self._mtime: return
        new = ort.InferenceSession(self._path)   # build outside lock
        with self._lock:
            self._sess, self._mtime = new, m

    def run(self, x):
        with self._lock:
            return self._sess.run(None, {"x": x})
```

Atomic swap, zero dropped ticks. TLOB hot-reloads exactly the same way as PRISM/APEX.

## Slow evolution feasibility

Three knobs, all compatible with existing meta-controller and DRM:

1. **Rolling-window retraining** — nightly job retrains TLOB on the last 90 days of LOB. Old model keeps running until new `meta.json` checksum changes.
2. **EMA weight averaging** — shadow model whose weights are EMA of the last N daily checkpoints (`θ_ema = 0.95·θ_ema + 0.05·θ_new`). Deploy the EMA, not the raw checkpoint. Suppresses overnight regime overfitting.
3. **Champion/challenger via Sharpe meta-controller** — every retrain produces a new TLOB candidate. Run in shadow mode (logs predictions, no sizing) for K trades. If Sharpe over a sliding 252-trade window beats live model by >ε, promote. `meta_controller.py` Sharpe-softmax already does this for PRISM/GNN/APEX/CE; TLOB joins as 5th worker, gets demoted automatically if it underperforms.

## Realistic risks

- **Broker doesn't expose full L2** — biggest single risk. Validate before any code is written.
- **L2 → label leakage** — forward returns must be cut at the LOB snapshot timestamp, not the M5 bar boundary. `audit_leakage.py` should grow a TLOB-specific check.
- **Snapshot drops** — `market_book_get` polling can miss updates under load. Prefer event subscription. Mark missing snapshots with a `stale` flag rather than zero-fill.
- **Spread contamination** — if broker widens spreads asymmetrically, TLOB learns the *broker's* book, not the *market*. Cross-validate with a Tier-1 broker if possible.
