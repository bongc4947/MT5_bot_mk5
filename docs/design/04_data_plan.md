# 04 — Data Plan (price & microstructure only)

**Locked-in:** no macro, no fundamentals, no economic calendar, no LLM-scraped news. Just data the market itself produces.

## The data pyramid (build bottom-up)

```
                    ┌──────────────────────────┐
            T6      │  Synthetic augmentation  │  rare regimes (GAN/diffusion)
                    └──────────────────────────┘
                ┌──────────────────────────────────┐
        T5      │  Volume profile / footprint      │  derived
                └──────────────────────────────────┘
            ┌──────────────────────────────────────────┐
    T4      │  Cross-asset price relationships         │  derived
            │  (cointegration, rolling correlation)    │
            └──────────────────────────────────────────┘
        ┌──────────────────────────────────────────────────┐
T3      │  L2 order book / depth-of-market                 │  ◄ biggest lift
        │  (OFI, VPIN, Kyle's λ, queue, imbalance)         │
        └──────────────────────────────────────────────────┘
    ┌──────────────────────────────────────────────────────────┐
T2  │  Tick data (every quote + trade)                         │  ◄ needed for T3
    │  bid, ask, last, volume @ ms or sub-ms timestamps        │
    └──────────────────────────────────────────────────────────┘
┌──────────────────────────────────────────────────────────────────┐
T1  │  OHLCV bars (M1/M5/H1/H4/D1) — existing mk4 layer            │  KEEP
    │  multi-symbol, multi-timeframe                                │
    └──────────────────────────────────────────────────────────────┘
```

---

## T1 — OHLCV bars (existing; refine)

Sources kept from mk4: MT5 + yfinance + Dukascopy. Refinements:

- Don't trust MT5 broker bars beyond ~3–5 years. Use Dukascopy as ground truth past that horizon.
- Cross-broker check: same symbol from 2 brokers; flag bars where mid-price differs > 5×ATR — these are bad ticks.
- Holiday/half-day mask: keep them in data but flag them; never train labels through them.

## T2 — Tick data (mandatory new layer)

Your current 1000-dim features are bar-derived — they cannot answer "is the spread widening right now?" or "is there toxic flow?".

| Source | Cost | Coverage | Quality | Notes |
|---|---|---|---|---|
| **Dukascopy** | Free | 60+ FX/metals/indices/crypto/oil pairs back to ~2003 | ECN-aggregated, very good | Default. `dukascopy-node` or `duka` Python lib. ~5–10 GB per FX major per year. |
| **Tickstory** | Free | Same Dukascopy underlying with format conversion | Same as Dukascopy | Use only if you want pre-built MT4/MT5 HST format. |
| **MarketData Hub** | Free, no account | 265 instruments | Good for backup sanity-check | CSV/JSON. |
| **FirstRate Data** | Paid (~$100–500 one-shot) | 20-yr intraday equities/FX/crypto/futures | Institutional grade | Only if you expand to US equities. |
| **Your own broker** | Free with account | Live + few weeks back | Mediocre | Use for live capture, not history. |

**Per-tick capture schema** (~32 bytes, float32 columns):
```
timestamp_ns, bid, ask, bid_volume, ask_volume, last, last_volume, flags
```

**Storage budget for T2:** 12 symbols × 8 years FX-major-density ticks ≈ **400–600 GB raw**, ~80–120 GB as float16 Parquet+zstd. Lives on disk, not RAM — `feature_cache.py` mmap pattern handles it.

**Capture daemon:** `python/data/tick_capture.py` subscribes to `mt5.symbol_info_tick()` polling at 50ms (or `BookEvent` if broker fires it). Append-only Parquet by day. Survive restarts via WAL-style flush every 5s.

## T3 — L2 order book / depth-of-market (the alpha layer)

This is where genuine microstructure signal lives. Source picks depend on asset class.

### Forex
- **Verify your broker exposes `mt5.market_book_get()` with > 1 level.** Many don't. Brokers known to: Pepperstone (cTrader Pro), IC Markets Raw, Tickmill ECN, FXOpen ECN, Darwinex.
- **No good free FX L2 history exists at retail.** L2 must be **captured live** going forward, starting today.
- Minimum useful sample: 30–60 days of capture before training.

### Crypto (much easier)
- **Tardis.dev** — paid, ~$0.005 per file, full L2/L3 reconstruction for Binance/Bybit/Coinbase/OKX. Best quality; pay-per-day so cheap to start.
- **Bybit free historical L2** — public, daily updates. Free starting point.
- **CoinAPI** — paid flat-files API, daily L2/L3 archives, microsecond timestamps.
- **CryptoDataDownload** — OHLCV only (no L2). Skip for T3.

### Indices / equities / futures
- **Databento** — paid, pay-per-GB; MBP-10 (top 10 levels) is the right product. ~16 PB intraday tick history. Reference for any future ES/NQ/GC expansion.

### Per-snapshot capture schema (~400 bytes, 10 levels per side)
```
timestamp_ns, [bid_px[10], bid_qty[10], ask_px[10], ask_qty[10]]
```

### Derived features from raw L2 (computed on the fly)
- **OFI** — top-N levels, signed by aggressor side
- **VPIN** — volume-bucketed toxicity score, exponential moving window
- **Kyle's λ** — regression slope of mid-price change on signed volume per bucket
- **Queue position estimate** — for own limit orders given visible book + recent fills
- **Spread % of mid**, **depth at touch**, **L2 entropy** (level concentration)

These six are all you need to feed TLOB/LiT and the OFI/VPIN workers. Don't feed raw L2 to shallow models — let the transformer eat raw, feed derived stats to the smaller exec model.

**Storage budget for T3:** 6 FX majors × 10 levels × 100ms snapshots × 8h × 252 days ≈ **120–180 GB/year** raw, ~25–40 GB as float16 Parquet+zstd.

## T4 — Cross-asset price-only signals (free, derived)

Pure derivations from T1+T2 across symbols. No new fetch needed.

| Signal | Formula | Why |
|---|---|---|
| Rolling correlation matrix | Pearson on log-returns, 30/60/240 bar windows | Inputs to portfolio-heat sizing (L4) |
| Cointegration spread | Engle-Granger / Johansen on candidate pairs | Fuel for hedge-class trades |
| Lead-lag matrix | Cross-correlation of returns at lags 1–5 bars | DXY → EURUSD, oil → CAD, etc. |
| Cross-asset OFI | Sum of OFIs across correlated pairs | Risk-on/off pulse without macro |
| Beta to a price-based "risk index" | Rolling beta vs equal-weight basket of S&P/oil/gold | Replaces VIX/DXY as the sentiment proxy — pure price |

Computed nightly into `quant/cross_asset_state.py` for live use, and as features into the cache for training.

## T5 — Volume profile / footprint (intra-bar microstructure summary)

If you don't want full L2 storage on every symbol, this is the **80/20 alternative**: per-bar summaries of *where* volume happened.

- **Volume profile** — histogram of volume-by-price within each H1/H4 bar. ~50–200 bytes per bar.
- **Point of Control / Value Area** — 3 floats per bar.
- **Delta** (buy − sell volume per bar) — single float, derived via Lee-Ready when no aggressor flag.
- **CVD (Cumulative Volume Delta)** — running sum; divergences from price are entry signals.

Add as 30-dim feature block extending existing M5/H1/H4 blocks. Works on any symbol with tick data.

## T6 — Synthetic augmentation (rare regimes only)

Dataset has plenty of normal markets but few crashes / flash events / parabolic moves. Rare-regime augmentation fills this without buying more data.

| Approach | When | Effort |
|---|---|---|
| **TimeGAN / TTS-GAN** | Matched-statistics returns for stress training | Medium |
| **Diffusion models for time series** (2025 SOTA) | Highest-quality synthetic; preserves cross-asset dependence | Higher GPU cost |
| **Block bootstrap** | Cheap baseline; resample 50–500 tick blocks | Hours of work |
| **Regime-conditional GAN (zGAN)** | Specifically targets outliers/extreme paths | Best for stress-training the risk-aware sizer |

**Use synthetic for training only, never validation.** Validation must always be held-out real data.

Recommended split: **80% real recent + 15% real rare (curated 2008/2020/2022/2024 episodes from reservoir buffer) + 5% synthetic stress paths.**

---

## Storage & ops budget

| Tier | Annual size (12 symbols) | Where it lives |
|---|---|---|
| T1 bars | ~5 GB | Existing parquet cache |
| T2 ticks | ~80–120 GB float16 zstd | NVMe local + nightly rclone to R2/B2 |
| T3 L2 (FX captured) | ~25–40 GB float16 zstd/yr | NVMe; cold-storage older months |
| T3 L2 (crypto Tardis) | ~50–80 GB if all majors | Cloud bucket, mounted via rclone for training |
| T4 cross-asset | <1 GB derived | In feature cache |
| T5 volume profile | ~3–5 GB | In feature cache |
| T6 synthetic | <2 GB per generated batch | Regenerate on demand |

**Total active disk:** ~250–400 GB. Fits on a 1 TB consumer NVMe with room. Cloud cost (Cloudflare R2 / Backblaze B2): ~$2–6/month per TB.

## Data quality gotchas (silent killers)

1. **Weekend gaps in FX** — Dukascopy ticks include the gap; features must mask Friday close → Sunday open or labels become fictional.
2. **Symbol rolls in indices/futures** — splice carefully. Use back-adjusted continuous contracts; never train across an unadjusted roll.
3. **Broker symbol naming** — `EURUSD` ≠ `EURUSD.r` ≠ `EUR/USD`. Build a canonical mapper once (`data/symbol_map.py`).
4. **Tick aggression flag absence** — most retail feeds don't tell you who hit whom. Use **Lee-Ready algorithm** (compare last vs mid); ~85% accuracy is good enough for OFI.
5. **Survivorship bias** — fine for FX/indices, real concern if equities are added later.
6. **Look-ahead in L2 reconstruction** — when replaying snapshots, never use post-event book to score pre-event signal. `audit_leakage.py` must grow an L2-aware check.
7. **Clock skew** — Dukascopy is GMT, broker is broker-local, MT5 is server-time. Convert everything to **UTC nanoseconds at ingest**.

## Module mapping

| New module | Purpose |
|---|---|
| `python/data/tick_capture.py` | Live tick subscriber daemon |
| `python/data/lob_capture.py` | L2 subscriber, broker-conditional |
| `python/data/dukascopy_fetch.py` | Replaces yfinance side of mk4's history fetcher for ticks |
| `python/data/tardis_fetch.py` | Crypto L2 history if/when needed |
| `python/data/volume_profile.py` | Derives T5 from T2 |
| `python/data/synth_augment.py` | TimeGAN/diffusion + regime-conditional bootstrap |
| `python/quant/ofi_worker.py` | Layer 1 perception |
| `python/quant/vpin_worker.py` | Layer 1 perception |
| `python/quant/cross_asset_state.py` | T4 derivations (replaces what `macro_features.py` did) |
| `python/quant/self_state_worker.py` | Layer 1 self-state vector |

**Deprecated** (do not extend, do not port to mk5):
- `fetch_macro_sentiment.py`
- `fundamental_features.py`
- `macro_features.py`
- `fetch_economic_calendar.py`
- `fetch_mt5_calendar.py`
- `export_macro_snapshot.py`
- `export_fundamental_snapshot.py`

Exec feature blocks 1040–1079 (macro + FAE) become **reserved/zero**. Replaced by:
- T3 microstructure block (1040–1059, 20-dim: OFI/VPIN/Kyle's λ/queue/spread/depth)
- T4 cross-asset block (1060–1079, 20-dim: rolling corr / lead-lag / cross-OFI / risk-basket beta)

QTW block 1080–1119 stays.

---

## Recommended build order

1. **Start tick capture today** — `tick_capture.py` against current broker. Days are non-recoverable; every day you don't capture is a day of L2 history you can never get back for FX.
2. **Backfill bar+tick from Dukascopy** — `dukascopy_fetch.py`. 2–3 hours of work, gives 8+ years of clean tick history per symbol.
3. **Validate L2 on your broker** — single command (`mt5.market_book_add(...); mt5.market_book_get(...)`). Decides whether T3 captures are FX-feasible. If not, switch broker or go crypto-only for L2.
4. **Wire OFI/VPIN/Kyle's λ workers** — once 30 days of L2 are in.
5. **Cross-asset T4 derivations** — pure compute on existing data. One afternoon. Immediate replacement for the macro block.
6. **Volume profile T5** — derive from T2. 30 features at no new data cost.
7. **Synthetic augmentation T6** — last; only after a working real-data baseline.

## What NOT to do

- **Don't buy a tick subscription before validating broker L2.** If broker has no L2, T3 alpha is gated and the subscription is half-useful.
- **Don't add news scraping back via the side door.** No "free Twitter sentiment," no "free RSS feeds." It re-introduces every cost the macro layer had.
- **Don't try to fetch L2 history for FX from anywhere — it doesn't exist at retail prices.** Capture forward; backfill the bar layer only.
