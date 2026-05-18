"""synth.py — deterministic synthetic data fixtures.

Used by tests and the smoke runner. Produces:
- OHLCV bars with realistic stylized facts (vol clustering, fat tails)
- HYDRA4_resolved_signals.csv-shaped CSVs
- HYDRA4_TBARS_*.parquet-shaped tick-bar dataframes
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd


def synth_ohlcv_bars(
    n: int,
    *,
    seed: int = 0,
    drift: float = 0.00005,
    base_vol: float = 0.001,
    vol_clustering_alpha: float = 0.05,
    fat_tail_df: float = 8.0,
    start_price: float = 100.0,
) -> pd.DataFrame:
    """OHLCV with GARCH-flavoured vol clustering + Student-t fat tails."""
    rng = np.random.default_rng(seed)
    sigma = np.full(n, base_vol)
    shocks = rng.standard_t(df=fat_tail_df, size=n) / np.sqrt(fat_tail_df / (fat_tail_df - 2))
    rets = np.empty(n)
    for i in range(n):
        if i == 0:
            rets[i] = drift + sigma[i] * shocks[i]
        else:
            sigma[i] = np.sqrt((1 - vol_clustering_alpha) * base_vol ** 2 +
                               vol_clustering_alpha * rets[i - 1] ** 2)
            rets[i] = drift + sigma[i] * shocks[i]
    close = start_price * np.exp(np.cumsum(rets))
    open_ = np.concatenate([[start_price], close[:-1]])
    intra = np.abs(rng.normal(0, base_vol * 0.5, n))
    high = np.maximum(open_, close) * (1 + intra)
    low  = np.minimum(open_, close) * (1 - intra)
    tick_volume = rng.integers(20, 200, size=n).astype(float)
    atr = pd.Series(close).pct_change().abs().rolling(14).mean().fillna(base_vol).to_numpy() * close
    return pd.DataFrame({
        "open": open_, "high": high, "low": low, "close": close,
        "tick_volume": tick_volume, "atr14": atr,
    })


def synth_resolved_signals_csv(
    bars: pd.DataFrame,
    out_path: Path,
    *,
    every_n: int = 20,
    symbol: str = "EURUSD",
    confidence: float = 0.62,
    rr: float = 2.0,
    sl_atr_mult: float = 1.0,
    tp_atr_mult: float = 2.0,
    side_rule: str = "alternate",   # 'alternate' | 'long' | 'random'
    seed: int = 0,
) -> Path:
    """Emit a CSV in HYDRA4_resolved_signals.csv shape from a bar series."""
    rng = np.random.default_rng(seed)
    rows = []
    for i, n in enumerate(range(50, len(bars) - 50, every_n)):
        c = float(bars.iloc[n]["close"])
        a = float(bars.iloc[n]["atr14"])
        if side_rule == "alternate":
            side = 1 if i % 2 == 0 else -1
        elif side_rule == "long":
            side = 1
        else:
            side = int(rng.choice([-1, 1]))
        if side > 0:
            sl, tp = c - sl_atr_mult * a, c + tp_atr_mult * a
        else:
            sl, tp = c + sl_atr_mult * a, c - tp_atr_mult * a
        rows.append({
            "bar_idx": n, "symbol": symbol, "side": side,
            "confidence": confidence, "rr": rr, "sl_price": sl, "tp_price": tp,
        })
    df = pd.DataFrame(rows)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    return out_path


def synth_tick_bars(
    n_ticks: int,
    *,
    seed: int = 0,
    bar_volume: float = 100.0,
    base_price: float = 1.10,
    base_vol: float = 1e-4,
) -> pd.DataFrame:
    """Approximate the HYDRA4_TBARS_* shape: each row is a volume bar."""
    rng = np.random.default_rng(seed)
    n_bars = max(10, n_ticks // int(bar_volume))
    rets = rng.normal(0, base_vol, size=n_bars)
    close = base_price * np.exp(np.cumsum(rets))
    open_ = np.concatenate([[base_price], close[:-1]])
    intra = np.abs(rng.normal(0, base_vol * 0.5, n_bars))
    high = np.maximum(open_, close) * (1 + intra)
    low  = np.minimum(open_, close) * (1 - intra)
    return pd.DataFrame({
        "open": open_, "high": high, "low": low, "close": close,
        "volume": np.full(n_bars, bar_volume),
        "n_ticks": rng.integers(20, 300, size=n_bars),
        "duration_s": rng.integers(1, 600, size=n_bars),
    })
