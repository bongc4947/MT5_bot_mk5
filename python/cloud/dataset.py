"""dataset.py — turn OHLCV parquet bars into PatchTST training tensors.

Feature channels (8) — all derived from OHLCV, no macro/fundamentals:
    0 log_return        log(close / prev_close)
    1 hl_range          (high - low) / close
    2 body              (close - open) / open
    3 close_zscore      (close - SMA20) / STD20
    4 upper_wick        (high - max(open,close)) / range
    5 lower_wick        (min(open,close) - low) / range
    6 volume_zscore     (tick_volume - SMA20) / STD20
    7 realized_vol      rolling std of log_return (20)

Labels:
    dir    3-class  sign of forward return over `horizon`, flat band = +/-0.33 * fwd-vol
    vol    scalar   realized vol of the next `horizon` bars
    quant  scalar   the forward return itself (quantile head regresses to it)
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

N_CHANNELS = 8


def _channels(df: pd.DataFrame) -> np.ndarray:
    """(N, 8) feature matrix from an OHLCV frame."""
    o = df["open"].to_numpy(np.float64)
    h = df["high"].to_numpy(np.float64)
    l = df["low"].to_numpy(np.float64)
    c = df["close"].to_numpy(np.float64)
    v = (df["tick_volume"].to_numpy(np.float64)
         if "tick_volume" in df.columns else np.ones_like(c))
    n = len(c)

    logret = np.zeros(n)
    logret[1:] = np.log(np.maximum(c[1:], 1e-12) / np.maximum(c[:-1], 1e-12))
    rng = np.maximum(h - l, 1e-12)
    hl_range = rng / np.maximum(c, 1e-12)
    body = (c - o) / np.maximum(o, 1e-12)

    cs = pd.Series(c)
    sma20 = cs.rolling(20, min_periods=1).mean().to_numpy()
    std20 = cs.rolling(20, min_periods=1).std().fillna(1.0).to_numpy()
    close_z = (c - sma20) / np.maximum(std20, 1e-9)

    upper_wick = (h - np.maximum(o, c)) / rng
    lower_wick = (np.minimum(o, c) - l) / rng

    vs = pd.Series(v)
    vsma = vs.rolling(20, min_periods=1).mean().to_numpy()
    vstd = vs.rolling(20, min_periods=1).std().fillna(1.0).to_numpy()
    vol_z = (v - vsma) / np.maximum(vstd, 1e-9)

    rvol = pd.Series(logret).rolling(20, min_periods=1).std().fillna(0.0).to_numpy()

    X = np.stack([logret, hl_range, body, close_z,
                  upper_wick, lower_wick, vol_z, rvol], axis=1)
    return np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def build_training_arrays(
    df: pd.DataFrame,
    *,
    lookback: int = 256,
    horizon: int = 12,
) -> dict:
    """Returns dict of numpy arrays: X (N,L,C), y_dir (N,), y_vol (N,), y_ret (N,)."""
    ch = _channels(df)                          # (T, 8)
    c = df["close"].to_numpy(np.float64)
    T = len(c)
    if T < lookback + horizon + 1:
        raise ValueError(f"need >= {lookback + horizon + 1} bars, got {T}")

    X, y_dir, y_vol, y_ret = [], [], [], []
    for t in range(lookback - 1, T - horizon - 1):
        window = ch[t - lookback + 1: t + 1]                 # (L, 8)
        fwd_ret = float(np.log(max(c[t + horizon], 1e-12) / max(c[t], 1e-12)))
        fwd_logrets = np.log(np.maximum(c[t + 1: t + horizon + 1], 1e-12) /
                             np.maximum(c[t: t + horizon], 1e-12))
        fwd_vol = float(np.std(fwd_logrets)) if len(fwd_logrets) > 1 else 0.0
        band = 0.33 * max(fwd_vol, 1e-9)
        label = 2 if fwd_ret > band else (0 if fwd_ret < -band else 1)
        X.append(window)
        y_dir.append(label)
        y_vol.append(fwd_vol)
        y_ret.append(fwd_ret)

    return {
        "X":     np.asarray(X, dtype=np.float32),
        "y_dir": np.asarray(y_dir, dtype=np.int64),
        "y_vol": np.asarray(y_vol, dtype=np.float32),
        "y_ret": np.asarray(y_ret, dtype=np.float32),
        "lookback": lookback, "horizon": horizon, "n_channels": N_CHANNELS,
    }


def load_bundle(data_dir: Path) -> dict[str, pd.DataFrame]:
    """Find OHLCV parquet bars under data_dir. Accepts mk4 + mk5 naming.

    Returns {symbol: DataFrame}. Empty dict if nothing found (caller may
    fall back to synthetic data).
    """
    data_dir = Path(data_dir)
    out: dict[str, pd.DataFrame] = {}
    if not data_dir.exists():
        return out
    patterns = ["HYDRA5_FEAT_*.parquet", "HYDRA4_FEAT_*.parquet",
                "HYDRA4_TBARS_*.parquet", "*.parquet"]
    seen: set = set()
    for pat in patterns:
        for p in sorted(data_dir.rglob(pat)):
            if p in seen:
                continue
            seen.add(p)
            # symbol = token after FEAT_/TBARS_ or the stem
            stem = p.stem
            sym = stem
            for marker in ("FEAT_", "TBARS_"):
                if marker in stem:
                    sym = stem.split(marker, 1)[1].split("_")[0]
                    break
            try:
                df = pd.read_parquet(p)
            except Exception:
                continue
            if not {"open", "high", "low", "close"}.issubset(df.columns):
                continue
            if sym in out:
                out[sym] = pd.concat([out[sym], df], ignore_index=True)
            else:
                out[sym] = df
    return out
