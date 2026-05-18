"""feature_encoder.py — Python build of the 1000-dim direction feature vector.

Mirror of the existing mk4 MQL5 FeatureEncoder. Produces:
    M5 block        400-dim   (50 features × 8 windows)
    H1 block        150-dim   (30 features × 5 windows)
    H4 block         80-dim   (20 features × 4 windows)
    H8 block         80-dim   (20 features × 4 windows)
    D1 block         80-dim   (20 features × 4 windows)
    Spectral block   60-dim
    Pattern block    50-dim
    StatReg block    60-dim
    XAsset block     20-dim
    Macro block      20-dim   (zeros in mk5 — locked-out per design)

Total = 1000-dim.

This is a *Python parity* layer for the supervisor (which now needs to feed
features to ONNX directly). Numerical exact match to the mk4 MQL5 output is
not the goal here — that requires bit-for-bit replication of the rolling-window
formulas. The function is structured so callers can plug in custom block
builders for any block; defaults compute reasonable summary statistics.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np
import pandas as pd

DIR_FEATURE_DIM = 1000

BLOCK_DIMS = {
    "m5":       400,
    "h1":       150,
    "h4":        80,
    "h8":        80,
    "d1":        80,
    "spectral":  60,
    "pattern":   50,
    "statreg":   60,
    "xasset":    20,
    "macro":     20,
}
assert sum(BLOCK_DIMS.values()) == DIR_FEATURE_DIM


@dataclass
class FeatureEncoder:
    """Default encoder. Per-block builders can be overridden via `block_builders`."""
    block_builders: dict = field(default_factory=dict)

    def encode(
        self,
        bars: dict[str, pd.DataFrame],
        *,
        symbol: str = "",
        cross_assets: Optional[dict[str, pd.DataFrame]] = None,
    ) -> np.ndarray:
        """Build a 1000-dim feature vector. `bars` maps timeframe → recent OHLCV."""
        out = np.zeros(DIR_FEATURE_DIM, dtype=np.float32)
        offset = 0
        for name, dim in BLOCK_DIMS.items():
            builder = self.block_builders.get(name) or _DEFAULT_BUILDERS.get(name)
            block = np.zeros(dim, dtype=np.float32)
            try:
                if builder is not None:
                    raw = builder(bars=bars, symbol=symbol, cross_assets=cross_assets,
                                  dim=dim)
                    if raw is not None:
                        raw = np.asarray(raw, dtype=np.float32).reshape(-1)
                        block[: min(dim, raw.size)] = raw[: min(dim, raw.size)]
            except Exception:
                pass    # leave zeros on failure (matches "graceful degradation")
            out[offset:offset + dim] = block
            offset += dim
        return out


# -----------------------------------------------------------------------------
# Default block builders
# -----------------------------------------------------------------------------

def _build_tf_block(bars: dict, tf: str, dim: int, n_features: int):
    df = bars.get(tf)
    if df is None or len(df) < 8:
        return None
    close = df["close"].to_numpy(dtype=np.float64)
    high = df["high"].to_numpy(dtype=np.float64)
    low  = df["low"].to_numpy(dtype=np.float64)
    open_ = df["open"].to_numpy(dtype=np.float64)
    rets = np.diff(np.log(np.maximum(close, 1e-12)))
    if rets.size < 2:
        return None
    n_windows = max(1, dim // n_features)
    windows = np.linspace(8, max(8, len(close) // 2), n_windows, dtype=int)
    feats: list[float] = []
    for w in windows:
        w = int(min(w, rets.size))
        seg = rets[-w:]
        seg_close = close[-w:]
        seg_hl = (high[-w:] - low[-w:]) / np.maximum(close[-w:], 1e-12)
        feats += _summary_features(seg, seg_close, seg_hl, n_features)
    return feats[:dim]


def _summary_features(rets: np.ndarray, close: np.ndarray, hl: np.ndarray,
                      n_features: int) -> list[float]:
    """Compact summary: mean / std / skew / kurt / momentum / ranges."""
    if rets.size < 2 or close.size < 2:
        return [0.0] * n_features
    mu = float(rets.mean())
    sd = float(rets.std(ddof=1)) if rets.size > 1 else 0.0
    sk = float(_safe_skew(rets))
    kt = float(_safe_kurt(rets))
    mom = float((close[-1] / max(1e-12, close[0])) - 1.0)
    rng = float(close.max() / max(1e-12, close.min()) - 1.0)
    hl_mean = float(hl.mean())
    hl_std  = float(hl.std(ddof=1)) if hl.size > 1 else 0.0
    base = [mu, sd, sk, kt, mom, rng, hl_mean, hl_std]
    if len(base) >= n_features:
        return base[:n_features]
    # pad with quantiles
    qs = np.linspace(0, 1, n_features - len(base) + 2)[1:-1]
    return base + [float(np.quantile(rets, q)) for q in qs]


def _safe_skew(x: np.ndarray) -> float:
    if x.size < 3:
        return 0.0
    s = x.std(ddof=1)
    if s <= 1e-12:
        return 0.0
    return float(np.mean(((x - x.mean()) / s) ** 3))


def _safe_kurt(x: np.ndarray) -> float:
    if x.size < 4:
        return 0.0
    s = x.std(ddof=1)
    if s <= 1e-12:
        return 0.0
    return float(np.mean(((x - x.mean()) / s) ** 4) - 3.0)


def _build_spectral(bars, dim, **_):
    df = bars.get("m5")
    if df is None or len(df) < 32:
        return None
    rets = np.diff(np.log(df["close"].to_numpy(dtype=np.float64) + 1e-12))
    if rets.size < 32:
        return None
    fft_mags = np.abs(np.fft.rfft(rets - rets.mean()))
    return list(fft_mags[:dim])


def _build_pattern(bars, dim, **_):
    df = bars.get("m5")
    if df is None or len(df) < 5:
        return None
    o = df["open"].to_numpy(dtype=np.float64)
    c = df["close"].to_numpy(dtype=np.float64)
    h = df["high"].to_numpy(dtype=np.float64)
    l = df["low"].to_numpy(dtype=np.float64)
    body = np.abs(c - o)
    range_ = np.maximum(h - l, 1e-12)
    upper_wick = h - np.maximum(c, o)
    lower_wick = np.minimum(c, o) - l
    feats = [
        float(np.mean(body / range_)),
        float(np.std(body / range_)),
        float(np.mean(upper_wick / range_)),
        float(np.mean(lower_wick / range_)),
        float((c > o).mean()),
        float((c < o).mean()),
    ]
    feats += [float(np.mean(c[-i:] > o[-i:])) for i in (3, 5, 8, 13, 21) if i <= len(c)]
    return feats[:dim]


def _build_statreg(bars, dim, **_):
    df = bars.get("m5")
    if df is None or len(df) < 16:
        return None
    rets = np.diff(np.log(df["close"].to_numpy(dtype=np.float64) + 1e-12))
    feats = [
        float(rets.mean()), float(rets.std(ddof=1)),
        float(_safe_skew(rets)), float(_safe_kurt(rets)),
        float(np.mean(rets > 0)), float(np.mean(rets < 0)),
        float(np.percentile(rets, 5)), float(np.percentile(rets, 95)),
    ]
    return feats[:dim]


def _build_xasset(bars, cross_assets, dim, **_):
    if not cross_assets:
        return None
    main = bars.get("m5")
    if main is None or len(main) < 16:
        return None
    main_rets = np.diff(np.log(main["close"].to_numpy(dtype=np.float64) + 1e-12))
    feats: list[float] = []
    for sym, df in cross_assets.items():
        if df is None or len(df) < 16:
            continue
        other = np.diff(np.log(df["close"].to_numpy(dtype=np.float64) + 1e-12))
        n = min(main_rets.size, other.size)
        if n < 4:
            continue
        a, b = main_rets[-n:], other[-n:]
        if a.std() < 1e-12 or b.std() < 1e-12:
            corr = 0.0
        else:
            corr = float(np.corrcoef(a, b)[0, 1])
        feats.append(corr)
    return feats[:dim] if feats else None


def _build_macro(*_args, **_kwargs):
    # Locked out by design (G2). Always zero in mk5.
    return None


_DEFAULT_BUILDERS: dict[str, Callable] = {
    "m5": lambda **kw: _build_tf_block(kw["bars"], "m5", kw["dim"], n_features=50),
    "h1": lambda **kw: _build_tf_block(kw["bars"], "h1", kw["dim"], n_features=30),
    "h4": lambda **kw: _build_tf_block(kw["bars"], "h4", kw["dim"], n_features=20),
    "h8": lambda **kw: _build_tf_block(kw["bars"], "h8", kw["dim"], n_features=20),
    "d1": lambda **kw: _build_tf_block(kw["bars"], "d1", kw["dim"], n_features=20),
    "spectral": lambda **kw: _build_spectral(kw["bars"], kw["dim"]),
    "pattern":  lambda **kw: _build_pattern(kw["bars"], kw["dim"]),
    "statreg":  lambda **kw: _build_statreg(kw["bars"], kw["dim"]),
    "xasset":   lambda **kw: _build_xasset(kw["bars"], kw.get("cross_assets"), kw["dim"]),
    "macro":    _build_macro,
}
