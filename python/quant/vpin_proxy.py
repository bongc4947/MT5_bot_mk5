"""vpin_proxy.py — cheap tick-volume-based VPIN approximation (no L2 needed).

Standard VPIN bucketizes by *volume* (each bucket has equal traded volume) and
estimates buy/sell imbalance per bucket via the Bulk-Volume Classification (BVC)
rule of Easley-Lopez de Prado-O'Hara. We approximate that with tick-count
buckets and a Gaussian-CDF BVC.

This is what fits in Proposal B's no-new-data constraint: it consumes only
the existing tick buffer (or M1 OHLCV) and outputs a single 0..1 scalar per
symbol per minute. Spikes above the trailing 95th percentile signal toxic
flow → DRM = DEFENSIVE.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import math

import numpy as np
from scipy import stats


@dataclass
class VPINProxy:
    """Streaming VPIN proxy.

    Feed minute-bar (or aggregated tick) records via `update`. After
    `bucket_size` units of volume have accumulated, a bucket is closed
    and a new VPIN value is emitted.
    """
    bucket_size:        float = 50_000.0     # tick-volume units per bucket
    n_window:           int   = 50           # buckets used for VPIN smoothing
    sigma_window:       int   = 200          # bars for return-vol estimate (BVC)

    _vol_in_bucket:     float = 0.0
    _buy_in_bucket:     float = 0.0
    _sell_in_bucket:    float = 0.0
    _bucket_buy_frac:   list  = field(default_factory=list)
    _ret_buf:           list  = field(default_factory=list)
    _last_close:        float = float("nan")

    def update(self, *, close: float, tick_volume: float) -> float:
        """Returns the latest VPIN scalar in [0, 1]; nan until enough data."""
        if math.isnan(self._last_close):
            self._last_close = float(close)
            return float("nan")

        ret = float(close) - self._last_close
        self._last_close = float(close)
        self._ret_buf.append(ret)
        if len(self._ret_buf) > self.sigma_window:
            self._ret_buf.pop(0)
        if len(self._ret_buf) < 2:
            return float("nan")

        sigma = float(np.std(self._ret_buf, ddof=1))
        if sigma <= 1e-12:
            buy_frac = 0.5
        else:
            # BVC rule: buy_frac = Φ(ret / σ)
            buy_frac = float(stats.norm.cdf(ret / sigma))

        v = float(tick_volume)
        self._vol_in_bucket += v
        self._buy_in_bucket  += v * buy_frac
        self._sell_in_bucket += v * (1.0 - buy_frac)

        while self._vol_in_bucket >= self.bucket_size:
            # Emit a bucket; carry forward the excess proportionally
            scale = self.bucket_size / self._vol_in_bucket
            buy = self._buy_in_bucket * scale
            sell = self._sell_in_bucket * scale
            imb = abs(buy - sell) / self.bucket_size
            self._bucket_buy_frac.append(imb)
            if len(self._bucket_buy_frac) > self.n_window:
                self._bucket_buy_frac.pop(0)
            # Carry residual
            self._vol_in_bucket -= self.bucket_size
            self._buy_in_bucket  -= buy
            self._sell_in_bucket -= sell

        if len(self._bucket_buy_frac) < 1:
            return float("nan")
        return float(np.mean(self._bucket_buy_frac))
