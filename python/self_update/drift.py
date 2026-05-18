"""drift.py — three independent drift signals on the live trade stream.

- DDMDetector          monitors error rate; warning at +2σ, drift at +3σ
- PageHinkleyDetector  cumulative-mean test for gradual mean shifts
- KLDriftDetector      KL divergence between sliding windows of predicted probabilities

All detectors are stateful; call .update(...) per new observation; .signal() returns
the current state. No external dependencies beyond numpy.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

import numpy as np


class DriftSeverity(Enum):
    OK      = "ok"
    WARNING = "warning"
    DRIFT   = "drift"


@dataclass
class DriftSignal:
    severity:   DriftSeverity
    metric:     float
    detector:   str
    timestamp:  Optional[int] = None
    context:    dict = field(default_factory=dict)


# -----------------------------------------------------------------------------

@dataclass
class DDMDetector:
    """Drift Detection Method (Gama et al. 2004)."""
    warn_k:    float = 2.0
    drift_k:   float = 3.0
    min_n:     int   = 30

    n:         int   = 0
    p_min:     float = float("inf")
    s_min:     float = float("inf")
    err_count: int   = 0

    def reset(self) -> None:
        self.n = 0
        self.p_min = float("inf")
        self.s_min = float("inf")
        self.err_count = 0

    def update(self, error: int) -> DriftSignal:
        """`error` is 0 for correct prediction, 1 for incorrect."""
        self.n += 1
        self.err_count += int(bool(error))
        if self.n < self.min_n:
            return DriftSignal(DriftSeverity.OK, float("nan"), "DDM")
        p = self.err_count / self.n
        s = math.sqrt(p * (1.0 - p) / self.n)
        ps = p + s
        if ps < self.p_min + self.s_min:
            self.p_min, self.s_min = p, s

        threshold_warn  = self.p_min + self.warn_k  * self.s_min
        threshold_drift = self.p_min + self.drift_k * self.s_min
        if ps > threshold_drift:
            sig = DriftSignal(DriftSeverity.DRIFT, ps, "DDM",
                              context={"p": p, "s": s, "p_min": self.p_min, "s_min": self.s_min})
            self.reset()
            return sig
        if ps > threshold_warn:
            return DriftSignal(DriftSeverity.WARNING, ps, "DDM",
                               context={"p": p, "s": s})
        return DriftSignal(DriftSeverity.OK, ps, "DDM",
                           context={"p": p, "s": s})


# -----------------------------------------------------------------------------

@dataclass
class PageHinkleyDetector:
    """Page-Hinkley test for gradual mean shifts in a residual stream."""
    delta:    float = 0.005
    threshold: float = 50.0
    alpha:    float = 1.0

    n:        int   = 0
    sum_x:    float = 0.0
    m_t:      float = 0.0
    m_min:    float = 0.0

    def reset(self) -> None:
        self.n = 0
        self.sum_x = 0.0
        self.m_t = 0.0
        self.m_min = 0.0

    def update(self, x: float) -> DriftSignal:
        self.n += 1
        self.sum_x += float(x)
        x_bar = self.sum_x / self.n
        self.m_t += (float(x) - x_bar - self.delta)
        if self.m_t < self.m_min:
            self.m_min = self.m_t
        ph = self.m_t - self.m_min
        if ph > self.threshold:
            sig = DriftSignal(DriftSeverity.DRIFT, ph, "PageHinkley",
                              context={"mean": x_bar})
            self.reset()
            return sig
        if ph > 0.5 * self.threshold:
            return DriftSignal(DriftSeverity.WARNING, ph, "PageHinkley",
                               context={"mean": x_bar})
        return DriftSignal(DriftSeverity.OK, ph, "PageHinkley",
                           context={"mean": x_bar})


# -----------------------------------------------------------------------------

@dataclass
class KLDriftDetector:
    """Sliding-window KL divergence between predicted-probability distributions.

    Maintains two rolling windows:
        ref     — most recent (window_size) predictions used as reference
        cur     — most recent (cur_size) predictions
    KL(cur || ref) computed on shared bins; warning > warn_thr, drift > drift_thr.
    """
    window_size:  int   = 1000
    cur_size:     int   = 200
    n_bins:       int   = 20
    warn_thr:     float = 0.10
    drift_thr:    float = 0.25

    _buf:         list = field(default_factory=list)

    def reset(self) -> None:
        self._buf.clear()

    def update(self, predicted_p: float) -> DriftSignal:
        self._buf.append(float(predicted_p))
        if len(self._buf) > self.window_size + self.cur_size:
            self._buf.pop(0)
        if len(self._buf) < self.window_size + self.cur_size:
            return DriftSignal(DriftSeverity.OK, float("nan"), "KL")
        ref = np.array(self._buf[:self.window_size])
        cur = np.array(self._buf[-self.cur_size:])
        kl = _binned_kl(cur, ref, self.n_bins)
        if kl > self.drift_thr:
            return DriftSignal(DriftSeverity.DRIFT, kl, "KL")
        if kl > self.warn_thr:
            return DriftSignal(DriftSeverity.WARNING, kl, "KL")
        return DriftSignal(DriftSeverity.OK, kl, "KL")


def _binned_kl(p_samples: np.ndarray, q_samples: np.ndarray, n_bins: int) -> float:
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    p_hist, _ = np.histogram(p_samples, bins=edges)
    q_hist, _ = np.histogram(q_samples, bins=edges)
    p = (p_hist + 1) / (p_hist.sum() + n_bins)   # Laplace smoothing
    q = (q_hist + 1) / (q_hist.sum() + n_bins)
    return float(np.sum(p * np.log(p / q)))
