"""kalman_residual.py — 1D Kalman filter on HMM posterior magnitudes.

Tracks the smoothed level of the dominant HMM state probability. Large
residuals (|observed - predicted| > k * sigma) indicate regime instability
and trigger DRM = REDUCED in the rule engine.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import math

import numpy as np


@dataclass
class KalmanResidual:
    severity:    str        # 'ok' / 'warning' / 'unstable'
    residual:    float
    sigma:       float
    z_score:     float


@dataclass
class HMMPosteriorKalman:
    """1D Kalman filter on a posterior probability series."""
    process_var:    float = 1e-4
    obs_var:        float = 5e-3
    warn_z:         float = 2.0
    unstable_z:     float = 3.0

    state_mean:     Optional[float] = None
    state_var:      float = 1.0

    def update(self, observed: float) -> KalmanResidual:
        observed = float(observed)
        if self.state_mean is None:
            self.state_mean = observed
            return KalmanResidual("ok", 0.0, math.sqrt(self.obs_var), 0.0)

        # Predict
        x_pred = self.state_mean
        p_pred = self.state_var + self.process_var

        # Innovation
        y = observed - x_pred
        s = p_pred + self.obs_var
        sigma = math.sqrt(s) if s > 0 else float("nan")
        z = y / sigma if sigma > 0 else float("nan")

        # Update
        k_gain = p_pred / s
        self.state_mean = x_pred + k_gain * y
        self.state_var = (1.0 - k_gain) * p_pred

        if abs(z) >= self.unstable_z:
            sev = "unstable"
        elif abs(z) >= self.warn_z:
            sev = "warning"
        else:
            sev = "ok"
        return KalmanResidual(sev, float(y), float(sigma), float(z))
