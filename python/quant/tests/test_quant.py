"""Tests for kalman_residual, vpin_proxy, drm_coupling."""

from __future__ import annotations

import numpy as np
import pytest

from quant.kalman_residual import HMMPosteriorKalman
from quant.vpin_proxy import VPINProxy
from quant.drm_coupling import decide_drm_mode
from self_update.drift import DriftSignal, DriftSeverity


def test_kalman_residual_flags_outlier():
    k = HMMPosteriorKalman(process_var=1e-4, obs_var=1e-3, warn_z=2.0, unstable_z=3.0)
    # Stationary observations near 0.5
    for _ in range(50):
        k.update(0.5 + np.random.normal(0, 0.01))
    # Sudden jump to 0.95 should be flagged
    res = k.update(0.95)
    assert res.severity in ("warning", "unstable")


def test_vpin_proxy_emits_value_after_warmup():
    v = VPINProxy(bucket_size=100.0, sigma_window=20)
    # Feed enough bars
    rng = np.random.default_rng(0)
    last = None
    price = 100.0
    for _ in range(500):
        price += rng.normal(0, 0.05)
        last = v.update(close=price, tick_volume=10.0)
    assert last is not None and not np.isnan(last)
    assert 0.0 <= last <= 1.0


def test_drm_default_when_quiet():
    state = decide_drm_mode(vol_state=0.1)
    assert state.mode == "FULL"


def test_drm_defensive_under_drift():
    drift = DriftSignal(DriftSeverity.DRIFT, 5.0, "DDM")
    state = decide_drm_mode(vol_state=0.1, drift_signal=drift)
    assert state.mode == "DEFENSIVE"


def test_drm_priority_chooses_most_conservative():
    """Drift+DRIFT (priority 30) should beat vol_high (priority 10)."""
    drift = DriftSignal(DriftSeverity.DRIFT, 5.0, "DDM")
    state = decide_drm_mode(vol_state=0.4, drift_signal=drift)
    assert state.mode == "DEFENSIVE"


def test_drm_opportunity_only_with_consensus():
    state = decide_drm_mode(vol_state=0.1, consensus_strength=0.9)
    assert state.mode == "FULL_OPP"
