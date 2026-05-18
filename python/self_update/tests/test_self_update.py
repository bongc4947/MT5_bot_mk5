"""Tests for drift detection, shadow runner, promotion gate, reservoir, EWC."""

from __future__ import annotations

import numpy as np
import pytest

from self_update.drift import (
    DDMDetector, PageHinkleyDetector, KLDriftDetector, DriftSeverity,
)
from self_update.shadow_runner import ShadowRunner
from self_update.promotion_gate import PromotionGate
from self_update.reservoir import ReservoirSampler, RegimeBucketReservoir
from self_update.ewc import EWCPenalty


# ---- DDM --------------------------------------------------------------------

def test_ddm_detects_distribution_shift():
    rng = np.random.default_rng(0)
    d = DDMDetector(min_n=30, warn_k=2.0, drift_k=3.0)
    # Phase 1: stationary 10% error rate for 200 obs — DRIFT must not fire
    drift_phase1 = False
    for _ in range(200):
        sig = d.update(int(rng.random() < 0.10))
        if sig.severity == DriftSeverity.DRIFT:
            drift_phase1 = True
    assert not drift_phase1, "DRIFT must not fire under stationary 10% errors"

    # Phase 2: 50% error rate — must fire DRIFT
    for _ in range(400):
        sig = d.update(int(rng.random() < 0.50))
        if sig.severity == DriftSeverity.DRIFT:
            return  # success
    pytest.fail("DDM did not fire under 5x error-rate increase")


# ---- Page-Hinkley -----------------------------------------------------------

def test_page_hinkley_detects_mean_drift():
    ph = PageHinkleyDetector(delta=0.01, threshold=20.0)
    # Stationary 0
    for _ in range(200):
        ph.update(0.0)
    # Drift to mean = 1
    for _ in range(200):
        sig = ph.update(1.0)
        if sig.severity == DriftSeverity.DRIFT:
            return
    pytest.fail("Page-Hinkley did not detect drift")


# ---- KL ---------------------------------------------------------------------

def test_kl_detects_distribution_shift():
    rng = np.random.default_rng(0)
    kl = KLDriftDetector(window_size=400, cur_size=100, drift_thr=0.15, warn_thr=0.05)
    # Build reference window with predictions ~ uniform(0.3, 0.7)
    for _ in range(400):
        kl.update(float(rng.uniform(0.3, 0.7)))
    # Then current window with predictions ~ uniform(0.7, 1.0) — clear shift
    last = None
    for _ in range(100):
        last = kl.update(float(rng.uniform(0.7, 1.0)))
    assert last is not None and last.severity in (DriftSeverity.WARNING, DriftSeverity.DRIFT)


# ---- Shadow runner + promotion gate ----------------------------------------

def test_shadow_runner_records_and_snapshots():
    sr = ShadowRunner(symbol="X", agent="A", version="1")
    rng = np.random.default_rng(0)
    for _ in range(50):
        out = int(rng.random() < 0.55)
        sr.record(predicted_p=0.6, realized_pnl=(0.5 if out else -1.0), realized_outcome=out)
    snap = sr.snapshot()
    assert snap.n_trades == 50
    assert snap.pnl_series.size == 50


def test_promotion_gate_rejects_insufficient_trades():
    sr_a = ShadowRunner("X", "A", "v1")
    sr_b = ShadowRunner("X", "A", "v2")
    for _ in range(50):
        sr_a.record(predicted_p=0.5, realized_pnl=0.0, realized_outcome=1)
        sr_b.record(predicted_p=0.5, realized_pnl=0.0, realized_outcome=1)
    decision = PromotionGate(min_trades=200).decide(sr_a.snapshot(), sr_b.snapshot())
    assert not decision.promote
    assert decision.reason == "insufficient_trades"


def test_promotion_gate_promotes_clearly_better_challenger():
    sr_champ = ShadowRunner("X", "A", "v1")
    sr_chal  = ShadowRunner("X", "A", "v2")
    rng = np.random.default_rng(42)
    # Champion's predictions wander (poor calibration → high loss variance);
    # challenger's predictions track outcomes more closely (lower loss).
    for _ in range(300):
        out_c = int(rng.random() < 0.50)
        # Champion is noisy and miscalibrated
        p_c = float(np.clip(rng.normal(0.5, 0.15), 0.05, 0.95))
        sr_champ.record(predicted_p=p_c, realized_pnl=(1.0 if out_c else -1.0),
                        realized_outcome=out_c)

        out_x = int(rng.random() < 0.75)
        # Challenger's prediction is biased toward correct outcome with noise
        p_x = float(np.clip(rng.normal(0.7 if out_x else 0.3, 0.10), 0.05, 0.95))
        sr_chal.record(predicted_p=p_x, realized_pnl=(1.5 if out_x else -0.5),
                       realized_outcome=out_x)
    decision = PromotionGate(min_trades=200, sharpe_delta=0.02).decide(
        sr_champ.snapshot(), sr_chal.snapshot())
    assert decision.promote, f"expected promotion, got: {decision}"


# ---- Reservoir --------------------------------------------------------------

def test_reservoir_sampler_size_bounded():
    r = ReservoirSampler(capacity=100)
    for i in range(10_000):
        r.add(i)
    assert len(r) == 100
    assert all(0 <= x < 10_000 for x in r.get())


def test_regime_bucket_reservoir_quotas():
    r = RegimeBucketReservoir(quotas={"normal": 50, "crisis": 20})
    for i in range(1_000):
        r.add("normal", i)
    for i in range(50):
        r.add("crisis", i)
    sizes = r.bucket_sizes()
    assert sizes["normal"] == 50
    assert sizes["crisis"] == 20


# ---- EWC --------------------------------------------------------------------

def test_ewc_penalty_zero_at_prior():
    prior = {"w": np.array([1.0, 2.0, 3.0])}
    fisher = {"w": np.array([0.5, 0.5, 0.5])}
    p = EWCPenalty(prior_params=prior, fisher=fisher, lambda_=1.0)
    assert p.compute({"w": np.array([1.0, 2.0, 3.0])}) == 0.0


def test_ewc_penalty_increases_with_distance():
    prior = {"w": np.array([1.0, 2.0, 3.0])}
    fisher = {"w": np.array([0.5, 0.5, 0.5])}
    p = EWCPenalty(prior_params=prior, fisher=fisher, lambda_=1.0)
    near = p.compute({"w": np.array([1.1, 2.1, 3.1])})
    far  = p.compute({"w": np.array([2.0, 3.0, 4.0])})
    assert far > near > 0
