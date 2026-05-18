"""Tests for risk_aware_sizer (Phase 1)."""

from __future__ import annotations

import pytest

from sizing.risk_aware_sizer import RiskAwareSizer


def test_no_edge_returns_zero():
    # p=0.30, rr=1.0 → raw_kelly = (0.30 - 0.70)/1.0 = -0.40 → no edge
    sz = RiskAwareSizer()
    d = sz.decide(model_p=0.30, rr=1.0, equity=10_000, sl_distance=10.0)
    assert d.final_lot == 0.0
    assert d.binding_step == "no_edge"


def test_positive_edge_sizes_above_zero():
    sz = RiskAwareSizer()
    d = sz.decide(model_p=0.65, rr=2.0, equity=10_000, sl_distance=10.0,
                  vol_std_estimate=0.005)
    assert d.final_lot > 0
    assert 0 < d.final_fraction <= sz.max_fraction


def test_drawdown_taper_reduces_size():
    # Use max_fraction=0.5 so the DD taper, not the cap, is binding.
    sz = RiskAwareSizer(max_fraction=0.5)
    d_no_dd = sz.decide(model_p=0.65, rr=2.0, equity=10_000, sl_distance=10.0,
                        current_dd=0.0, max_dd_target=0.10,
                        vol_std_estimate=0.001)
    d_dd = sz.decide(model_p=0.65, rr=2.0, equity=10_000, sl_distance=10.0,
                     current_dd=0.05, max_dd_target=0.10,
                     vol_std_estimate=0.001)
    assert d_dd.final_lot < d_no_dd.final_lot


def test_dd_at_max_kills_size():
    sz = RiskAwareSizer()
    d = sz.decide(model_p=0.65, rr=2.0, equity=10_000, sl_distance=10.0,
                  current_dd=0.10, max_dd_target=0.10)
    assert d.final_lot == 0.0


def test_drm_modes_scale_correctly():
    sz = RiskAwareSizer(max_fraction=0.5)
    full = sz.decide(model_p=0.65, rr=2.0, equity=10_000, sl_distance=10.0,
                     drm_mode="FULL", vol_std_estimate=0.001).final_lot
    defe = sz.decide(model_p=0.65, rr=2.0, equity=10_000, sl_distance=10.0,
                     drm_mode="DEFENSIVE", vol_std_estimate=0.001).final_lot
    assert defe < full


def test_max_fraction_cap_enforced():
    sz = RiskAwareSizer(max_fraction=0.01)
    d = sz.decide(model_p=0.99, rr=10.0, equity=100_000, sl_distance=1.0,
                  vol_std_estimate=0.0001)
    assert d.final_fraction <= 0.01 + 1e-9


def test_corr_heat_penalty():
    sz = RiskAwareSizer(max_fraction=0.5)
    d_no_corr = sz.decide(model_p=0.65, rr=2.0, equity=10_000, sl_distance=10.0,
                          portfolio_corr_sum=0.0, vol_std_estimate=0.001)
    d_high_corr = sz.decide(model_p=0.65, rr=2.0, equity=10_000, sl_distance=10.0,
                            portfolio_corr_sum=2.0, vol_std_estimate=0.001)
    assert d_high_corr.final_lot < d_no_corr.final_lot
