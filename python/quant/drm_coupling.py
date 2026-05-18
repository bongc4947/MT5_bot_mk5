"""drm_coupling.py — rule engine that maps state signals to a DRM mode.

Inputs (all optional with sensible defaults):
    vol_state           0..1 normalized volatility
    drift_signal        DriftSignal | None — from self_update.drift
    regime_residual     KalmanResidual | None — from quant.kalman_residual
    vpin_proxy          0..1 latest VPIN scalar
    vpin_p95            trailing 95th percentile of VPIN
    open_dd_pct         current account drawdown as fraction (0..1)
    n_suspended_agents  count of throttled/suspended agents
    consensus_strength  0..1 from SIE (defaults 0.5)

Output:
    DRMState(mode, max_risk_pct, max_concurrent, reasons)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from self_update.drift import DriftSeverity, DriftSignal
from quant.kalman_residual import KalmanResidual


@dataclass
class DRMRule:
    name:          str
    mode:          str
    max_risk_pct:  float
    max_concurrent: int
    priority:      int          # higher wins ties (more conservative wins)


DEFAULT_RULES = [
    DRMRule("default",     "FULL",      0.010, 6, priority=0),
    DRMRule("vol_high",    "REDUCED",   0.007, 4, priority=10),
    DRMRule("vol_extreme", "DEFENSIVE", 0.003, 2, priority=20),
    DRMRule("drift_warn",  "REDUCED",   0.007, 4, priority=15),
    DRMRule("drift_drift", "DEFENSIVE", 0.003, 2, priority=30),
    DRMRule("regime_unstable", "REDUCED", 0.006, 3, priority=18),
    DRMRule("vpin_spike",  "DEFENSIVE", 0.003, 2, priority=25),
    DRMRule("dd_severe",   "DEFENSIVE", 0.003, 2, priority=28),
    DRMRule("dd_moderate", "REDUCED",   0.006, 4, priority=12),
    DRMRule("opportunity", "FULL_OPP",  0.012, 8, priority=5),
]


@dataclass
class DRMState:
    mode:           str
    max_risk_pct:   float
    max_concurrent: int
    reasons:        list = field(default_factory=list)


def decide_drm_mode(
    *,
    vol_state:          float = 0.0,
    drift_signal:       Optional[DriftSignal] = None,
    regime_residual:    Optional[KalmanResidual] = None,
    vpin_proxy:         Optional[float] = None,
    vpin_p95:           Optional[float] = None,
    open_dd_pct:        float = 0.0,
    n_suspended_agents: int = 0,
    consensus_strength: float = 0.5,
    rules:              list = None,
) -> DRMState:
    rules = rules or DEFAULT_RULES
    fired: list[DRMRule] = []

    if vol_state >= 0.67:
        fired.append(_find(rules, "vol_extreme"))
    elif vol_state >= 0.33:
        fired.append(_find(rules, "vol_high"))

    if drift_signal:
        if drift_signal.severity == DriftSeverity.DRIFT:
            fired.append(_find(rules, "drift_drift"))
        elif drift_signal.severity == DriftSeverity.WARNING:
            fired.append(_find(rules, "drift_warn"))

    if regime_residual and regime_residual.severity == "unstable":
        fired.append(_find(rules, "regime_unstable"))

    if vpin_proxy is not None and vpin_p95 is not None:
        if vpin_proxy >= vpin_p95:
            fired.append(_find(rules, "vpin_spike"))

    if open_dd_pct >= 0.05:
        fired.append(_find(rules, "dd_severe"))
    elif open_dd_pct >= 0.03 or n_suspended_agents >= 2:
        fired.append(_find(rules, "dd_moderate"))

    # Opportunity mode requires no negative signals AND high consensus AND low vol
    if (not fired and vol_state < 0.33 and consensus_strength > 0.70):
        fired.append(_find(rules, "opportunity"))

    if not fired:
        winner = _find(rules, "default")
    else:
        # Highest-priority rule wins (most conservative)
        winner = max([r for r in fired if r], key=lambda r: r.priority)

    reasons = [r.name for r in fired if r] or ["default"]
    return DRMState(
        mode=winner.mode,
        max_risk_pct=winner.max_risk_pct,
        max_concurrent=winner.max_concurrent,
        reasons=reasons,
    )


def _find(rules: list, name: str) -> Optional[DRMRule]:
    for r in rules:
        if r.name == name:
            return r
    return None
