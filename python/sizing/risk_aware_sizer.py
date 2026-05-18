"""risk_aware_sizer.py — closed-form risk-constrained Kelly chain (Phase 1).

Replaces the existing fixed-fractional + DRM-scaled `PositionSizer.CalcLotDRM`.

Chain (each step is auditable and unit-tested):
    1. raw_kelly       = (p·b - (1-p)) / b
    2. fractional      = 0.25 * raw_kelly                 # Busseti-style
    3. cvar_capped     = min(fractional, k where Gaussian-CVaR_95 ≤ budget)
    4. dd_adjusted     = cvar_capped * max(0, 1 - DD/max_DD_target)
    5. corr_capped     = dd_adjusted * portfolio_heat_factor
    6. drm_scaled      = corr_capped * DRM.mode_multiplier
    7. final_lot       = round_to_step(drm_scaled * equity / sl_distance)
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Literal

DRM_MULT = {
    "DEFENSIVE": 0.30,
    "REDUCED":   0.70,
    "FULL":      1.00,
    "FULL_OPP":  1.20,
}

# Gaussian CVaR_95 multiplier: E[L | L > VaR_95] for standard normal ≈ 2.063
_CVAR95_NORM = 2.0627128340970307


@dataclass
class SizingDecision:
    raw_kelly:       float
    fractional:      float
    cvar_capped:     float
    dd_adjusted:     float
    corr_capped:     float
    drm_scaled:      float
    final_fraction:  float
    final_lot:       float
    binding_step:    str               # which step actually capped the size

    def as_dict(self) -> dict:
        return {k: v for k, v in self.__dict__.items()}


@dataclass
class RiskAwareSizer:
    fractional_kelly:  float = 0.25
    daily_cvar_budget: float = 0.02     # 2% of equity expected loss in 5%-tail
    cvar_horizon_days: float = 1.0
    lot_step:          float = 0.01
    min_lot:           float = 0.01
    max_lot:           float = 100.0
    max_fraction:      float = 0.05     # absolute cap: never risk > 5% of equity per trade

    def size_trade(
        self,
        *,
        model_p:           float,
        rr:                float,
        equity:            float,
        sl_distance:       float,
        drm_mode:          Literal["DEFENSIVE", "REDUCED", "FULL", "FULL_OPP"] = "FULL",
        current_dd:        float = 0.0,
        max_dd_target:     float = 0.10,
        portfolio_corr_sum: float = 0.0,
        vol_std_estimate:  float = 0.01,
    ) -> float:
        """Convenience wrapper. For audit trail use `decide()`."""
        return self.decide(
            model_p=model_p, rr=rr, equity=equity, sl_distance=sl_distance,
            drm_mode=drm_mode, current_dd=current_dd, max_dd_target=max_dd_target,
            portfolio_corr_sum=portfolio_corr_sum, vol_std_estimate=vol_std_estimate,
        ).final_lot

    def decide(
        self,
        *,
        model_p:           float,
        rr:                float,
        equity:            float,
        sl_distance:       float,
        drm_mode:          str = "FULL",
        current_dd:        float = 0.0,
        max_dd_target:     float = 0.10,
        portfolio_corr_sum: float = 0.0,
        vol_std_estimate:  float = 0.01,
    ) -> SizingDecision:
        if equity <= 0 or sl_distance <= 0:
            return SizingDecision(0, 0, 0, 0, 0, 0, 0, 0.0, "guard_zero")

        p = max(0.0, min(1.0, float(model_p)))
        b = max(1e-6, float(rr))
        # Step 1: raw Kelly (negative if edge is negative ⇒ no trade)
        raw = (p * b - (1.0 - p)) / b
        if raw <= 0:
            return SizingDecision(raw, 0, 0, 0, 0, 0, 0, 0.0, "no_edge")

        # Step 2: fractional Kelly
        frac = self.fractional_kelly * raw

        # Step 3: CVaR cap (Gaussian closed-form). Per-trade loss in equity terms is
        # roughly fraction * vol_std (under normality of returns). We require:
        #     fraction * vol_std * CVAR95_NORM * sqrt(horizon) <= budget
        cvar_cap_frac = self.daily_cvar_budget / max(1e-9,
            vol_std_estimate * _CVAR95_NORM * math.sqrt(max(1e-9, self.cvar_horizon_days)))
        cvar_capped = min(frac, cvar_cap_frac)

        # Step 4: drawdown taper (linear)
        dd_factor = max(0.0, 1.0 - (current_dd / max(1e-9, max_dd_target)))
        dd_adjusted = cvar_capped * dd_factor

        # Step 5: portfolio-heat penalty
        heat = 1.0 / (1.0 + max(0.0, portfolio_corr_sum))
        corr_capped = dd_adjusted * heat

        # Step 6: DRM mode multiplier
        drm_scaled = corr_capped * DRM_MULT.get(drm_mode, 1.0)

        # Final absolute cap
        final_fraction = min(drm_scaled, self.max_fraction)

        # Determine binding step for audit
        binding = _binding_step(raw, frac, cvar_capped, dd_adjusted,
                                corr_capped, drm_scaled, final_fraction)

        # Convert to lots: lot_value_per_pip × lot ≈ equity × fraction / sl_distance
        # We treat sl_distance as the dollar risk per 1 lot (caller must pre-convert).
        risk_dollars = equity * final_fraction
        raw_lot = risk_dollars / sl_distance
        final_lot = self._snap_lot(raw_lot)
        return SizingDecision(
            raw_kelly=raw, fractional=frac, cvar_capped=cvar_capped,
            dd_adjusted=dd_adjusted, corr_capped=corr_capped,
            drm_scaled=drm_scaled, final_fraction=final_fraction,
            final_lot=final_lot, binding_step=binding,
        )

    def _snap_lot(self, raw_lot: float) -> float:
        if raw_lot < self.min_lot:
            return 0.0
        snapped = round(raw_lot / self.lot_step) * self.lot_step
        return max(self.min_lot, min(self.max_lot, snapped))


def _binding_step(*values) -> str:
    """Return the name of the step that actually reduced the running fraction.

    Walks the chain forward; the binding step is the first one where the value
    drops vs the previous step. If max_frac is the cap the last step took,
    that wins. Tie-broken in favour of the most-recent reducer.
    """
    names = ["raw_kelly", "fractional", "cvar_cap", "dd_adjust",
             "corr_cap", "drm_scale", "max_frac"]
    binding = "raw_kelly"
    prev = values[0]
    for i in range(1, len(values)):
        v = values[i]
        # A drop of any non-trivial size attributes the bind to this step.
        if v < prev - 1e-12:
            binding = names[i]
        prev = v
    return binding
