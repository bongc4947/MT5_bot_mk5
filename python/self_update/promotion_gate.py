"""promotion_gate.py — Sharpe-Δ + Diebold-Mariano gate for champion/challenger."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from eval.statistics import diebold_mariano  # noqa: E402

from .shadow_runner import ShadowSnapshot
from .drift import DriftSeverity, DriftSignal


@dataclass
class PromotionDecision:
    promote:      bool
    reason:       str
    sharpe_delta: float
    dm_p_value:   float
    n_compared:   int


@dataclass
class PromotionGate:
    min_trades:        int   = 200
    sharpe_delta:      float = 0.05         # challenger must beat by this much
    dm_p_threshold:    float = 0.05
    block_on_drift:    bool  = True

    def decide(
        self,
        champion: ShadowSnapshot,
        challenger: ShadowSnapshot,
        *,
        champion_drift: DriftSignal | None = None,
        challenger_drift: DriftSignal | None = None,
    ) -> PromotionDecision:
        if challenger.n_trades < self.min_trades:
            return PromotionDecision(False, "insufficient_trades", float("nan"), float("nan"),
                                     min(champion.n_trades, challenger.n_trades))

        n = min(champion.n_trades, challenger.n_trades)
        if n < self.min_trades:
            return PromotionDecision(False, "insufficient_compared", float("nan"), float("nan"), n)

        if self.block_on_drift:
            for sig in (champion_drift, challenger_drift):
                if sig and sig.severity == DriftSeverity.DRIFT:
                    return PromotionDecision(False, "drift_active", float("nan"), float("nan"), n)

        sd = challenger.sharpe - champion.sharpe
        if not (sd >= self.sharpe_delta):
            return PromotionDecision(False, "sharpe_delta_below_threshold", sd, float("nan"), n)

        # DM test: lower loss is better; we want challenger losses < champion losses
        # and significant difference.
        a = champion.loss_series[-n:]
        b = challenger.loss_series[-n:]
        dm_stat, p_val = diebold_mariano(a, b)
        # Need challenger mean loss strictly less than champion AND p < threshold
        if not (b.mean() < a.mean()):
            return PromotionDecision(False, "challenger_higher_loss", sd, p_val, n)
        if not (p_val < self.dm_p_threshold):
            return PromotionDecision(False, "dm_pvalue_above_threshold", sd, p_val, n)

        return PromotionDecision(True, "promoted", sd, p_val, n)
