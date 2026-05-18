"""shadow_runner.py — record candidate model predictions alongside live model.

Used by the champion/challenger framework. The challenger does NOT execute trades;
it only logs predictions and per-trade hypothetical outcomes. After K trades,
PromotionGate decides whether to swap.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class ShadowSnapshot:
    n_trades:           int
    sharpe:             float
    pnl_series:         np.ndarray            # per-trade (signed return)
    loss_series:        np.ndarray            # per-trade (squared error vs realized)
    pred_series:        np.ndarray            # per-trade (predicted probability)
    realized_outcomes:  np.ndarray            # per-trade (0/1)


@dataclass
class ShadowRunner:
    """One instance per (symbol, agent, candidate_version)."""
    symbol:           str
    agent:            str
    version:          str
    max_history:      int = 500

    _pnls:            list[float] = field(default_factory=list)
    _losses:          list[float] = field(default_factory=list)
    _preds:           list[float] = field(default_factory=list)
    _outcomes:        list[int]   = field(default_factory=list)

    def record(self, *, predicted_p: float, realized_pnl: float, realized_outcome: int) -> None:
        self._pnls.append(float(realized_pnl))
        self._preds.append(float(predicted_p))
        self._outcomes.append(int(bool(realized_outcome)))
        # Loss = squared error of probability prediction vs binary outcome
        self._losses.append((float(predicted_p) - float(bool(realized_outcome))) ** 2)
        if len(self._pnls) > self.max_history:
            self._pnls.pop(0); self._losses.pop(0)
            self._preds.pop(0); self._outcomes.pop(0)

    def snapshot(self) -> ShadowSnapshot:
        pnls = np.array(self._pnls, dtype=np.float64)
        losses = np.array(self._losses, dtype=np.float64)
        preds = np.array(self._preds, dtype=np.float64)
        outs = np.array(self._outcomes, dtype=np.int64)
        sharpe = _sharpe_per_trade(pnls)
        return ShadowSnapshot(
            n_trades=len(pnls),
            sharpe=sharpe,
            pnl_series=pnls,
            loss_series=losses,
            pred_series=preds,
            realized_outcomes=outs,
        )

    def reset(self) -> None:
        self._pnls.clear(); self._losses.clear()
        self._preds.clear(); self._outcomes.clear()


def _sharpe_per_trade(pnls: np.ndarray) -> float:
    if pnls.size < 2:
        return float("nan")
    sd = pnls.std(ddof=1)
    if sd <= 1e-12:
        return float("nan")
    return float(pnls.mean() / sd)
