"""optimal_k.py — closed-form Leung-style trailing-stop coefficient label.

For each historical trade with known MFE path, compute the trailing-stop
coefficient k* that would have maximised realized PnL had the trailing rule
been:
    exit when price retraces from running-max by k* × ATR

We label `trail_k` per-trade as k*, capped to a sensible range. The modify-net
head learns to predict this from features.
"""

from __future__ import annotations

import numpy as np


def optimal_trailing_k(
    *,
    entry_price: float,
    side: int,
    forward_highs: np.ndarray,
    forward_lows: np.ndarray,
    forward_closes: np.ndarray,
    atr_at_entry: float,
    candidate_ks: np.ndarray | None = None,
    min_profit_atr: float = 0.5,
) -> tuple[float, float]:
    """Returns (best_k, realized_pnl_at_best_k) in price units.

    Args:
        forward_highs/lows/closes: price path AFTER entry (length T)
        atr_at_entry:              ATR(14) at entry bar
        candidate_ks:              grid of k values to evaluate; default = np.linspace(0.5, 5, 19)
        min_profit_atr:            ratchet only activates after this much MFE
    """
    if atr_at_entry <= 0 or forward_closes.size == 0:
        return 2.0, 0.0
    if candidate_ks is None:
        candidate_ks = np.linspace(0.5, 5.0, 19)

    best_k = float(candidate_ks[0])
    best_pnl = float("-inf")
    for k in candidate_ks:
        pnl = _simulate_trail(entry_price, side, forward_highs, forward_lows,
                              forward_closes, atr_at_entry, float(k), min_profit_atr)
        if pnl > best_pnl:
            best_pnl = pnl
            best_k = float(k)
    return best_k, float(best_pnl)


def _simulate_trail(entry: float, side: int, hi: np.ndarray, lo: np.ndarray,
                    close: np.ndarray, atr: float, k: float, min_profit_atr: float) -> float:
    ratchet_mfe = 0.0
    trail_dist = k * atr
    min_profit = min_profit_atr * atr
    for t in range(close.size):
        if side > 0:
            mfe = hi[t] - entry
            ratchet_mfe = max(ratchet_mfe, mfe)
            if ratchet_mfe >= min_profit:
                trail_floor = entry + ratchet_mfe - trail_dist
                if close[t] <= trail_floor:
                    return float(close[t] - entry) * side
        else:
            mfe = entry - lo[t]
            ratchet_mfe = max(ratchet_mfe, mfe)
            if ratchet_mfe >= min_profit:
                trail_ceiling = entry - ratchet_mfe + trail_dist
                if close[t] >= trail_ceiling:
                    return float(close[t] - entry) * side
    # Never trailed — exit at last close
    return float(close[-1] - entry) * side
