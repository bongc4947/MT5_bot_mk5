"""triple_barrier.py — Lopez de Prado triple-barrier label generator.

For each candidate entry bar, scan forward up to `time_barrier_bars` and
record which of {upper_TP, lower_SL, time_barrier} hits first.

Outputs labels for the modify-net head (Phase 2):
    dynamic_TP_mult   = realized_MFE / ATR(entry)            (capped)
    dynamic_SL_mult   = realized_MAE / ATR(entry)
    time_to_event     = bars_until_first_barrier
    barrier_type      = 'tp' / 'sl' / 'time'
    realized_R        = (exit - entry) * side / sl_distance  (R-multiples)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator

import numpy as np
import pandas as pd


@dataclass
class BarrierConfig:
    upper_tp_mult:        float = 2.0    # × ATR
    lower_sl_mult:        float = 1.0    # × ATR
    time_barrier_bars:    int   = 96
    atr_col:              str   = "atr14"
    cap_mfe_mae_mult:     float = 5.0    # cap MFE/MAE labels at this × ATR


@dataclass
class TripleBarrierLabel:
    entry_idx:        int
    side:             int
    barrier_type:     str               # 'tp' / 'sl' / 'time'
    time_to_event:    int               # bars until exit
    realized_R:       float             # exit_pnl in R-multiples
    dynamic_TP_mult:  float
    dynamic_SL_mult:  float
    exit_idx:         int


def triple_barrier_labels(
    bars: pd.DataFrame,
    *,
    entry_indices: np.ndarray,
    sides: np.ndarray,
    config: BarrierConfig = BarrierConfig(),
) -> list[TripleBarrierLabel]:
    """Compute triple-barrier outcomes for candidate entries.

    `bars` must contain: open, high, low, close, and config.atr_col.
    `entry_indices` and `sides` are aligned arrays.
    """
    needed = {"open", "high", "low", "close", config.atr_col}
    if not needed.issubset(bars.columns):
        raise ValueError(f"bars missing columns: {needed - set(bars.columns)}")
    n = len(bars)
    out: list[TripleBarrierLabel] = []

    high = bars["high"].to_numpy(dtype=np.float64)
    low  = bars["low"].to_numpy(dtype=np.float64)
    close = bars["close"].to_numpy(dtype=np.float64)
    atr  = bars[config.atr_col].to_numpy(dtype=np.float64)

    for i, side in zip(entry_indices, sides):
        i = int(i); side = int(side)
        if i < 0 or i >= n - 1:
            continue
        a = atr[i]
        if a <= 0:
            continue
        entry = close[i]
        if side > 0:
            tp_px = entry + config.upper_tp_mult * a
            sl_px = entry - config.lower_sl_mult * a
        else:
            tp_px = entry - config.upper_tp_mult * a
            sl_px = entry + config.lower_sl_mult * a

        upper = max(tp_px, sl_px) if side < 0 else tp_px
        lower = min(tp_px, sl_px) if side < 0 else sl_px
        time_end = min(n - 1, i + config.time_barrier_bars)

        # Walk forward
        barrier = "time"
        exit_i = time_end
        exit_px = close[time_end]
        max_mfe = 0.0   # in price units
        max_mae = 0.0   # in price units (positive value = adverse excursion magnitude)
        for j in range(i + 1, time_end + 1):
            if side > 0:
                mfe_j = high[j] - entry
                mae_j = entry - low[j]
            else:
                mfe_j = entry - low[j]
                mae_j = high[j] - entry
            if mfe_j > max_mfe:
                max_mfe = mfe_j
            if mae_j > max_mae:
                max_mae = mae_j
            # Check barriers (high/low touch)
            if side > 0:
                if low[j] <= sl_px:
                    barrier = "sl"; exit_i = j; exit_px = sl_px; break
                if high[j] >= tp_px:
                    barrier = "tp"; exit_i = j; exit_px = tp_px; break
            else:
                if high[j] >= sl_px:
                    barrier = "sl"; exit_i = j; exit_px = sl_px; break
                if low[j] <= tp_px:
                    barrier = "tp"; exit_i = j; exit_px = tp_px; break

        sl_distance = abs(entry - sl_px)
        if sl_distance <= 0:
            continue
        realized_R = float((exit_px - entry) * side / sl_distance)
        dyn_tp = float(min(max_mfe / a, config.cap_mfe_mae_mult))
        dyn_sl = float(min(max_mae / a, config.cap_mfe_mae_mult))

        out.append(TripleBarrierLabel(
            entry_idx=i, side=side, barrier_type=barrier,
            time_to_event=exit_i - i, realized_R=realized_R,
            dynamic_TP_mult=dyn_tp, dynamic_SL_mult=dyn_sl,
            exit_idx=exit_i,
        ))
    return out
