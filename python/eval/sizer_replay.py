"""sizer_replay.py — replay historical signals through a candidate sizer + exit policy."""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import pandas as pd

from .slippage import SymbolCostModel
from .simulator import SimResult, Signal, simulate
from .exits import ExitPolicy


def parse_resolved_signals_csv(path: Path) -> list[Signal]:
    """Parse HYDRA4_resolved_signals.csv → list[Signal].

    Expected columns (case-insensitive, missing tolerated):
        bar_idx | timestamp     int or ISO time
        symbol                  str
        side                    +1 / -1 (or 'BUY' / 'SELL')
        conf | confidence       float in [0, 1]
        rr                      float (TP/SL ratio)
        sl_price | sl           float
        tp_price | tp           float
    """
    df = pd.read_csv(path)
    df.columns = [c.lower().strip() for c in df.columns]

    def col(*names):
        for n in names:
            if n in df.columns:
                return n
        return None

    side_col = col("side", "direction")
    conf_col = col("conf", "confidence")
    rr_col   = col("rr", "reward_risk")
    sl_col   = col("sl_price", "sl")
    tp_col   = col("tp_price", "tp")
    sym_col  = col("symbol", "ticker")
    bar_col  = col("bar_idx", "bar_index")

    signals: list[Signal] = []
    for i, row in df.iterrows():
        side_val = row[side_col]
        if isinstance(side_val, str):
            side = 1 if side_val.upper() in ("BUY", "LONG", "+1", "1") else -1
        else:
            side = 1 if float(side_val) > 0 else -1
        signals.append(Signal(
            bar_idx=int(row[bar_col]) if bar_col else int(i),
            symbol=str(row[sym_col]) if sym_col else "UNKNOWN",
            side=side,
            confidence=float(row[conf_col]) if conf_col else 0.6,
            rr=float(row[rr_col]) if rr_col else 2.0,
            sl_price=float(row[sl_col]),
            tp_price=float(row[tp_col]),
        ))
    return signals


def replay_signals_with_sizer(
    *,
    signals_csv: Path,
    bars:        pd.DataFrame,
    cost_model:  SymbolCostModel,
    sizer:       Callable,
    exit_policy: ExitPolicy,
    initial_equity: float = 10_000.0,
    bar_size:    str = "M5",
) -> SimResult:
    signals = parse_resolved_signals_csv(signals_csv)
    return simulate(
        bars=bars, signals=signals, cost_model=cost_model,
        initial_equity=initial_equity, sizer=sizer, exit_policy=exit_policy,
        bar_size=bar_size,
    )
