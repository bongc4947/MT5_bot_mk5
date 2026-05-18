"""exits.py — exit-policy implementations replayed by the simulator."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Protocol

import pandas as pd


class _TradeProto(Protocol):
    side: int
    entry_time: int
    entry_price: float
    sl_price: float
    tp_price: float
    lot: float


class ExitPolicy(Protocol):
    def check(
        self,
        trade: _TradeProto,
        bar_idx: int,
        bars: pd.DataFrame,
        live_signals: dict,
    ) -> Optional[tuple[float, str]]: ...


# -----------------------------------------------------------------------------

@dataclass
class FixedSLTPExit:
    """Baseline. Closes at SL/TP on first touch within the bar's high/low.
    Conservative: if both SL and TP could fire in the same bar, prefer SL."""

    def check(self, trade, bar_idx, bars, live_signals):
        bar = bars.iloc[bar_idx]
        hi, lo = float(bar["high"]), float(bar["low"])
        if trade.side > 0:
            if lo <= trade.sl_price:
                return float(trade.sl_price), "sl"
            if hi >= trade.tp_price:
                return float(trade.tp_price), "tp"
        else:
            if hi >= trade.sl_price:
                return float(trade.sl_price), "sl"
            if lo <= trade.tp_price:
                return float(trade.tp_price), "tp"
        return None


# -----------------------------------------------------------------------------

@dataclass
class TripleBarrierEVExit:
    """Triple-barrier (Lopez de Prado) + expected-value continuation check.

    Exit conditions, in order:
      1. Upper barrier hit                 → ('tp', tp_price)
      2. Lower barrier hit                 → ('sl', sl_price)
      3. Time barrier                      → ('time', close_price)
      4. EV negative (live_signals['p_dir_now'] required)
                                           → ('ev_neg', close_price)
    """
    time_barrier_bars: int = 96
    ev_check: bool = True
    ev_threshold: float = 0.0

    def check(self, trade, bar_idx, bars, live_signals):
        bar = bars.iloc[bar_idx]
        hi, lo, close = float(bar["high"]), float(bar["low"]), float(bar["close"])

        # 1 + 2: barrier touches
        if trade.side > 0:
            if lo <= trade.sl_price:
                return float(trade.sl_price), "sl"
            if hi >= trade.tp_price:
                return float(trade.tp_price), "tp"
        else:
            if hi >= trade.sl_price:
                return float(trade.sl_price), "sl"
            if lo <= trade.tp_price:
                return float(trade.tp_price), "tp"

        # 3: time barrier
        if (bar_idx - trade.entry_time) >= self.time_barrier_bars:
            return close, "time"

        # 4: EV continuation
        if self.ev_check:
            p = live_signals.get("p_dir_now")
            if p is not None:
                if trade.side > 0:
                    rem_tp = trade.tp_price - close
                    rem_sl = close - trade.sl_price
                else:
                    rem_tp = close - trade.tp_price
                    rem_sl = trade.sl_price - close
                if rem_tp > 0 and rem_sl > 0:
                    ev = p * rem_tp - (1.0 - p) * rem_sl
                    if ev < self.ev_threshold:
                        return close, "ev_neg"
        return None


# -----------------------------------------------------------------------------

@dataclass
class TrailingKExit:
    """Optimal-k trailing stop (Leung 2017).

    trail_distance = trail_k * ATR(14)
    ratchet         = max realized MFE
    exit if (current price retraced from ratchet by >= trail_distance) AND mfe >= min_profit_atr*ATR.

    `trail_k` per-bar comes from live_signals['trail_k']; falls back to default_k.
    Per-trade ratchet state is held in `_state` keyed by (symbol, entry_time).
    """
    default_k: float = 2.0
    min_profit_atr: float = 0.5
    atr_col: str = "atr14"
    _state: dict = field(default_factory=dict)

    def _key(self, trade) -> tuple:
        return (getattr(trade, "symbol", ""), trade.entry_time)

    def reset(self) -> None:
        self._state.clear()

    def check(self, trade, bar_idx, bars, live_signals):
        bar = bars.iloc[bar_idx]
        hi, lo, close = float(bar["high"]), float(bar["low"]), float(bar["close"])
        atr = float(bar[self.atr_col]) if self.atr_col in bar.index else 0.0
        if atr <= 0:
            return None
        k = float(live_signals.get("trail_k", self.default_k))

        key = self._key(trade)
        ratchet = self._state.get(key)

        if trade.side > 0:
            mfe_now = hi - trade.entry_price
            ratchet = mfe_now if ratchet is None else max(ratchet, mfe_now)
            self._state[key] = ratchet
            if ratchet >= self.min_profit_atr * atr:
                trail_floor = trade.entry_price + ratchet - k * atr
                if close <= trail_floor:
                    return close, "trail"
        else:
            mfe_now = trade.entry_price - lo
            ratchet = mfe_now if ratchet is None else max(ratchet, mfe_now)
            self._state[key] = ratchet
            if ratchet >= self.min_profit_atr * atr:
                trail_ceiling = trade.entry_price - ratchet + k * atr
                if close >= trail_ceiling:
                    return close, "trail"
        return None


# -----------------------------------------------------------------------------

@dataclass
class CompositeExit:
    """Run multiple policies; first non-None exit wins."""
    policies: list

    def check(self, trade, bar_idx, bars, live_signals):
        for p in self.policies:
            r = p.check(trade, bar_idx, bars, live_signals)
            if r is not None:
                return r
        return None
