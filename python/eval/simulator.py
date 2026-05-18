"""simulator.py — bar-by-bar trade-level equity simulator."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Iterable, Optional

import numpy as np
import pandas as pd

from .slippage import SymbolCostModel, realized_cost
from .exits import ExitPolicy


@dataclass
class Signal:
    bar_idx:    int
    symbol:     str
    side:       int
    confidence: float
    rr:         float
    sl_price:   float
    tp_price:   float
    extras:     dict = field(default_factory=dict)


@dataclass
class Trade:
    symbol:       str
    side:         int
    entry_time:   int
    entry_price:  float
    sl_price:     float
    tp_price:     float
    lot:          float
    exit_time:    Optional[int]   = None
    exit_price:   Optional[float] = None
    exit_reason:  Optional[str]   = None
    realized_pnl: Optional[float] = None
    cost_paid:    float           = 0.0


@dataclass
class AccountState:
    equity:               float
    open_lots_by_symbol:  dict[str, float]
    open_pnl:             float
    current_drawdown:     float
    max_dd_seen:          float
    peak_equity:          float


@dataclass
class SimResult:
    trades:         list[Trade]
    equity_curve:   np.ndarray
    cost_breakdown: dict[str, float]

    def to_pnl_arrays(self) -> tuple[np.ndarray, np.ndarray]:
        """Returns (per_trade_pnl, per_trade_holding_bars) over all closed trades."""
        if not self.trades:
            return np.array([], dtype=np.float64), np.array([], dtype=np.int64)
        pnls = np.array([t.realized_pnl or 0.0 for t in self.trades], dtype=np.float64)
        holds = np.array(
            [(t.exit_time or t.entry_time) - t.entry_time for t in self.trades],
            dtype=np.int64,
        )
        return pnls, holds


def simulate(
    *,
    bars:           pd.DataFrame,
    signals:        Iterable[Signal],
    cost_model:     SymbolCostModel,
    initial_equity: float = 10_000.0,
    sizer:          Callable[[Signal, AccountState], float],
    exit_policy:    ExitPolicy,
    bar_size:       str = "M5",
    live_signal_provider: Optional[Callable[[int, Trade], dict]] = None,
    vol_state_series: Optional[np.ndarray] = None,
) -> SimResult:
    """Bar-by-bar simulator. See spec doc for the per-bar order of operations."""
    if not {"open", "high", "low", "close"}.issubset(bars.columns):
        raise ValueError("bars must have columns: open, high, low, close")

    n_bars = len(bars)
    equity_curve = np.empty(n_bars, dtype=np.float64)
    closes = bars["close"].to_numpy(dtype=np.float64)

    # Bucket signals by bar_idx
    sig_by_bar: dict[int, list[Signal]] = {}
    for s in signals:
        if 0 <= s.bar_idx < n_bars:
            sig_by_bar.setdefault(s.bar_idx, []).append(s)

    cost_breakdown = {"spread_impact_commission": 0.0, "swap": 0.0}
    open_trades: list[Trade] = []
    closed_trades: list[Trade] = []
    equity = float(initial_equity)
    peak_equity = equity
    max_dd = 0.0

    def vol_at(i: int) -> float:
        if vol_state_series is None:
            return 0.0
        if 0 <= i < len(vol_state_series):
            return float(vol_state_series[i])
        return 0.0

    for i in range(n_bars):
        # 1. exit checks (iterate copy so we can mutate)
        still_open: list[Trade] = []
        for tr in open_trades:
            ls = live_signal_provider(i, tr) if live_signal_provider else {}
            res = exit_policy.check(tr, i, bars, ls)
            if res is not None:
                exit_price, reason = res
                hold = i - tr.entry_time
                exit_cost = realized_cost(
                    cost_model=cost_model, side=tr.side, lot=tr.lot,
                    vol_state=vol_at(i), holding_bars=hold, bar=bar_size,
                )
                gross = (exit_price - tr.entry_price) * tr.side * tr.lot
                tr.exit_time = i
                tr.exit_price = float(exit_price)
                tr.exit_reason = reason
                tr.cost_paid += exit_cost
                tr.realized_pnl = float(gross - tr.cost_paid)
                equity += tr.realized_pnl
                cost_breakdown["spread_impact_commission"] += exit_cost
                closed_trades.append(tr)
            else:
                still_open.append(tr)
        open_trades = still_open

        # 2. new entries on this bar
        for s in sig_by_bar.get(i, []):
            account = _account_state(equity, peak_equity, max_dd, open_trades, closes, i)
            lot = float(sizer(s, account))
            if lot <= 0:
                continue
            entry_price = float(bars.iloc[i]["close"])  # use bar close as fill price
            tr = Trade(
                symbol=s.symbol, side=s.side, entry_time=i,
                entry_price=entry_price, sl_price=float(s.sl_price),
                tp_price=float(s.tp_price), lot=lot,
            )
            entry_cost = realized_cost(
                cost_model=cost_model, side=s.side, lot=lot,
                vol_state=vol_at(i), holding_bars=0, bar=bar_size,
            )
            tr.cost_paid += entry_cost
            cost_breakdown["spread_impact_commission"] += entry_cost
            equity -= entry_cost  # apply spread/impact at entry
            open_trades.append(tr)

        # 3. mark to market
        mtm = sum((closes[i] - tr.entry_price) * tr.side * tr.lot for tr in open_trades)
        snapshot = equity + mtm
        if snapshot > peak_equity:
            peak_equity = snapshot
        dd = peak_equity - snapshot
        if dd > max_dd:
            max_dd = dd
        equity_curve[i] = snapshot

    # Close any remaining open trades at last bar's close (forced)
    last_i = n_bars - 1
    for tr in open_trades:
        exit_price = float(closes[last_i])
        hold = last_i - tr.entry_time
        exit_cost = realized_cost(
            cost_model=cost_model, side=tr.side, lot=tr.lot,
            vol_state=vol_at(last_i), holding_bars=hold, bar=bar_size,
        )
        gross = (exit_price - tr.entry_price) * tr.side * tr.lot
        tr.exit_time = last_i
        tr.exit_price = exit_price
        tr.exit_reason = "forced_eod"
        tr.cost_paid += exit_cost
        tr.realized_pnl = float(gross - tr.cost_paid)
        equity += tr.realized_pnl
        cost_breakdown["spread_impact_commission"] += exit_cost
        closed_trades.append(tr)
    equity_curve[last_i] = equity  # finalize

    return SimResult(
        trades=closed_trades,
        equity_curve=equity_curve,
        cost_breakdown=cost_breakdown,
    )


def _account_state(
    equity: float,
    peak_equity: float,
    max_dd: float,
    open_trades: list[Trade],
    closes: np.ndarray,
    i: int,
) -> AccountState:
    open_lots: dict[str, float] = {}
    open_pnl = 0.0
    for tr in open_trades:
        open_lots[tr.symbol] = open_lots.get(tr.symbol, 0.0) + tr.side * tr.lot
        open_pnl += (closes[i] - tr.entry_price) * tr.side * tr.lot
    snapshot = equity + open_pnl
    cur_dd = max(0.0, peak_equity - snapshot)
    return AccountState(
        equity=equity,
        open_lots_by_symbol=open_lots,
        open_pnl=open_pnl,
        current_drawdown=cur_dd,
        max_dd_seen=max_dd,
        peak_equity=peak_equity,
    )
