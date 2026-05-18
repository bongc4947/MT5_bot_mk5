"""mt5_adapters.py — concrete `LiveSupervisor` callables that talk to MetaTrader5.

Soft import on `MetaTrader5` — the module imports cleanly even when the
package isn't installed (CI / dev). Methods raise `RuntimeError` only
when actually called without MT5 available.

Wire-up (production):

    from live.mt5_adapters import MT5Bridge
    bridge = MT5Bridge.connect(login=..., server=..., password=...)
    sup = LiveSupervisor(
        cfg,
        signal_provider = bridge.signal_provider(strategy=my_strategy),
        position_reader = bridge.position_reader,
        order_placer    = bridge.order_placer,
        order_closer    = bridge.order_closer,
        bar_provider    = bridge.bar_provider(timeframe="M5", n_bars=500),
        outcome_reader  = bridge.outcome_reader,
        ...
    )
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np

try:
    import MetaTrader5 as mt5     # type: ignore
    HAS_MT5 = True
except Exception:
    mt5 = None
    HAS_MT5 = False

from .position_reconcile import PositionView
from .session_keepalive import SessionKeepalive

# MT5 timeframe constants (replicated so this module imports without MT5)
_TF_MAP = {
    "M1": 1, "M5": 5, "M15": 15, "M30": 30,
    "H1": 16385, "H4": 16388, "D1": 16408, "W1": 32769, "MN1": 49153,
}


@dataclass
class MT5Connection:
    login:    int
    server:   str
    password: str
    path:     Optional[str] = None     # path to terminal64.exe (None = default)


class MT5Bridge:
    """Thread-safe MT5 wrapper. Single global mt5 client behind a lock."""

    def __init__(self, connection: MT5Connection):
        self.cn = connection
        self._lock = threading.RLock()
        self._connected = False

    @classmethod
    def connect(cls, **kwargs) -> "MT5Bridge":
        cn = MT5Connection(**kwargs)
        b = cls(cn)
        if not b.initialize():
            err = b._last_error()
            hint = _explain_mt5_error(err)
            raise RuntimeError(f"MT5 initialize failed: {err}{hint}")
        return b

    def _require_mt5(self) -> None:
        if not HAS_MT5:
            raise RuntimeError("MetaTrader5 package not installed")

    def _last_error(self) -> str:
        if not HAS_MT5:
            return "<no mt5>"
        try:
            return str(mt5.last_error())
        except Exception:
            return "<unknown>"

    def initialize(self) -> bool:
        self._require_mt5()
        with self._lock:
            kw = {"login": self.cn.login, "server": self.cn.server,
                  "password": self.cn.password}
            if self.cn.path:
                kw["path"] = self.cn.path
            ok = mt5.initialize(**kw)
            self._connected = bool(ok)
            return self._connected

    def shutdown(self) -> None:
        if HAS_MT5:
            with self._lock:
                try: mt5.shutdown()
                except Exception: pass
                self._connected = False

    def ping(self) -> bool:
        if not HAS_MT5:
            return False
        with self._lock:
            try:
                info = mt5.terminal_info()
                return bool(info and info.connected)
            except Exception:
                return False

    def keepalive(self, **kwargs) -> SessionKeepalive:
        return SessionKeepalive(connect_fn=self.initialize, ping_fn=self.ping, **kwargs)

    # -- supervisor callable factories ---------------------------------------

    def position_reader(self) -> list[PositionView]:
        self._require_mt5()
        with self._lock:
            raw = mt5.positions_get() or []
        return [PositionView(ticket=int(p.ticket), symbol=str(p.symbol),
                             side=1 if int(p.type) == 0 else -1,
                             lot=float(p.volume), entry_price=float(p.price_open))
                for p in raw]

    def bar_provider(self, *, timeframe: str = "M5", n_bars: int = 500):
        self._require_mt5()
        tf_const = _TF_MAP.get(timeframe.upper())
        if tf_const is None:
            raise ValueError(f"unknown timeframe {timeframe}")
        def _get(symbol: str) -> dict:
            with self._lock:
                rates = mt5.copy_rates_from_pos(symbol, tf_const, 0, n_bars)
            if rates is None or len(rates) == 0:
                return {}
            last = rates[-1]
            return {
                "open":  float(last["open"]),
                "high":  float(last["high"]),
                "low":   float(last["low"]),
                "close": float(last["close"]),
                "tick_volume": float(last["tick_volume"]),
                "atr14": _atr14(rates),
                "rates": rates,    # raw numpy structured array, in case caller wants series
            }
        return _get

    def order_placer(self, symbol: str, side: int, lot: float,
                     sl: float, tp: float, comment: str = "") -> int:
        self._require_mt5()
        with self._lock:
            tick = mt5.symbol_info_tick(symbol)
            if tick is None:
                return 0
            price = tick.ask if side > 0 else tick.bid
            request = {
                "action":     mt5.TRADE_ACTION_DEAL,
                "symbol":     symbol,
                "volume":     float(lot),
                "type":       mt5.ORDER_TYPE_BUY if side > 0 else mt5.ORDER_TYPE_SELL,
                "price":      float(price),
                "sl":         float(sl),
                "tp":         float(tp),
                "deviation":  20,
                "magic":      54749470,
                "comment":    comment,
                "type_time":  mt5.ORDER_TIME_GTC,
                "type_filling": mt5.ORDER_FILLING_FOK,
            }
            r = mt5.order_send(request)
            if r is None or r.retcode != mt5.TRADE_RETCODE_DONE:
                return 0
            return int(r.order)

    def order_closer(self, ticket: int, price_hint: float, reason: str = "") -> bool:
        self._require_mt5()
        with self._lock:
            positions = mt5.positions_get(ticket=int(ticket)) or []
            if not positions:
                return False
            p = positions[0]
            tick = mt5.symbol_info_tick(p.symbol)
            if tick is None:
                return False
            price = tick.bid if int(p.type) == 0 else tick.ask
            request = {
                "action":   mt5.TRADE_ACTION_DEAL,
                "position": int(p.ticket),
                "symbol":   p.symbol,
                "volume":   float(p.volume),
                "type":     mt5.ORDER_TYPE_SELL if int(p.type) == 0 else mt5.ORDER_TYPE_BUY,
                "price":    float(price),
                "deviation": 20,
                "magic":    54749470,
                "comment":  f"close:{reason[:32]}",
                "type_time": mt5.ORDER_TIME_GTC,
                "type_filling": mt5.ORDER_FILLING_FOK,
            }
            r = mt5.order_send(request)
            return bool(r and r.retcode == mt5.TRADE_RETCODE_DONE)

    def outcome_reader_factory(self, *, since_unix_ts: Optional[float] = None):
        """Returns a callable that polls history_deals_get and emits closed-trade outcomes.
        Tracks the last-seen deal time across calls."""
        self._require_mt5()
        last_seen = {"ts": since_unix_ts or (time.time() - 3600)}
        def _read() -> list[tuple]:
            now = time.time()
            with self._lock:
                deals = mt5.history_deals_get(last_seen["ts"], now) or []
            out = []
            for d in deals:
                # Only OUT deals carry realized PnL
                if int(getattr(d, "entry", 0)) != 1:    # 1 == DEAL_ENTRY_OUT
                    continue
                pnl = float(getattr(d, "profit", 0.0))
                # Reconstruct predicted_p / outcome from comment if structured
                comment = str(getattr(d, "comment", ""))
                pred_p = 0.5
                outcome = 1 if pnl > 0 else 0
                out.append((str(d.symbol), "?", pred_p, outcome, pnl))
            last_seen["ts"] = now
            return out
        return _read


def _explain_mt5_error(err) -> str:
    """Map common MT5 init errors to actionable hints."""
    s = str(err)
    if "(-6," in s or "Authorization failed" in s:
        return ("\n\nHint (-6 Authorization failed): the terminal opened but the broker "
                "rejected the credentials. Check:\n"
                "  1. Server name EXACTLY matches the entry in MT5's File → Login. "
                "IC Markets has many demo servers (ICMarketsSC-Demo, ICMarkets-Demo, "
                "ICMarketsSC-Demo01...). Open MT5 manually, login once, copy the "
                "exact server name from the dropdown.\n"
                "  2. Password is unmangled by your shell. In PowerShell, quote any "
                "special chars: --password \"xhv...*..iQ\". Or use --password-env or "
                "--password-file.\n"
                "  3. Account number is correct and active (some demos expire).\n"
                "  4. If you have multiple MT5 installs, set --mt5-path to the "
                "specific terminal64.exe that's logged into this account.")
    if "(-1," in s:
        return "\n\nHint (-1 Generic): MetaTrader5 package could not find a terminal. Pass --mt5-path."
    if "(-2," in s:
        return "\n\nHint (-2 Common error): re-run as the user who installed MT5; check antivirus."
    if "(-3," in s or "Invalid" in s:
        return "\n\nHint (-3 Invalid params): one of login/server/password is empty or wrong type."
    if "(-10005," in s:
        return "\n\nHint (-10005 No connection to trade server): broker server unreachable. Check internet + firewall."
    return ""


def _atr14(rates) -> float:
    """ATR(14) on a structured-array of rates."""
    if rates is None or len(rates) < 15:
        return 0.0
    high = np.array([r["high"] for r in rates], dtype=np.float64)
    low  = np.array([r["low"]  for r in rates], dtype=np.float64)
    close = np.array([r["close"] for r in rates], dtype=np.float64)
    tr = np.maximum(high[1:] - low[1:],
                    np.maximum(np.abs(high[1:] - close[:-1]),
                               np.abs(low[1:]  - close[:-1])))
    if tr.size < 14:
        return 0.0
    return float(tr[-14:].mean())
