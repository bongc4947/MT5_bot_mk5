"""supervisor.py — composes drift + sizer + exits + DRM into one polled loop.

This is a *scaffold*: it accepts callables for everything broker-touching
(`signal_provider`, `position_reader`, `order_placer`) so the same code is
testable with synthetic stubs and runnable against MT5 by injecting
`mt5.*` wrappers.

Per tick / poll:
    1. Honour kill switch
    2. For each open position: ask exit_policy if we should close
    3. Pull new signals; for each, run sizer; if lot > 0, place order
    4. Update drift detector with the latest realized outcome (if any)
    5. Re-decide DRM mode from current state signals
    6. Log everything via RunLogger
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

import sys
_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from eval.simulator import Signal, Trade
from eval.exits import ExitPolicy
from sizing.risk_aware_sizer import RiskAwareSizer
from self_update.drift import DDMDetector, DriftSeverity
from quant.drm_coupling import decide_drm_mode, DRMState
from quant.vpin_proxy import VPINProxy
from ops.kill_switch import is_killed, DEFAULT_KILL_PATH
from ops.run_logger import RunLogger
from live.position_reconcile import PositionView, reconcile_positions


@dataclass
class SupervisorConfig:
    poll_interval_s:    float = 1.0
    log_dir:            Path  = Path("logs")
    kill_switch_path:   Path  = DEFAULT_KILL_PATH
    initial_equity:     float = 10_000.0
    max_dd_target_pct:  float = 0.10
    drm_max_concurrent_default: int = 6


@dataclass
class _PendingExit:
    ticket: int
    price: float
    reason: str


class LiveSupervisor:
    """Composes the intelligence stack. Broker access is injected.

    Required callables (signatures shown):
        signal_provider() -> list[Signal]
        position_reader() -> list[PositionView]
        order_placer(symbol, side, lot, sl, tp, comment) -> int   # returns ticket
        order_closer(ticket, price_hint, reason) -> bool
        bar_provider(symbol) -> dict  # latest bar w/ atr14, close, volume
        outcome_reader() -> list[tuple[symbol, agent, predicted_p, realized_outcome, realized_pnl]]
    """

    def __init__(
        self,
        config: SupervisorConfig,
        *,
        signal_provider:  Callable[[], list[Signal]],
        position_reader:  Callable[[], list[PositionView]],
        order_placer:     Callable[..., int],
        order_closer:     Callable[..., bool],
        bar_provider:     Callable[[str], dict],
        outcome_reader:   Callable[[], list[tuple]] = lambda: [],
        exit_policy:      Optional[ExitPolicy] = None,
        sizer:            Optional[RiskAwareSizer] = None,
        ddm:              Optional[DDMDetector] = None,
    ):
        self.cfg = config
        self.signal_provider = signal_provider
        self.position_reader = position_reader
        self.order_placer = order_placer
        self.order_closer = order_closer
        self.bar_provider = bar_provider
        self.outcome_reader = outcome_reader
        self.exit_policy = exit_policy
        self.sizer = sizer or RiskAwareSizer()
        self.ddm = ddm or DDMDetector()
        self.vpin: dict[str, VPINProxy] = {}
        self.logger = RunLogger(config.log_dir)
        self.equity = config.initial_equity
        self.peak_equity = config.initial_equity
        self.current_drm: DRMState = decide_drm_mode()
        self._open_local: dict[int, Trade] = {}   # ticket -> Trade
        self._stop = False

    def step(self) -> dict:
        """One iteration. Returns a small status dict for tests / dashboards."""
        status = {"killed": False, "exits": 0, "entries": 0, "drift": "ok",
                  "drm_mode": self.current_drm.mode}

        # 1. kill switch
        if is_killed(path=self.cfg.kill_switch_path):
            status["killed"] = True
            self.logger.log("TICK_BLOCKED_BY_KILL_SWITCH")
            return status

        # 2. consume realized outcomes for drift
        for sym, agent, pred_p, outcome, pnl in self.outcome_reader():
            error = int(int(pred_p > 0.5) != int(outcome))
            sig = self.ddm.update(error)
            if sig.severity != DriftSeverity.OK:
                status["drift"] = sig.severity.value
                self.logger.drift(sig.severity.value, sig.detector, sig.metric,
                                  symbol=sym, agent=agent)
            self.equity += float(pnl)
            self.peak_equity = max(self.peak_equity, self.equity)

        # 3. decide DRM from current state signals
        new_drm = self._refresh_drm()
        if new_drm.mode != self.current_drm.mode:
            self.logger.drm_change(self.current_drm.mode, new_drm.mode, new_drm.reasons)
            self.current_drm = new_drm
            status["drm_mode"] = new_drm.mode

        # 4. exit checks for open positions
        if self.exit_policy is not None:
            for tkt, tr in list(self._open_local.items()):
                bar = self.bar_provider(tr.symbol)
                if not bar:
                    continue
                bars_df = self._bar_to_df(bar)
                live = {"p_dir_now": bar.get("p_dir_now", 0.5),
                        "trail_k": bar.get("trail_k", 2.0)}
                exit_decision = self.exit_policy.check(tr, 0, bars_df, live)
                if exit_decision is not None:
                    price, reason = exit_decision
                    closed = self.order_closer(tkt, price, reason)
                    if closed:
                        pnl = (price - tr.entry_price) * tr.side * tr.lot
                        tr.exit_price = price; tr.exit_reason = reason
                        tr.realized_pnl = pnl
                        self._open_local.pop(tkt, None)
                        self.equity += pnl
                        self.peak_equity = max(self.peak_equity, self.equity)
                        self.logger.exit(tr.symbol, "?", reason, price, pnl)
                        status["exits"] += 1

        # 5. new entries
        try:
            sigs = self.signal_provider()
        except Exception as e:
            self.logger.error("signal_provider", repr(e))
            sigs = []

        current_dd = max(0.0, self.peak_equity - self.equity)
        max_dd_dollars = self.cfg.max_dd_target_pct * self.peak_equity
        n_concurrent = len(self._open_local)
        if n_concurrent >= self.current_drm.max_concurrent:
            self.logger.log("ENTRY_BLOCKED_BY_CONCURRENT_CAP",
                            n=n_concurrent, cap=self.current_drm.max_concurrent)
            sigs = []

        for s in sigs:
            try:
                # convert signal SL distance into "dollars per lot" — caller
                # responsible for unit consistency. We use absolute price diff.
                sl_distance = abs(s.tp_price - s.sl_price) / max(1e-9, s.rr)
                decision = self.sizer.decide(
                    model_p=s.confidence, rr=s.rr, equity=self.equity,
                    sl_distance=sl_distance, drm_mode=self.current_drm.mode,
                    current_dd=current_dd / max(1.0, self.equity),
                    max_dd_target=self.cfg.max_dd_target_pct,
                    portfolio_corr_sum=0.0, vol_std_estimate=0.005,
                )
                self.logger.sizer(s.symbol, "?", decision.as_dict())
                if decision.final_lot <= 0:
                    continue
                ticket = self.order_placer(s.symbol, s.side, decision.final_lot,
                                           s.sl_price, s.tp_price,
                                           f"mk5_{s.symbol}")
                if ticket > 0:
                    bar = self.bar_provider(s.symbol)
                    entry = float(bar.get("close", s.sl_price)) if bar else s.sl_price
                    tr = Trade(symbol=s.symbol, side=s.side, entry_time=int(time.time()),
                               entry_price=entry, sl_price=s.sl_price,
                               tp_price=s.tp_price, lot=decision.final_lot)
                    self._open_local[ticket] = tr
                    self.logger.entry(s.symbol, "?", decision.final_lot, entry,
                                      ticket=ticket)
                    status["entries"] += 1
            except Exception as e:
                self.logger.error("entry_path", repr(e), symbol=s.symbol)
        return status

    def _refresh_drm(self) -> DRMState:
        # In a real system we'd pull vol_state, vpin, etc. from JSON workers.
        # For the scaffold, we synthesise from local state only.
        dd_pct = max(0.0, self.peak_equity - self.equity) / max(1.0, self.peak_equity)
        return decide_drm_mode(open_dd_pct=dd_pct)

    def _bar_to_df(self, bar: dict):
        import pandas as pd
        return pd.DataFrame([{
            "open": bar.get("open", bar["close"]),
            "high": bar["high"], "low": bar["low"],
            "close": bar["close"],
            "atr14": bar.get("atr14", 0.0),
        }])

    def reconcile_with_broker(self) -> "ReconcileReport":
        """Compare broker's view to local; surface diffs. Call after restart."""
        from live.position_reconcile import reconcile_positions
        broker = self.position_reader()
        local = [PositionView(ticket=t, symbol=tr.symbol, side=tr.side,
                              lot=tr.lot, entry_price=tr.entry_price)
                 for t, tr in self._open_local.items()]
        report = reconcile_positions(broker, local)
        if not report.is_clean:
            self.logger.log("RECONCILE_DIRTY", summary=report.summary)
        return report

    def stop(self) -> None:
        self._stop = True
        self.logger.flush()
        self.logger.close()
