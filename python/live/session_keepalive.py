"""session_keepalive.py — MT5 reconnection state machine.

State:
    INIT -> AUTH -> READY <-> TRADING <-> DISCONNECTED -> RECONNECT -> AUTH

Pure state machine — broker contact is injected as `connect_fn` and
`ping_fn` callables so the same code is testable with stubs and runnable
against MT5 by injecting `mt5.initialize` / `mt5.terminal_info`.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Callable, Optional


class State(Enum):
    INIT         = "init"
    AUTH         = "auth"
    READY        = "ready"
    TRADING      = "trading"
    DISCONNECTED = "disconnected"
    RECONNECT    = "reconnect"
    DEAD         = "dead"


@dataclass
class KeepaliveStats:
    transitions:        list = field(default_factory=list)
    n_disconnects:      int  = 0
    n_reconnect_tries:  int  = 0
    n_reconnect_ok:     int  = 0
    last_ping_ts:       Optional[float] = None
    last_disconnect_ts: Optional[float] = None


class SessionKeepalive:
    """Watchdog with explicit transitions and a single tick() call.

    Args:
        connect_fn: () -> bool                  # initialize / authenticate
        ping_fn:    () -> bool                  # is connection alive?
        on_freeze:  () -> None                  # called when transitioning out of TRADING
        on_thaw:    () -> None                  # called when transitioning back into TRADING
        ping_max_age_s:    seconds without successful ping before flipping to DISCONNECTED
        max_reconnect_tries: after this many consecutive RECONNECT failures, go DEAD
        backoff_s_initial / backoff_s_max:    exponential backoff for reconnect
    """

    def __init__(
        self,
        *,
        connect_fn: Callable[[], bool],
        ping_fn:    Callable[[], bool],
        on_freeze:  Callable[[], None] = lambda: None,
        on_thaw:    Callable[[], None] = lambda: None,
        ping_max_age_s: float = 30.0,
        max_reconnect_tries: int = 10,
        backoff_s_initial: float = 1.0,
        backoff_s_max:    float = 60.0,
    ):
        self.connect_fn = connect_fn
        self.ping_fn = ping_fn
        self.on_freeze = on_freeze
        self.on_thaw = on_thaw
        self.ping_max_age_s = ping_max_age_s
        self.max_reconnect_tries = max_reconnect_tries
        self.backoff_s_initial = backoff_s_initial
        self.backoff_s_max = backoff_s_max
        self.stats = KeepaliveStats()
        self.state = State.INIT
        self._next_reconnect_ts = 0.0
        self._cur_backoff = backoff_s_initial
        self._reconnect_tries = 0

    def _transition(self, new: State) -> None:
        old = self.state
        if old == new:
            return
        self.state = new
        self.stats.transitions.append((time.time(), old.value, new.value))
        if old == State.TRADING and new != State.TRADING:
            self.on_freeze()
        if new == State.TRADING and old != State.TRADING:
            self.on_thaw()

    def tick(self) -> State:
        """Drive the state machine one step. Idempotent; call frequently."""
        now = time.time()

        if self.state in (State.INIT, State.AUTH, State.RECONNECT):
            if self.state == State.RECONNECT and now < self._next_reconnect_ts:
                return self.state
            self.stats.n_reconnect_tries += int(self.state == State.RECONNECT)
            ok = bool(self.connect_fn())
            if ok:
                self._reconnect_tries = 0
                self._cur_backoff = self.backoff_s_initial
                self.stats.n_reconnect_ok += int(self.state == State.RECONNECT)
                self._transition(State.READY)
            else:
                self._reconnect_tries += 1
                if self._reconnect_tries >= self.max_reconnect_tries:
                    self._transition(State.DEAD)
                else:
                    self._cur_backoff = min(self._cur_backoff * 2, self.backoff_s_max)
                    self._next_reconnect_ts = now + self._cur_backoff
                    self._transition(State.RECONNECT)
            return self.state

        if self.state == State.READY:
            if self.ping_fn():
                self.stats.last_ping_ts = now
                self._transition(State.TRADING)
            else:
                self._transition(State.DISCONNECTED)
            return self.state

        if self.state == State.TRADING:
            if self.ping_fn():
                self.stats.last_ping_ts = now
                return self.state
            # No ping — but tolerate up to ping_max_age_s before flipping
            last = self.stats.last_ping_ts or 0.0
            if (now - last) > self.ping_max_age_s:
                self.stats.n_disconnects += 1
                self.stats.last_disconnect_ts = now
                self._transition(State.DISCONNECTED)
            return self.state

        if self.state == State.DISCONNECTED:
            self._next_reconnect_ts = now + self._cur_backoff
            self._transition(State.RECONNECT)
            return self.state

        return self.state    # DEAD: stay dead

    def is_trading(self) -> bool:
        return self.state == State.TRADING

    def is_dead(self) -> bool:
        return self.state == State.DEAD

    def reset(self) -> None:
        self.state = State.INIT
        self._reconnect_tries = 0
        self._cur_backoff = self.backoff_s_initial
