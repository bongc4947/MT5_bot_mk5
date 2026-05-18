"""Tests for SessionKeepalive state machine."""

from __future__ import annotations

import time

from live.session_keepalive import SessionKeepalive, State


class _StubBroker:
    def __init__(self, *, connect_succeeds=True, ping_succeeds=True):
        self.connect_succeeds = connect_succeeds
        self.ping_succeeds = ping_succeeds
        self.connect_calls = 0
        self.ping_calls = 0
        self.freezes = 0
        self.thaws = 0
    def connect(self):
        self.connect_calls += 1
        return self.connect_succeeds
    def ping(self):
        self.ping_calls += 1
        return self.ping_succeeds


def _ka(broker, **kwargs):
    return SessionKeepalive(connect_fn=broker.connect, ping_fn=broker.ping,
                            on_freeze=lambda: setattr(broker, "freezes", broker.freezes + 1),
                            on_thaw=lambda: setattr(broker, "thaws", broker.thaws + 1),
                            **kwargs)


def test_happy_path_init_to_trading():
    b = _StubBroker()
    ka = _ka(b)
    assert ka.tick() == State.READY
    assert ka.tick() == State.TRADING
    assert b.thaws == 1


def test_disconnect_triggers_freeze_after_grace():
    b = _StubBroker()
    ka = _ka(b, ping_max_age_s=0.0)   # zero grace
    ka.tick()  # READY
    ka.tick()  # TRADING
    b.ping_succeeds = False
    new_state = ka.tick()
    assert new_state == State.DISCONNECTED
    assert b.freezes == 1


def test_reconnect_cycle_resumes_trading():
    b = _StubBroker()
    ka = _ka(b, ping_max_age_s=0.0)
    ka.tick(); ka.tick()                  # → TRADING
    b.ping_succeeds = False
    ka.tick()                             # → DISCONNECTED
    # next tick goes to RECONNECT (with backoff > 0)
    ka.tick()
    assert ka.state == State.RECONNECT
    # advance past the backoff
    ka._next_reconnect_ts = 0.0
    b.ping_succeeds = True
    ka.tick()                             # RECONNECT → READY
    assert ka.state == State.READY
    ka.tick()                             # READY → TRADING
    assert ka.state == State.TRADING
    assert b.thaws == 2                   # initial + post-reconnect


def test_dead_after_max_reconnect_failures():
    b = _StubBroker(connect_succeeds=False)
    ka = _ka(b, max_reconnect_tries=3, backoff_s_initial=0.0, backoff_s_max=0.0)
    states = []
    for _ in range(10):
        states.append(ka.tick())
        ka._next_reconnect_ts = 0.0       # short-circuit backoff
    assert State.DEAD in states
    assert ka.is_dead()


def test_reset_returns_to_init():
    b = _StubBroker()
    ka = _ka(b)
    ka.tick(); ka.tick()
    ka.reset()
    assert ka.state == State.INIT
