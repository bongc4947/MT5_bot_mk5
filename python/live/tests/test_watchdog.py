"""Tests for HeartbeatWatchdog."""

from __future__ import annotations

import time

from live.watchdog import HeartbeatWatchdog, check_once
from ops.kill_switch import clear_kill, is_killed


def test_watchdog_check_once_does_not_fire_when_fresh(tmp_path):
    p = tmp_path / "kill.json"
    fired = check_once(last_beat=time.time(), timeout_s=10.0, kill_path=p)
    assert not fired
    assert not is_killed(path=p)


def test_watchdog_check_once_fires_after_timeout(tmp_path):
    p = tmp_path / "kill.json"
    fired = check_once(last_beat=time.time() - 100.0, timeout_s=10.0, kill_path=p)
    assert fired
    assert is_killed(path=p)
    clear_kill(path=p)


def test_watchdog_thread_fires_after_silence(tmp_path):
    p = tmp_path / "kill.json"
    wd = HeartbeatWatchdog(timeout_s=0.2, kill_path=p, poll_interval_s=0.05)
    wd.start()
    time.sleep(0.6)         # let it fire
    wd.stop()
    assert wd.has_fired()
    assert is_killed(path=p)
    clear_kill(path=p)


def test_watchdog_thread_does_not_fire_with_beats(tmp_path):
    p = tmp_path / "kill.json"
    wd = HeartbeatWatchdog(timeout_s=0.5, kill_path=p, poll_interval_s=0.05)
    wd.start()
    for _ in range(10):
        wd.beat()
        time.sleep(0.05)
    wd.stop()
    assert not wd.has_fired()
    assert not is_killed(path=p)
