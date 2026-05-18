"""watchdog.py — fail-safe heartbeat that fires the kill switch if the
supervisor stops calling `step()` for too long (deadlock, crashed thread,
runaway training import, etc.).

Usage:
    wd = HeartbeatWatchdog(timeout_s=60, kill_path=Path("kill.json"))
    wd.start()
    while True:
        wd.beat()
        sup.step()
        time.sleep(1)
    wd.stop()
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

from ops.kill_switch import set_kill, DEFAULT_KILL_PATH, is_killed


@dataclass
class HeartbeatWatchdog:
    timeout_s:        float = 60.0
    kill_path:        Path = field(default_factory=lambda: DEFAULT_KILL_PATH)
    poll_interval_s:  float = 1.0
    set_by:           str = "watchdog"

    _last_beat:       float = field(default_factory=time.time, init=False)
    _stop_evt:        threading.Event = field(default_factory=threading.Event, init=False)
    _thread:          "threading.Thread | None" = field(default=None, init=False)
    _fired:           bool = field(default=False, init=False)

    def beat(self) -> None:
        self._last_beat = time.time()

    def start(self) -> None:
        if self._thread is not None:
            return
        self._stop_evt.clear()
        self._fired = False
        self._last_beat = time.time()
        self._thread = threading.Thread(target=self._loop, daemon=True,
                                        name="HeartbeatWatchdog")
        self._thread.start()

    def stop(self) -> None:
        self._stop_evt.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    def has_fired(self) -> bool:
        return self._fired

    def _loop(self) -> None:
        while not self._stop_evt.is_set():
            age = time.time() - self._last_beat
            if age > self.timeout_s and not self._fired and not is_killed(path=self.kill_path):
                set_kill(f"watchdog_timeout_{int(age)}s",
                         path=self.kill_path, set_by=self.set_by)
                self._fired = True
            self._stop_evt.wait(self.poll_interval_s)


def check_once(*, last_beat: float, timeout_s: float,
               kill_path: Path = DEFAULT_KILL_PATH) -> bool:
    """Synchronous one-shot variant for tests (no threading)."""
    age = time.time() - last_beat
    if age > timeout_s and not is_killed(path=kill_path):
        set_kill(f"watchdog_timeout_{int(age)}s", path=kill_path, set_by="watchdog")
        return True
    return False
