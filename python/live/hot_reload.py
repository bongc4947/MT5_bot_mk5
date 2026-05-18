"""hot_reload.py — atomic-swap wrapper for OnnxSession (or any session-like).

Polls file mtime; when it changes, builds a new session OUTSIDE the inference
lock, then atomically swaps under the lock. If construction raises, keeps the
previous session active and logs the error — never breaks the live loop.

Usage:
    sess = HotReloadableSession.from_path("model.onnx")
    out = sess.run(x)
    sess.maybe_reload()             # call once a second from the loop

Generic: pass `factory=` to wrap something other than OnnxSession (e.g. for
tests or for a custom session type).
"""

from __future__ import annotations

import os
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional


@dataclass
class HotReloadStats:
    n_reloads:      int = 0
    n_failed:       int = 0
    last_reload_ts: Optional[float] = None
    last_error:     Optional[str] = None


class HotReloadableSession:
    """Wraps a callable session whose construction depends on a file path."""

    def __init__(self, path: str | Path, *, factory: Callable[[Path], Any]):
        self._path = Path(path)
        self._factory = factory
        self._lock = threading.RLock()
        self._sess = factory(self._path)
        self._mtime = self._path.stat().st_mtime if self._path.exists() else 0.0
        self.stats = HotReloadStats()

    @classmethod
    def from_path(cls, path: str | Path, **session_kwargs) -> "HotReloadableSession":
        from .onnx_session import OnnxSession
        return cls(path, factory=lambda p: OnnxSession(p, **session_kwargs))

    @property
    def session(self):
        with self._lock:
            return self._sess

    def maybe_reload(self) -> bool:
        if not self._path.exists():
            return False
        m = self._path.stat().st_mtime
        if m == self._mtime:
            return False
        try:
            new_sess = self._factory(self._path)             # build OUTSIDE lock
        except Exception as e:
            self.stats.n_failed += 1
            self.stats.last_error = repr(e)
            return False
        with self._lock:
            self._sess = new_sess
            self._mtime = m
        self.stats.n_reloads += 1
        self.stats.last_reload_ts = time.time()
        return True

    def run(self, *args, **kwargs):
        with self._lock:
            sess = self._sess
        return sess.infer(*args, **kwargs)

    def run_mc(self, *args, **kwargs):
        with self._lock:
            sess = self._sess
        return sess.infer_mc(*args, **kwargs)


def atomic_write_onnx(target: Path, content: bytes) -> None:
    """Write ONNX bytes atomically — used by exporter to avoid corrupt reloads."""
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".tmp")
    tmp.write_bytes(content)
    os.replace(tmp, target)
