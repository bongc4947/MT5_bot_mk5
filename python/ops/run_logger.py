"""run_logger.py — append-only structured event log for live ops.

Events:
    SIGNAL_RECEIVED, SIZER_DECISION, ENTRY_PLACED, EXIT_TRIGGERED,
    DRIFT_FIRED, DRM_MODE_CHANGED, PROMOTION_DECIDED,
    KILL_SWITCH_SET, KILL_SWITCH_CLEARED, ERROR

JSONL on disk; one event per line. Cheap to grep and replay; survives crashes.
"""

from __future__ import annotations

import json
import os
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional


@dataclass
class Event:
    ts:        float
    kind:      str
    symbol:    Optional[str] = None
    agent:     Optional[str] = None
    payload:   dict = field(default_factory=dict)


class RunLogger:
    """Thread-safe JSONL appender. One file per UTC day by default."""

    def __init__(self, log_dir: Path, *, file_prefix: str = "events"):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.file_prefix = file_prefix
        self._lock = threading.Lock()
        self._fh = None
        self._fh_day = None
        self._open_for_today()

    def _open_for_today(self) -> None:
        day = time.strftime("%Y%m%d", time.gmtime())
        if self._fh_day == day and self._fh is not None and not self._fh.closed:
            return
        if self._fh is not None and not self._fh.closed:
            self._fh.close()
        path = self.log_dir / f"{self.file_prefix}_{day}.jsonl"
        # line-buffered so an OS crash loses at most one line
        self._fh = open(path, "a", encoding="utf-8", buffering=1)
        self._fh_day = day

    def log(self, kind: str, *, symbol: Optional[str] = None,
            agent: Optional[str] = None, **payload: Any) -> None:
        ev = Event(ts=time.time(), kind=kind, symbol=symbol, agent=agent,
                   payload=payload)
        line = json.dumps(asdict(ev), default=str)
        with self._lock:
            self._open_for_today()
            self._fh.write(line + "\n")

    def flush(self) -> None:
        with self._lock:
            if self._fh is not None and not self._fh.closed:
                self._fh.flush()
                os.fsync(self._fh.fileno())

    def close(self) -> None:
        with self._lock:
            if self._fh is not None and not self._fh.closed:
                self._fh.close()

    # -- helpers for common event kinds ----------------------------------

    def signal(self, symbol: str, agent: str, side: int, conf: float, **extra):
        self.log("SIGNAL_RECEIVED", symbol=symbol, agent=agent,
                 side=side, conf=conf, **extra)

    def sizer(self, symbol: str, agent: str, decision_dict: dict):
        self.log("SIZER_DECISION", symbol=symbol, agent=agent,
                 **decision_dict)

    def entry(self, symbol: str, agent: str, lot: float, price: float, **extra):
        self.log("ENTRY_PLACED", symbol=symbol, agent=agent,
                 lot=lot, price=price, **extra)

    def exit(self, symbol: str, agent: str, reason: str, price: float,
             pnl: float, **extra):
        self.log("EXIT_TRIGGERED", symbol=symbol, agent=agent,
                 reason=reason, price=price, pnl=pnl, **extra)

    def drift(self, severity: str, detector: str, metric: float, **extra):
        self.log("DRIFT_FIRED", severity=severity, detector=detector,
                 metric=metric, **extra)

    def drm_change(self, old_mode: str, new_mode: str, reasons: list[str]):
        self.log("DRM_MODE_CHANGED", old_mode=old_mode, new_mode=new_mode,
                 reasons=reasons)

    def promotion(self, symbol: str, agent: str, version: str,
                  promoted: bool, reason: str, **extra):
        self.log("PROMOTION_DECIDED", symbol=symbol, agent=agent,
                 version=version, promoted=promoted, reason=reason, **extra)

    def kill(self, active: bool, reason: str = "", **extra):
        kind = "KILL_SWITCH_SET" if active else "KILL_SWITCH_CLEARED"
        self.log(kind, reason=reason, **extra)

    def error(self, where: str, exc: str, **extra):
        self.log("ERROR", where=where, exc=exc, **extra)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


def read_events(path: Path) -> list[Event]:
    out: list[Event] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        d = json.loads(line)
        out.append(Event(**d))
    return out
