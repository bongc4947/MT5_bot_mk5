"""dashboard.py — read-only summary over recent run_logger JSONL events.

Aggregates a window of events into a snapshot dict suitable for printing
to a TUI / CLI / web. Pure read-only; never modifies live state.

CLI:
    python -m ops.dashboard --log-dir logs/ --since-min 60
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable, Optional

from .run_logger import Event, read_events


@dataclass
class DashboardSnapshot:
    window_start_ts:   float
    window_end_ts:     float
    n_events:          int                       = 0
    by_kind:           dict[str, int]            = field(default_factory=dict)
    by_symbol:         dict[str, int]            = field(default_factory=dict)
    last_drift:        Optional[dict]            = None
    last_drm_change:   Optional[dict]            = None
    last_kill:         Optional[dict]            = None
    open_entries:      int                       = 0   # entries minus exits in window
    realized_pnl:      float                     = 0.0
    n_killed:          int                       = 0
    n_promotions:      int                       = 0
    errors:            list[dict]                = field(default_factory=list)

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2, default=str)


def snapshot(events: Iterable[Event],
             *,
             since_ts: Optional[float] = None,
             until_ts: Optional[float] = None) -> DashboardSnapshot:
    now = time.time()
    if since_ts is None:
        since_ts = 0.0
    if until_ts is None:
        until_ts = now
    snap = DashboardSnapshot(window_start_ts=since_ts, window_end_ts=until_ts)
    by_kind: Counter = Counter()
    by_symbol: Counter = Counter()
    n_entries = 0
    n_exits = 0
    for ev in events:
        if ev.ts < since_ts or ev.ts > until_ts:
            continue
        snap.n_events += 1
        by_kind[ev.kind] += 1
        if ev.symbol:
            by_symbol[ev.symbol] += 1
        if ev.kind == "ENTRY_PLACED":
            n_entries += 1
        elif ev.kind == "EXIT_TRIGGERED":
            n_exits += 1
            snap.realized_pnl += float(ev.payload.get("pnl", 0.0))
        elif ev.kind == "DRIFT_FIRED":
            snap.last_drift = {"ts": ev.ts, **ev.payload}
        elif ev.kind == "DRM_MODE_CHANGED":
            snap.last_drm_change = {"ts": ev.ts, **ev.payload}
        elif ev.kind == "KILL_SWITCH_SET":
            snap.last_kill = {"ts": ev.ts, **ev.payload}
            snap.n_killed += 1
        elif ev.kind == "PROMOTION_DECIDED":
            if ev.payload.get("promoted"):
                snap.n_promotions += 1
        elif ev.kind == "ERROR":
            snap.errors.append({"ts": ev.ts, **ev.payload})
    snap.by_kind = dict(by_kind)
    snap.by_symbol = dict(by_symbol)
    snap.open_entries = n_entries - n_exits
    return snap


def snapshot_from_dir(log_dir: Path, *, since_ts: float = 0.0,
                      until_ts: Optional[float] = None) -> DashboardSnapshot:
    events: list[Event] = []
    for path in sorted(Path(log_dir).glob("events_*.jsonl")):
        events.extend(read_events(path))
    return snapshot(events, since_ts=since_ts, until_ts=until_ts)


def _main(argv: list[str]) -> int:
    p = argparse.ArgumentParser(description="HYDRA mk5 read-only dashboard")
    p.add_argument("--log-dir", type=Path, required=True)
    p.add_argument("--since-min", type=float, default=60.0)
    args = p.parse_args(argv)
    since = time.time() - args.since_min * 60.0
    snap = snapshot_from_dir(args.log_dir, since_ts=since)
    print(snap.to_json())
    return 0


if __name__ == "__main__":
    raise SystemExit(_main(sys.argv[1:]))
