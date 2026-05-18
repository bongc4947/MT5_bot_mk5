"""Tests for the read-only dashboard aggregator."""

from __future__ import annotations

from ops.dashboard import snapshot, snapshot_from_dir
from ops.run_logger import RunLogger


def test_snapshot_aggregates_event_counts(tmp_path):
    rl = RunLogger(tmp_path)
    rl.signal("EURUSD", "PRISM", side=1, conf=0.7)
    rl.entry("EURUSD", "PRISM", lot=0.1, price=1.10, ticket=42)
    rl.exit("EURUSD", "PRISM", reason="tp", price=1.11, pnl=0.01)
    rl.entry("GOLD", "GNN", lot=0.05, price=2050.0, ticket=43)
    rl.drift("warning", "DDM", metric=0.1)
    rl.flush(); rl.close()

    snap = snapshot_from_dir(tmp_path)
    assert snap.n_events == 5
    assert snap.by_kind["ENTRY_PLACED"] == 2
    assert snap.by_kind["EXIT_TRIGGERED"] == 1
    assert snap.by_symbol["EURUSD"] == 3   # signal + entry + exit
    assert snap.open_entries == 1          # 2 entries - 1 exit
    assert abs(snap.realized_pnl - 0.01) < 1e-9


def test_snapshot_handles_kill_and_promotion(tmp_path):
    rl = RunLogger(tmp_path)
    rl.kill(active=True, reason="manual_test")
    rl.promotion("EURUSD", "PRISM", "v17", promoted=True, reason="dm_pass")
    rl.flush(); rl.close()
    snap = snapshot_from_dir(tmp_path)
    assert snap.n_killed == 1
    assert snap.n_promotions == 1
    assert snap.last_kill is not None
    assert snap.last_kill["reason"] == "manual_test"


def test_snapshot_collects_errors(tmp_path):
    rl = RunLogger(tmp_path)
    rl.error("entry_path", "ValueError('bad lot')", symbol="EURUSD")
    rl.error("exit_path",  "RuntimeError('disconnect')")
    rl.flush(); rl.close()
    snap = snapshot_from_dir(tmp_path)
    assert len(snap.errors) == 2
    assert snap.errors[0]["where"] == "entry_path"
