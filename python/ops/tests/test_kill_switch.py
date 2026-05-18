"""Tests for kill_switch + run_logger + force_promote."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from ops.kill_switch import set_kill, clear_kill, is_killed, get_state
from ops.run_logger import RunLogger, read_events
from ops.force_promote import force_promote, force_demote


# ---- kill switch -----------------------------------------------------------

def test_kill_switch_set_and_clear(tmp_path):
    p = tmp_path / "kill.json"
    assert not is_killed(path=p)
    state = set_kill("test_reason", path=p)
    assert state.active
    assert is_killed(path=p)
    s = get_state(path=p)
    assert s is not None and s.reason == "test_reason"
    cleared = clear_kill(path=p)
    assert cleared
    assert not is_killed(path=p)


def test_kill_switch_clear_when_already_clear(tmp_path):
    p = tmp_path / "kill.json"
    assert not clear_kill(path=p)


# ---- run logger ------------------------------------------------------------

def test_run_logger_appends_jsonl(tmp_path):
    rl = RunLogger(tmp_path)
    rl.signal("EURUSD", "PRISM", side=1, conf=0.7)
    rl.entry("EURUSD", "PRISM", lot=0.1, price=1.10, ticket=42)
    rl.exit("EURUSD", "PRISM", reason="tp", price=1.11, pnl=0.01)
    rl.drift("warning", "DDM", metric=0.123)
    rl.flush()
    rl.close()
    files = list(tmp_path.glob("events_*.jsonl"))
    assert len(files) == 1
    events = read_events(files[0])
    assert len(events) == 4
    kinds = [e.kind for e in events]
    assert kinds == ["SIGNAL_RECEIVED", "ENTRY_PLACED", "EXIT_TRIGGERED", "DRIFT_FIRED"]


def test_run_logger_context_manager(tmp_path):
    with RunLogger(tmp_path) as rl:
        rl.error("test_path", "Exception('oops')")
    files = list(tmp_path.glob("events_*.jsonl"))
    assert len(files) == 1
    events = read_events(files[0])
    assert events[0].kind == "ERROR"


# ---- force promote / demote ------------------------------------------------

def _make_dummy_artifacts(d: Path, agent: str, symbol: str, version: str):
    d.mkdir(parents=True, exist_ok=True)
    (d / f"HYDRA4_{agent}_{symbol}_dir_det_{version}.onnx").write_bytes(b"\x00\x01\x02")
    (d / f"HYDRA4_{agent}_{symbol}_meta_{version}.json").write_text(
        json.dumps({"version": version, "val_acc": 0.55})
    )


def test_force_promote_copies_files_and_audits(tmp_path):
    cand = tmp_path / "candidates"
    live = tmp_path / "live"
    audit = tmp_path / "audit"
    _make_dummy_artifacts(cand, "PRISM", "EURUSD", "v17")
    rec = force_promote(symbol="EURUSD", agent="PRISM", version="v17",
                        reason="test", candidates_dir=cand,
                        live_dir=live, audit_dir=audit)
    assert (live / "HYDRA4_PRISM_EURUSD_dir_det.onnx").exists()
    assert (live / "HYDRA4_PRISM_EURUSD_meta.json").exists()
    audit_files = list(audit.glob("*_PRISM_force_promote.json"))
    assert len(audit_files) == 1
    assert rec.action == "force_promote"


def test_force_promote_missing_artifact_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        force_promote(symbol="EURUSD", agent="PRISM", version="v99",
                      reason="test",
                      candidates_dir=tmp_path / "candidates",
                      live_dir=tmp_path / "live",
                      audit_dir=tmp_path / "audit")


def test_force_demote_restores_archived(tmp_path):
    archive = tmp_path / "archive"
    live = tmp_path / "live"
    audit = tmp_path / "audit"
    _make_dummy_artifacts(archive, "PRISM", "EURUSD", "v16")
    rec = force_demote(symbol="EURUSD", agent="PRISM", version="v16",
                       reason="rollback", archive_dir=archive,
                       live_dir=live, audit_dir=audit)
    assert (live / "HYDRA4_PRISM_EURUSD_dir_det.onnx").exists()
    assert rec.action == "force_demote"
