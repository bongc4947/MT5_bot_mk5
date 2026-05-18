"""Tests for drift-detector state persistence across restarts."""

from __future__ import annotations

from self_update.drift import DDMDetector, KLDriftDetector
from self_update.persistence import (
    StateSaver, snapshot_drift_detectors, restore_drift_detectors,
)


def test_state_saver_roundtrip(tmp_path):
    p = tmp_path / "state.json"
    saver = StateSaver(p)
    assert saver.load() is None
    saver.save({"a": 1, "b": [1, 2, 3]})
    state = saver.load()
    assert state == {"a": 1, "b": [1, 2, 3]}


def test_state_saver_handles_corrupt_file(tmp_path):
    p = tmp_path / "state.json"
    p.write_text("not json {{")
    saver = StateSaver(p)
    assert saver.load() is None


def test_drift_state_survives_restart(tmp_path):
    # Pre-restart: train DDM on some data
    ddm = DDMDetector(min_n=10)
    for i in range(50):
        ddm.update(int(i % 5 == 0))    # 20% error rate
    pre_n = ddm.n
    pre_p = ddm.p_min
    pre_err = ddm.err_count

    saver = StateSaver(tmp_path / "drift.json")
    saver.save(snapshot_drift_detectors(ddm=ddm))

    # Post-restart: fresh detector restored from disk
    ddm2 = DDMDetector(min_n=10)
    state = saver.load()
    assert state is not None
    restore_drift_detectors(state, ddm=ddm2)
    assert ddm2.n == pre_n
    assert ddm2.p_min == pre_p
    assert ddm2.err_count == pre_err


def test_kl_buffer_survives_restart(tmp_path):
    kl = KLDriftDetector(window_size=20, cur_size=5)
    for i in range(30):
        kl.update(0.5 + 0.01 * i)
    saver = StateSaver(tmp_path / "kl.json")
    saver.save(snapshot_drift_detectors(kl=kl))

    kl2 = KLDriftDetector(window_size=20, cur_size=5)
    restore_drift_detectors(saver.load(), kl=kl2)
    assert len(kl2._buf) == len(kl._buf)
