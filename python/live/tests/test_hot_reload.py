"""Tests for HotReloadableSession + atomic_write_onnx + StubSession."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pytest

from live.hot_reload import HotReloadableSession, atomic_write_onnx
from live.onnx_session import StubSession, _sigmoid_if_logit


def test_stub_session_infer():
    s = StubSession(lambda x: np.array([0.7]))
    res = s.infer(np.zeros(10))
    assert res.point[0] == 0.7
    assert res.uncertainty is None


def test_stub_session_mc_uncertainty_zero_for_deterministic():
    s = StubSession(lambda x: np.array([0.5]))
    res = s.infer_mc(np.zeros(10), n_passes=10)
    assert res.uncertainty == 0.0


def test_stub_session_mc_uncertainty_nonzero_for_noisy():
    rng = np.random.default_rng(0)
    s = StubSession(lambda x: np.array([0.5 + 0.1 * rng.standard_normal()]))
    res = s.infer_mc(np.zeros(10), n_passes=20)
    assert res.uncertainty > 0.0


def test_sigmoid_if_logit_passthrough():
    """If values are in [0,1], pass through; if outside, apply sigmoid."""
    p = np.array([0.1, 0.5, 0.9])
    np.testing.assert_array_almost_equal(_sigmoid_if_logit(p), p)
    logits = np.array([-3.0, 0.0, 3.0])
    out = _sigmoid_if_logit(logits)
    assert (out > 0).all() and (out < 1).all()


def test_hot_reload_no_change_returns_false(tmp_path):
    p = tmp_path / "model.bin"
    p.write_bytes(b"a")
    sess = HotReloadableSession(p, factory=lambda path: StubSession(lambda x: np.array([0.5])))
    assert sess.maybe_reload() is False


def test_hot_reload_picks_up_mtime_change(tmp_path):
    p = tmp_path / "model.bin"
    p.write_bytes(b"a")
    counter = {"n": 0}
    def factory(path):
        counter["n"] += 1
        return StubSession(lambda x: np.array([0.1 * counter["n"]]))
    sess = HotReloadableSession(p, factory=factory)
    assert counter["n"] == 1
    # Force mtime change
    time.sleep(0.01)
    p.write_bytes(b"b")
    os_changed = sess.maybe_reload()
    assert os_changed is True
    assert sess.stats.n_reloads == 1
    res = sess.run(np.zeros(1))
    assert abs(res.point[0] - 0.2) < 1e-9


def test_hot_reload_keeps_old_session_on_factory_error(tmp_path):
    p = tmp_path / "model.bin"
    p.write_bytes(b"a")
    state = {"first": True}
    def factory(path):
        if state["first"]:
            state["first"] = False
            return StubSession(lambda x: np.array([0.42]))
        raise RuntimeError("simulated corrupt model")
    sess = HotReloadableSession(p, factory=factory)
    time.sleep(0.01)
    p.write_bytes(b"b")
    ok = sess.maybe_reload()
    assert ok is False
    assert sess.stats.n_failed == 1
    # Previous session still works
    res = sess.run(np.zeros(1))
    assert abs(res.point[0] - 0.42) < 1e-9


def test_atomic_write_onnx_ends_at_target(tmp_path):
    target = tmp_path / "subdir" / "model.onnx"
    atomic_write_onnx(target, b"\x01\x02\x03")
    assert target.exists()
    assert target.read_bytes() == b"\x01\x02\x03"
    # No leftover .tmp
    assert not (target.parent / "model.onnx.tmp").exists()
