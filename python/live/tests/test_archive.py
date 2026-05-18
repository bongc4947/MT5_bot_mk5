"""Tests for archive.archive_current_live + list_archived_versions."""

from __future__ import annotations

import json

from live.archive import ModelLayout, archive_current_live, list_archived_versions


def _seed_live(layout: ModelLayout, agent: str, symbol: str, version: str):
    layout.ensure()
    onnx, meta = layout.live_files(agent, symbol)
    onnx.write_bytes(b"\x00\x01")
    meta.write_text(json.dumps({"version": version, "val_acc": 0.55}))


def test_archive_current_live_copies_with_version(tmp_path):
    layout = ModelLayout(live_dir=tmp_path / "live",
                         candidates_dir=tmp_path / "cand",
                         archive_dir=tmp_path / "arc")
    _seed_live(layout, "PRISM", "EURUSD", "v17")
    v = archive_current_live(layout, agent="PRISM", symbol="EURUSD")
    assert v == "v17"
    arc_onnx, arc_meta = layout.archive_files("PRISM", "EURUSD", "v17")
    assert arc_onnx.exists() and arc_meta.exists()


def test_archive_returns_none_when_no_live(tmp_path):
    layout = ModelLayout(live_dir=tmp_path / "live",
                         candidates_dir=tmp_path / "cand",
                         archive_dir=tmp_path / "arc")
    layout.ensure()
    assert archive_current_live(layout, agent="X", symbol="Y") is None


def test_list_archived_versions_sorted(tmp_path):
    layout = ModelLayout(live_dir=tmp_path / "live",
                         candidates_dir=tmp_path / "cand",
                         archive_dir=tmp_path / "arc")
    layout.ensure()
    for v in ("v01", "v05", "v03"):
        a_onnx, a_meta = layout.archive_files("PRISM", "EURUSD", v)
        a_onnx.write_bytes(b"\x00")
        a_meta.write_text(json.dumps({"version": v}))
    versions = list_archived_versions(layout, agent="PRISM", symbol="EURUSD")
    assert versions == ["v01", "v03", "v05"]
