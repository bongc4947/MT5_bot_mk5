"""archive.py — versioned model artifact storage for force-promote/demote.

When a candidate model is promoted, the previous live model is archived
under its version tag so a future force-demote can restore it.

Layout:
    models/live/        HYDRA4_{AGENT}_{SYMBOL}_dir_det.onnx
                        HYDRA4_{AGENT}_{SYMBOL}_meta.json
    models/candidates/  HYDRA4_{AGENT}_{SYMBOL}_dir_det_{version}.onnx
                        HYDRA4_{AGENT}_{SYMBOL}_meta_{version}.json
    models/archive/     HYDRA4_{AGENT}_{SYMBOL}_dir_det_{version}.onnx
                        HYDRA4_{AGENT}_{SYMBOL}_meta_{version}.json
"""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Optional


@dataclass(frozen=True)
class ModelLayout:
    live_dir:        Path
    candidates_dir:  Path
    archive_dir:     Path

    def ensure(self) -> None:
        for d in (self.live_dir, self.candidates_dir, self.archive_dir):
            d.mkdir(parents=True, exist_ok=True)

    def live_files(self, agent: str, symbol: str) -> tuple[Path, Path]:
        return (self.live_dir / f"HYDRA4_{agent}_{symbol}_dir_det.onnx",
                self.live_dir / f"HYDRA4_{agent}_{symbol}_meta.json")

    def candidate_files(self, agent: str, symbol: str, version: str) -> tuple[Path, Path]:
        return (self.candidates_dir / f"HYDRA4_{agent}_{symbol}_dir_det_{version}.onnx",
                self.candidates_dir / f"HYDRA4_{agent}_{symbol}_meta_{version}.json")

    def archive_files(self, agent: str, symbol: str, version: str) -> tuple[Path, Path]:
        return (self.archive_dir / f"HYDRA4_{agent}_{symbol}_dir_det_{version}.onnx",
                self.archive_dir / f"HYDRA4_{agent}_{symbol}_meta_{version}.json")


def archive_current_live(layout: ModelLayout, *, agent: str, symbol: str) -> Optional[str]:
    """Snapshot the current live model into archive_dir under its meta version.
    Returns the version string archived, or None if no current live model exists."""
    layout.ensure()
    live_onnx, live_meta = layout.live_files(agent, symbol)
    if not (live_onnx.exists() and live_meta.exists()):
        return None
    try:
        version = json.loads(live_meta.read_text()).get("version", "unknown")
    except Exception:
        version = "unknown"
    arc_onnx, arc_meta = layout.archive_files(agent, symbol, str(version))
    arc_onnx.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(live_onnx, arc_onnx)
    shutil.copy2(live_meta, arc_meta)
    return str(version)


def list_archived_versions(layout: ModelLayout, *, agent: str, symbol: str) -> list[str]:
    prefix = f"HYDRA4_{agent}_{symbol}_dir_det_"
    suffix = ".onnx"
    out: list[str] = []
    for p in sorted(layout.archive_dir.glob(f"{prefix}*{suffix}")):
        out.append(p.name[len(prefix):-len(suffix)])
    return out
