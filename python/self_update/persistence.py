"""persistence.py — save/restore drift detector state across restarts.

Without persistence, every executor restart resets the DDM/PageHinkley
baselines, which silently makes drift detection blind for ~30 trades.
Persistence lets the system pick up exactly where it left off.

Usage:
    saver = StateSaver(path)
    saver.save({"ddm": ddm.__dict__, "ph": ph.__dict__, "kl": kl.__dict__})

    state = saver.load()
    if state:
        ddm.__dict__.update(state["ddm"])
        ph.__dict__.update(state["ph"])
        kl.__dict__.update(state["kl"])
"""

from __future__ import annotations

import dataclasses
import json
import os
from dataclasses import is_dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np

from .drift import DDMDetector, PageHinkleyDetector, KLDriftDetector


def _to_jsonable(obj: Any):
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(x) for x in obj]
    if isinstance(obj, dict):
        return {str(k): _to_jsonable(v) for k, v in obj.items()}
    if is_dataclass(obj):
        return {k: _to_jsonable(v) for k, v in dataclasses.asdict(obj).items()}
    if hasattr(obj, "__dict__"):
        return {k: _to_jsonable(v) for k, v in obj.__dict__.items()
                if not k.startswith("_")}
    return str(obj)


class StateSaver:
    """Tiny JSON-on-disk store with atomic write."""

    def __init__(self, path: str | Path):
        self.path = Path(path)

    def save(self, state: dict) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        tmp.write_text(json.dumps(_to_jsonable(state), indent=2))
        os.replace(tmp, self.path)

    def load(self) -> Optional[dict]:
        if not self.path.exists():
            return None
        try:
            return json.loads(self.path.read_text())
        except Exception:
            return None


def snapshot_drift_detectors(
    *,
    ddm: Optional[DDMDetector] = None,
    ph:  Optional[PageHinkleyDetector] = None,
    kl:  Optional[KLDriftDetector] = None,
) -> dict:
    out: dict = {}
    if ddm: out["ddm"] = _to_jsonable(ddm)
    if ph:  out["ph"]  = _to_jsonable(ph)
    if kl:  out["kl"]  = _to_jsonable(kl)
    return out


def restore_drift_detectors(
    state: dict,
    *,
    ddm: Optional[DDMDetector] = None,
    ph:  Optional[PageHinkleyDetector] = None,
    kl:  Optional[KLDriftDetector] = None,
) -> None:
    if ddm and "ddm" in state:
        for k, v in state["ddm"].items():
            if hasattr(ddm, k) and not k.startswith("_"):
                setattr(ddm, k, v)
    if ph and "ph" in state:
        for k, v in state["ph"].items():
            if hasattr(ph, k) and not k.startswith("_"):
                setattr(ph, k, v)
    if kl and "kl" in state:
        for k, v in state["kl"].items():
            if hasattr(kl, k) and not k.startswith("_"):
                setattr(kl, k, v)
        # KL keeps a buffer too — preserve it explicitly
        if "_buf" in state["kl"]:
            kl._buf = list(state["kl"]["_buf"])
