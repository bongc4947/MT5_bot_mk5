"""onnx_session.py — onnxruntime wrapper with optional MC-Dropout T=20.

Why a wrapper:
- Soft dependency on `onnxruntime` (not installed in CI / test env)
- Single .run() interface across direction / exec / modify models
- MC-Dropout: when the ONNX was exported with dropout active, run T=20 forward
  passes and return mean + epistemic uncertainty (std of sigmoid outputs)
- Used by hot_reload.HotReloadableSession for the atomic-swap layer

If `onnxruntime` is not installed, the class still imports — every method
raises a clear RuntimeError on use. This keeps `pytest -k 'not onnx'` clean.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

try:
    import onnxruntime as ort   # type: ignore
    HAS_ORT = True
except Exception:
    ort = None
    HAS_ORT = False


@dataclass
class InferenceResult:
    point:        np.ndarray            # mean of T forward passes (or single shot)
    uncertainty:  Optional[float]       # std of T outputs; None for deterministic models
    n_passes:     int


class OnnxSession:
    """Single-input single-output ONNX session.

    Args:
        path:   ONNX file
        providers: OnnxRuntime execution providers (None = default chain)
        input_name: override if model has non-standard input name
    """

    def __init__(self, path: str | Path, *, providers=None, input_name: Optional[str] = None):
        if not HAS_ORT:
            raise RuntimeError("onnxruntime not installed; cannot construct OnnxSession")
        self.path = str(path)
        self._sess = ort.InferenceSession(self.path, providers=providers or ["CPUExecutionProvider"])
        if input_name is None:
            input_name = self._sess.get_inputs()[0].name
        self.input_name = input_name
        self.output_name = self._sess.get_outputs()[0].name

    def infer(self, x: np.ndarray) -> InferenceResult:
        """Single deterministic forward pass."""
        out = self._sess.run([self.output_name], {self.input_name: x.astype(np.float32)})[0]
        return InferenceResult(point=out, uncertainty=None, n_passes=1)

    def infer_mc(self, x: np.ndarray, *, n_passes: int = 20) -> InferenceResult:
        """T forward passes (model must have dropout active in graph).

        Returns mean of sigmoid(logits) and std as epistemic uncertainty.
        """
        if n_passes < 1:
            raise ValueError("n_passes must be >= 1")
        x32 = x.astype(np.float32)
        outs = []
        for _ in range(n_passes):
            o = self._sess.run([self.output_name], {self.input_name: x32})[0]
            # If output looks like a logit, squash; otherwise pass through
            outs.append(_sigmoid_if_logit(o))
        stack = np.stack(outs, axis=0)        # (T, B, ...)
        mean = stack.mean(axis=0)
        std = float(stack.std(axis=0).mean()) if n_passes > 1 else 0.0
        return InferenceResult(point=mean, uncertainty=std, n_passes=n_passes)


def _sigmoid_if_logit(arr: np.ndarray) -> np.ndarray:
    # Heuristic: if any value falls outside [0, 1.5], treat the array as logits.
    if arr.size == 0:
        return arr
    if (arr.min() < -0.001) or (arr.max() > 1.001):
        return 1.0 / (1.0 + np.exp(-arr.astype(np.float64))).astype(arr.dtype)
    return arr


# -----------------------------------------------------------------------------
# Test-only synthetic session (no onnxruntime needed)
# -----------------------------------------------------------------------------

class StubSession:
    """In-memory stand-in for OnnxSession. Used in tests + supervisor stubs.

    Wraps any callable `predict(x: np.ndarray) -> np.ndarray`.
    """

    def __init__(self, predict_fn, *, name: str = "stub"):
        self.predict_fn = predict_fn
        self.name = name

    def infer(self, x: np.ndarray) -> InferenceResult:
        out = self.predict_fn(x)
        return InferenceResult(point=np.asarray(out), uncertainty=None, n_passes=1)

    def infer_mc(self, x: np.ndarray, *, n_passes: int = 20) -> InferenceResult:
        outs = [_sigmoid_if_logit(np.asarray(self.predict_fn(x))) for _ in range(n_passes)]
        stack = np.stack(outs, axis=0)
        return InferenceResult(point=stack.mean(axis=0),
                               uncertainty=float(stack.std(axis=0).mean()) if n_passes > 1 else 0.0,
                               n_passes=n_passes)
