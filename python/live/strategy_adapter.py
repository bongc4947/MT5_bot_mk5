"""strategy_adapter.py — wrap a HotReloadableSession into a `signal_provider`.

Bridges:
    bar_provider(symbol)  ──►  feature_encoder.encode  ──►  ONNX inference
                                                                  │
                                       confidence + uncertainty   ▼
                                                            Signal | None

Caller-controlled:
    confidence threshold, uncertainty threshold, SL/TP rule, side rule.

The output `signal_provider` slot fits LiveSupervisor exactly:
    sup = LiveSupervisor(..., signal_provider=adapter.as_signal_provider(), ...)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np
import pandas as pd

from eval.simulator import Signal
from .feature_encoder import FeatureEncoder
from .hot_reload import HotReloadableSession


@dataclass
class AdapterConfig:
    symbol:                 str
    confidence_threshold:   float = 0.60
    uncertainty_threshold:  float = 0.15
    sl_atr_mult:            float = 1.0
    tp_atr_mult:            float = 2.0
    bars_for_inference:     int = 500
    use_mc_dropout:         bool = True
    mc_passes:              int = 20


class StrategyAdapter:
    """Composes session + encoder into a per-tick signal generator."""

    def __init__(
        self,
        config:           AdapterConfig,
        session:          HotReloadableSession,
        bar_provider:     Callable[[str], dict],
        encoder:          Optional[FeatureEncoder] = None,
        cross_assets_provider: Optional[Callable[[], dict[str, pd.DataFrame]]] = None,
    ):
        self.cfg = config
        self.session = session
        self.bar_provider = bar_provider
        self.encoder = encoder or FeatureEncoder()
        self.cross_assets_provider = cross_assets_provider or (lambda: {})
        self._last_p_dir: float = 0.5
        self._last_uncertainty: float = float("nan")

    @property
    def last_p_dir(self) -> float:
        return self._last_p_dir

    def maybe_signal(self) -> Optional[Signal]:
        # Pick up new ONNX if exporter just dropped one in
        self.session.maybe_reload()

        bar = self.bar_provider(self.cfg.symbol)
        if not bar or "close" not in bar:
            return None
        rates = bar.get("rates")
        if rates is not None:
            df = pd.DataFrame(rates)
            tf_bars = {"m5": df.rename(columns={"open": "open", "high": "high",
                                                "low": "low", "close": "close"})}
        else:
            # Single-bar fallback — encoder still works (returns mostly zeros)
            tf_bars = {"m5": pd.DataFrame([{
                "open": bar.get("open", bar["close"]), "high": bar["high"],
                "low": bar["low"], "close": bar["close"],
            }])}
        feats = self.encoder.encode(tf_bars,
                                    cross_assets=self.cross_assets_provider())
        x = feats.reshape(1, -1)

        if self.cfg.use_mc_dropout:
            res = self.session.run_mc(x, n_passes=self.cfg.mc_passes)
            p = float(np.asarray(res.point).reshape(-1)[0])
            unc = float(res.uncertainty if res.uncertainty is not None else 0.0)
        else:
            res = self.session.run(x)
            p = float(np.asarray(res.point).reshape(-1)[0])
            unc = float("nan")

        self._last_p_dir = p
        self._last_uncertainty = unc

        # Reject on uncertainty
        if not np.isnan(unc) and unc > self.cfg.uncertainty_threshold:
            return None
        # Reject on confidence (model is undecided in either direction)
        margin = abs(p - 0.5)
        conf = 0.5 + margin
        if conf < self.cfg.confidence_threshold:
            return None

        side = 1 if p >= 0.5 else -1
        atr = float(bar.get("atr14", 0.0))
        if atr <= 0:
            return None
        close = float(bar["close"])
        if side > 0:
            sl = close - self.cfg.sl_atr_mult * atr
            tp = close + self.cfg.tp_atr_mult * atr
        else:
            sl = close + self.cfg.sl_atr_mult * atr
            tp = close - self.cfg.tp_atr_mult * atr
        rr = self.cfg.tp_atr_mult / max(1e-9, self.cfg.sl_atr_mult)
        return Signal(bar_idx=0, symbol=self.cfg.symbol, side=side,
                      confidence=conf, rr=rr, sl_price=sl, tp_price=tp,
                      extras={"p_dir_now": p, "uncertainty": unc})

    def as_signal_provider(self) -> Callable[[], list[Signal]]:
        """Returns a zero-arg callable matching LiveSupervisor's contract."""
        def _provider() -> list[Signal]:
            sig = self.maybe_signal()
            return [sig] if sig is not None else []
        return _provider
