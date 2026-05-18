"""quantagent_bridge.py — caged adapter around third_party/quantagent.

QuantAgent (LangGraph multi-agent stack) is treated as an off-hot-path
*advisor*. It receives a window of OHLC bars from MT5, runs the
Indicator / Pattern / Trend / Decision agent chain, and returns an
`AdvisorSignal` (or None).

The bridge enforces every mk5 guardrail QuantAgent does not enforce itself:
  * MT5 is the only data source — no yfinance, no tvdatafeed
  * Rate-limited per symbol (default: 1 call / 900 s)
  * Kill-switch honoured before the LLM is ever called
  * LLM errors are swallowed and logged — they NEVER raise into the
    live loop
  * Output is parsed to a typed dataclass; free-text answers and
    malformed JSON return None

Provider defaults: Anthropic Claude Haiku 4.5
(`claude-haiku-4-5-20251001`), vision-capable, cheapest viable model
for the chart-image agents.
"""

from __future__ import annotations

import json
import logging
import re
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np

# Path-inject third_party/quantagent so its bare imports
# (`from default_config import ...`) resolve. Lazy: only happens when
# the QuantAgent stack is actually constructed.
_QUANTAGENT_DIR = (
    Path(__file__).resolve().parents[2] / "third_party" / "quantagent"
)

# kill switch — same file marker the supervisor honours
from ops.kill_switch import is_killed, DEFAULT_KILL_PATH  # noqa: E402

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------- types

@dataclass(frozen=True)
class AdvisorSignal:
    """A prior from an off-hot-path advisor. Never a position."""
    symbol:        str
    direction:     int          # +1 long, -1 short, 0 neutral (rare)
    confidence:    float        # [0, 1]; mapped from rr if not provided
    forecast_bars: int          # how many bars ahead the prior is for
    rr:            float        # risk:reward suggestion from the agent
    justification: str          # short LLM rationale, persisted to JSONL
    ts_unix:       float        # when the call returned
    raw:           dict = field(default_factory=dict, repr=False)


@dataclass
class QuantAgentConfig:
    # Provider — defaults align with CLAUDE.md guidance (Haiku 4.5)
    agent_llm_provider:    str   = "anthropic"
    agent_llm_model:       str   = "claude-haiku-4-5-20251001"
    graph_llm_provider:    str   = "anthropic"
    graph_llm_model:       str   = "claude-haiku-4-5-20251001"
    agent_llm_temperature: float = 0.1
    graph_llm_temperature: float = 0.1
    anthropic_api_key:     Optional[str] = None    # falls back to env var

    # Bridge behaviour
    rate_limit_s:          float = 900.0           # per-symbol cooldown
    n_bars:                int   = 30              # QuantAgent expects ~30
    time_frame:            str   = "M5"            # passed into prompts
    kill_switch_path:      Path  = DEFAULT_KILL_PATH

    def to_quantagent_config(self) -> dict:
        """Subset that gets handed to TradingGraph()."""
        d: dict[str, Any] = {
            "agent_llm_provider":    self.agent_llm_provider,
            "agent_llm_model":       self.agent_llm_model,
            "graph_llm_provider":    self.graph_llm_provider,
            "graph_llm_model":       self.graph_llm_model,
            "agent_llm_temperature": self.agent_llm_temperature,
            "graph_llm_temperature": self.graph_llm_temperature,
        }
        if self.anthropic_api_key:
            d["anthropic_api_key"] = self.anthropic_api_key
        return d


# ---------------------------------------------------------------- helpers

def bars_to_kline_dict(rates: Any, n_bars: Optional[int] = None) -> dict:
    """Convert MT5-style bars to the dict shape QuantAgent's tools expect.

    Accepts:
      * numpy structured array from `mt5.copy_rates_*`
        (fields: time, open, high, low, close, tick_volume, ...)
      * pandas DataFrame with lowercase OHLCV columns
      * dict already in the right shape (pass-through)

    Returns:
      dict with capitalized keys QuantAgent's TA-Lib tools index by:
      {"Open": [...], "High": [...], "Low": [...], "Close": [...], "Volume": [...]}
    """
    # dict pass-through
    if isinstance(rates, dict) and "Close" in rates:
        return rates

    # structured numpy array
    if isinstance(rates, np.ndarray) and rates.dtype.names:
        if n_bars is not None:
            rates = rates[-n_bars:]
        vol_key = "tick_volume" if "tick_volume" in rates.dtype.names else (
            "volume" if "volume" in rates.dtype.names else None
        )
        out = {
            "Open":  [float(r["open"])  for r in rates],
            "High":  [float(r["high"])  for r in rates],
            "Low":   [float(r["low"])   for r in rates],
            "Close": [float(r["close"]) for r in rates],
        }
        if vol_key is not None:
            out["Volume"] = [float(r[vol_key]) for r in rates]
        return out

    # pandas-shaped: duck-type, avoid hard import
    if hasattr(rates, "to_dict") and hasattr(rates, "columns"):
        df = rates if n_bars is None else rates.tail(n_bars)
        cols = {c.lower(): c for c in df.columns}
        def col(name: str) -> list:
            src = cols.get(name) or cols.get(name.lower())
            if src is None:
                return []
            return [float(x) for x in df[src].tolist()]
        out = {
            "Open":  col("open"),
            "High":  col("high"),
            "Low":   col("low"),
            "Close": col("close"),
        }
        vol = col("tick_volume") or col("volume")
        if vol:
            out["Volume"] = vol
        return out

    raise TypeError(f"unsupported bars input: {type(rates)!r}")


_JSON_FENCE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)
_JSON_RAW   = re.compile(r"\{[^{}]*\"decision\"[^{}]*\}", re.DOTALL)


def _parse_decision(text: str) -> Optional[dict]:
    """Pull the decision JSON out of an LLM free-text response.

    QuantAgent's prompt asks for fenced JSON but Claude occasionally
    emits trailing commentary or omits the fence. Try fenced first,
    then any decision-shaped object.
    """
    if not text:
        return None
    for rx in (_JSON_FENCE, _JSON_RAW):
        m = rx.search(text)
        if not m:
            continue
        blob = m.group(1) if rx is _JSON_FENCE else m.group(0)
        # The QuantAgent prompt's example includes a trailing comma which
        # is invalid JSON; tolerate it.
        blob = re.sub(r",\s*}", "}", blob)
        try:
            return json.loads(blob)
        except json.JSONDecodeError:
            continue
    return None


def _direction_from(decision: str) -> int:
    if not decision:
        return 0
    s = decision.strip().upper()
    if "LONG" in s or s == "BUY":
        return 1
    if "SHORT" in s or s == "SELL":
        return -1
    return 0


def _confidence_from_rr(rr: float) -> float:
    """QuantAgent emits rr in [1.2, 1.8]; map linearly to [0.4, 0.8]."""
    try:
        f = float(rr)
    except (TypeError, ValueError):
        return 0.5
    f = max(1.2, min(1.8, f))
    return 0.4 + (f - 1.2) / (1.8 - 1.2) * 0.4


# --------------------------------------------------------------- advisor

class QuantAgentAdvisor:
    """Thread-safe wrapper around QuantAgent's TradingGraph.

    Hot path:
        sig = advisor.maybe_consult(symbol, rates)
        # sig is AdvisorSignal or None — supervisor decides what to do

    The advisor never raises into the live loop. On LLM error, missing
    API key, kill switch, rate-limit hit, or malformed JSON it returns
    None and logs.
    """

    def __init__(
        self,
        cfg: Optional[QuantAgentConfig] = None,
        *,
        graph: Any = None,        # inject a stub graph for tests
        clock: Callable[[], float] = time.time,
    ):
        self.cfg = cfg or QuantAgentConfig()
        self._graph = graph       # may be None until first real consult
        self._clock = clock
        self._last_call_ts: dict[str, float] = {}
        self._last_signal:  dict[str, AdvisorSignal] = {}
        self._lock = threading.RLock()

    # -- public API ----------------------------------------------------

    def maybe_consult(self, symbol: str, rates: Any) -> Optional[AdvisorSignal]:
        """Return a fresh signal, the cached signal, or None.

        Honours kill switch and per-symbol rate limit. Bars are converted
        to QuantAgent kline shape internally.
        """
        if is_killed(path=self.cfg.kill_switch_path):
            log.debug("quantagent: kill switch active, skipping %s", symbol)
            return None

        now = self._clock()
        with self._lock:
            last_ts = self._last_call_ts.get(symbol, 0.0)
            if (now - last_ts) < self.cfg.rate_limit_s:
                # serve from cache; may be None if last attempt failed
                return self._last_signal.get(symbol)

            # mark *before* the call so a slow LLM doesn't get hit twice
            self._last_call_ts[symbol] = now

        try:
            kline = bars_to_kline_dict(rates, n_bars=self.cfg.n_bars)
        except Exception as e:
            log.warning("quantagent: bars conversion failed for %s: %s", symbol, e)
            return None

        sig = self._invoke(symbol, kline)
        with self._lock:
            if sig is not None:
                self._last_signal[symbol] = sig
        return sig

    def clear_cache(self) -> None:
        with self._lock:
            self._last_call_ts.clear()
            self._last_signal.clear()

    # -- internals -----------------------------------------------------

    def _ensure_graph(self) -> Any:
        if self._graph is not None:
            return self._graph
        # Path-inject and import lazily — keeps the bridge importable
        # without langchain/talib installed (tests, CI).
        if str(_QUANTAGENT_DIR) not in sys.path:
            sys.path.insert(0, str(_QUANTAGENT_DIR))
        from trading_graph import TradingGraph  # type: ignore
        self._graph = TradingGraph(config=self.cfg.to_quantagent_config())
        return self._graph

    def _invoke(self, symbol: str, kline: dict) -> Optional[AdvisorSignal]:
        try:
            tg = self._ensure_graph()
        except Exception as e:
            log.warning("quantagent: graph init failed: %s", e)
            return None

        initial_state = {
            "kline_data": kline,
            "time_frame": self.cfg.time_frame,
            "stock_name": symbol,
            "messages":   [],
        }
        try:
            final_state = tg.graph.invoke(initial_state)
        except Exception as e:
            log.warning("quantagent: invoke failed for %s: %s", symbol, e)
            return None

        text = final_state.get("final_trade_decision") if isinstance(final_state, dict) else None
        decision = _parse_decision(text or "")
        if not decision:
            log.info("quantagent: no parseable decision for %s", symbol)
            return None

        direction = _direction_from(str(decision.get("decision", "")))
        if direction == 0:
            return None

        rr_raw = decision.get("risk_reward_ratio", 1.5)
        try:
            rr = float(rr_raw)
        except (TypeError, ValueError):
            rr = 1.5

        # forecast_horizon arrives as free text like "Predicting next 3 candlesticks"
        fh = decision.get("forecast_horizon", "")
        m = re.search(r"\b(\d+)\b", str(fh))
        fbars = int(m.group(1)) if m else 1

        return AdvisorSignal(
            symbol=symbol,
            direction=direction,
            confidence=_confidence_from_rr(rr),
            forecast_bars=max(1, fbars),
            rr=rr,
            justification=str(decision.get("justification", ""))[:512],
            ts_unix=self._clock(),
            raw=decision,
        )
