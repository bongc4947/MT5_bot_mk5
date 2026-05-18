"""Smoke tests for the QuantAgent bridge.

These tests never construct the real LangGraph — they inject a stub
`graph` so QuantAgent / langchain / talib are not required to run.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from advisors.quantagent_bridge import (
    AdvisorSignal,
    QuantAgentAdvisor,
    QuantAgentConfig,
    bars_to_kline_dict,
    _parse_decision,
    _direction_from,
    _confidence_from_rr,
)


# ----------------------------------------------------------------- stubs

class _StubGraph:
    """Minimal duck-type for TradingGraph: `.graph.invoke(state) -> dict`."""

    def __init__(self, payload: str):
        self._payload = payload
        self.calls: list[dict] = []

        outer = self

        class _Inner:
            def invoke(self, state):
                outer.calls.append(state)
                return {"final_trade_decision": outer._payload}

        self.graph = _Inner()


def _mt5_rates(n: int = 30) -> np.ndarray:
    """Build a structured array shaped like `mt5.copy_rates_from_pos`."""
    dt = np.dtype([
        ("time", "i8"), ("open", "f8"), ("high", "f8"),
        ("low", "f8"), ("close", "f8"), ("tick_volume", "i8"),
    ])
    arr = np.zeros(n, dtype=dt)
    base = 1.1000
    for i in range(n):
        c = base + 0.0001 * i
        arr[i] = (1700000000 + i * 300, c - 0.0002, c + 0.0003,
                  c - 0.0004, c, 100 + i)
    return arr


# ----------------------------------------------------- bars_to_kline_dict

def test_bars_to_kline_from_mt5_structured_array():
    rates = _mt5_rates(40)
    k = bars_to_kline_dict(rates, n_bars=30)
    assert set(k.keys()) >= {"Open", "High", "Low", "Close", "Volume"}
    assert len(k["Close"]) == 30
    # last close should be the last array element
    assert k["Close"][-1] == pytest.approx(float(rates[-1]["close"]))


def test_bars_to_kline_passes_through_dict():
    src = {"Open": [1.0], "High": [1.1], "Low": [0.9], "Close": [1.05]}
    assert bars_to_kline_dict(src) is src


def test_bars_to_kline_rejects_garbage():
    with pytest.raises(TypeError):
        bars_to_kline_dict(42)


# --------------------------------------------------------- decision parser

def test_parse_decision_fenced_json():
    text = """
    Here is my answer.

    ```json
    {
        "forecast_horizon": "Predicting next 3 candlesticks",
        "decision": "LONG",
        "justification": "MACD cross + ascending support",
        "risk_reward_ratio": 1.5,
    }
    ```
    """
    d = _parse_decision(text)
    assert d is not None
    assert d["decision"] == "LONG"
    assert d["risk_reward_ratio"] == 1.5


def test_parse_decision_raw_object():
    text = '{"decision": "SHORT", "risk_reward_ratio": "1.3", "justification": "x"}'
    d = _parse_decision(text)
    assert d and d["decision"] == "SHORT"


def test_parse_decision_garbage_returns_none():
    assert _parse_decision("no decision here") is None
    assert _parse_decision("") is None


def test_direction_mapping():
    assert _direction_from("LONG") == 1
    assert _direction_from("SHORT") == -1
    assert _direction_from("HOLD") == 0
    assert _direction_from("") == 0


def test_confidence_from_rr_bounds():
    assert _confidence_from_rr(1.2) == pytest.approx(0.4)
    assert _confidence_from_rr(1.8) == pytest.approx(0.8)
    assert _confidence_from_rr(2.5) == pytest.approx(0.8)
    assert _confidence_from_rr("garbage") == pytest.approx(0.5)


# -------------------------------------------------------- advisor flow

def test_advisor_consult_returns_signal():
    payload = json.dumps({
        "forecast_horizon": "Predicting next 1 candlestick",
        "decision": "LONG",
        "justification": "test",
        "risk_reward_ratio": 1.5,
    })
    adv = QuantAgentAdvisor(graph=_StubGraph(payload))
    sig = adv.maybe_consult("EURUSD", _mt5_rates(30))
    assert isinstance(sig, AdvisorSignal)
    assert sig.symbol == "EURUSD"
    assert sig.direction == 1
    assert sig.rr == 1.5
    assert 0.4 <= sig.confidence <= 0.8


def test_advisor_rate_limit_serves_cache():
    payload = json.dumps({
        "decision": "SHORT", "risk_reward_ratio": 1.4, "justification": "x",
        "forecast_horizon": "1",
    })
    stub = _StubGraph(payload)
    cfg = QuantAgentConfig(rate_limit_s=10_000)
    adv = QuantAgentAdvisor(cfg, graph=stub)

    a = adv.maybe_consult("EURUSD", _mt5_rates(30))
    b = adv.maybe_consult("EURUSD", _mt5_rates(30))
    assert a is b                    # same cached object
    assert len(stub.calls) == 1      # LLM only called once


def test_advisor_rate_limit_releases_after_window():
    payload = json.dumps({
        "decision": "LONG", "risk_reward_ratio": 1.5, "justification": "x",
        "forecast_horizon": "1",
    })
    stub = _StubGraph(payload)
    t = {"now": 1000.0}
    cfg = QuantAgentConfig(rate_limit_s=60)
    adv = QuantAgentAdvisor(cfg, graph=stub, clock=lambda: t["now"])

    adv.maybe_consult("EURUSD", _mt5_rates(30))
    t["now"] += 30                    # inside window
    adv.maybe_consult("EURUSD", _mt5_rates(30))
    assert len(stub.calls) == 1
    t["now"] += 60                    # past window
    adv.maybe_consult("EURUSD", _mt5_rates(30))
    assert len(stub.calls) == 2


def test_advisor_unparseable_decision_returns_none():
    adv = QuantAgentAdvisor(graph=_StubGraph("hold and pray"))
    assert adv.maybe_consult("EURUSD", _mt5_rates(30)) is None


def test_advisor_invoke_exception_returns_none():
    class Boom:
        class graph:
            @staticmethod
            def invoke(_): raise RuntimeError("LLM is down")
    adv = QuantAgentAdvisor(graph=Boom())
    assert adv.maybe_consult("EURUSD", _mt5_rates(30)) is None


def test_advisor_kill_switch_blocks_consult(tmp_path: Path):
    kill = tmp_path / "kill.json"
    kill.write_text('{"active": true, "reason": "test",'
                    ' "set_at_unix": 0, "set_by": "test"}')
    payload = json.dumps({
        "decision": "LONG", "risk_reward_ratio": 1.5, "justification": "x",
        "forecast_horizon": "1",
    })
    stub = _StubGraph(payload)
    cfg = QuantAgentConfig(kill_switch_path=kill)
    adv = QuantAgentAdvisor(cfg, graph=stub)

    assert adv.maybe_consult("EURUSD", _mt5_rates(30)) is None
    assert len(stub.calls) == 0


def test_advisor_per_symbol_isolation():
    payload = json.dumps({
        "decision": "LONG", "risk_reward_ratio": 1.5, "justification": "x",
        "forecast_horizon": "1",
    })
    stub = _StubGraph(payload)
    cfg = QuantAgentConfig(rate_limit_s=10_000)
    adv = QuantAgentAdvisor(cfg, graph=stub)

    adv.maybe_consult("EURUSD", _mt5_rates(30))
    adv.maybe_consult("XAUUSD", _mt5_rates(30))
    assert len(stub.calls) == 2       # different symbols, both called
