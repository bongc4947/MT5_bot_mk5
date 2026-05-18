# 07 — Reference Repos (top 10 worth cloning)

Mapped to the two-tier architecture: **strategist (LLM)** ↔ **bridge** ↔ **executor (MT5)**.
Each entry says where it slots in.

> **mk5 caveat:** the LLM strategist tier is **out of scope** for mk5 per the no-LLM-on-hot-path + no-fundamentals decisions. The repos are kept here as references for the future mk6 if revisited.

---

## Tier A — Strategist (LLM brain) — INFORMATIONAL ONLY

### 1. TauricResearch/TradingAgents
The base multi-agent framework. Useful as a reference for how to structure a debate-driven agent system; the actual debate is too slow / too expensive for mk5.
→ github.com/TauricResearch/TradingAgents

### 2. HKUDS/AI-Trader
"100% fully-automated agent-native trading." Reference for end-to-end loop closure (decision logging, execution gates) without a human in the loop.
→ github.com/HKUDS/AI-Trader

### 3. HKUDS/Vibe-Trading
Agent that exports strategies to MT5 MQL5 (also Pine, TDX). Closest existing project to the "distill agent reasoning into deployable code" idea.
→ github.com/HKUDS/Vibe-Trading

## Tier B — LLM ↔ MT5 bridges (MCP) — PARK FOR LATER

### 4. ariadng/metatrader-mcp-server
MCP server exposing MT5 to any LLM (Claude, ChatGPT). Easiest single repo to put an LLM in front of MT5 — when/if you choose to.
→ github.com/ariadng/metatrader-mcp-server

### 5. Qoyyuum/mcp-metatrader5-server
Alternative MCP server with `getting_started`/`trading_guide`/`market_data_guide` resources baked in.
→ github.com/Qoyyuum/mcp-metatrader5-server

## Tier C — High-throughput bridges & data — ACTIVELY RELEVANT

### 6. darwinex/dwx-zeromq-connector
Canonical ZMQ EA ↔ Python bridge (PUB/SUB ticks, PUSH/PULL orders). Good reference even though mk5 collapses to single-process Python.
→ github.com/darwinex/dwx-zeromq-connector

### 7. UmaisZahid/MetaTrader-Python-Tick-Acquisition  ◄ relevant
Millisecond-precision tick stream MT5 → Python. Pattern to study when implementing `data/tick_capture.py`. Small, focused, easy to vendor or adapt.
→ github.com/UmaisZahid/MetaTrader-Python-Tick-Acquisition

## Tier D — End-to-end live MT5 bots — REFERENCE FOR EXECUTOR DESIGN

### 8. ilahuerta-IA/mt5_live_trading_bot
Production-style live exec monitor with risk management + GUI. Useful chassis to study before writing `live/executor.py`.
→ github.com/ilahuerta-IA/mt5_live_trading_bot

### 9. Tzigger/MT5_trading_bot
GPT-4 + MT5 already wired — emits BUY/SELL with entry/SL/TP from OHLC/tick. Single-agent baseline for comparison; demonstrates the LLM-on-MT5 pattern even though mk5 won't use it.
→ github.com/Tzigger/MT5_trading_bot

### 10. carlosrod723/MQL5-Trading-Bot  ◄ closest pattern to mk4 IPC
File-bridge ML EA (MQL5 ↔ Python via CSV, LSTM signals). Mirrors mk4's "agent writes intent JSON, EA reads it" — useful only as a reference for what mk5 is *deleting*.
→ github.com/carlosrod723/MQL5-Trading-Bot

---

## Honorable mentions (specific-need)

- **veron-solutions/Forex-Trading-Bot** — A2C/PPO via stable-baselines3 + MT5 live script. Use only if going RL→ONNX for fast loop.
- **chengshuxiao/Fork-TradingAgents-CN** — Chinese-enhanced TradingAgents fork; useful only if trading A-shares/HK or seeing how others extended the base.
- **dmitrievsky's "ONNX Trader"** (MQL5 code base, not GitHub: mql5.com/en/code/48482) — canonical example of `OnnxRun` inside an EA. Reference only — mk5 doesn't have an EA.

---

## What to actually clone for mk5

| For… | Clone | Why |
|---|---|---|
| TLOB model + training | LeonardoBerti00/TLOB | The patent-grade LOB transformer; main mk5 alpha layer |
| Tick capture pattern | UmaisZahid/MetaTrader-Python-Tick-Acquisition | Reference for `data/tick_capture.py` |
| Live exec scaffolding | ilahuerta-IA/mt5_live_trading_bot | Reference for `live/executor.py` GUI/risk patterns |
| Rejected (LLM tier) | TradingAgents, AI-Trader, MCP servers | Not used in mk5; archived for mk6 consideration |
