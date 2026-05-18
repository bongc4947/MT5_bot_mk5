# 06 — Patents & Patent-Grade Techniques (top 10)

**Honest framing:** true HFT alpha is overwhelmingly kept as **trade secret**, not patented — Citadel, Renaissance, Two Sigma, Jump publish almost nothing in patent form. So this list mixes:

- **[PATENT]** — actual filings/grants you can read on Google Patents/USPTO
- **[PG]** *(patent-grade)* — published architectures novel enough to be patentable and clonable into ONNX-deployable models

Each is tagged for the mk5 goal: fast inference, no LLM in the hot path.

---

## Fast-path models (sub-millisecond, ONNX-deployable)

### 1. [PG] TLOB — Transformer with Dual Attention on LOB (Feb 2025)
Dual spatial/temporal attention over LOB snapshots. State-of-the-art on FI-2010 by +3.7 F1. Small enough to compile to ONNX and run inside a live loop. Open-source code.
→ arXiv 2502.15757 · github.com/LeonardoBerti00/TLOB

### 2. [PG] LiT — Limit Order Book Transformer (Frontiers AI 2025)
Patches LOB into structured tokens, transformer self-attention. Beats DeepLOB and classical baselines for short-horizon moves. Patentable architecture; slim variant fits FPGA/ONNX.

### 3. [PG] VLSTM — Voting/parallel multi-rate LSTM ensembles on LOB
Ensemble of LSTMs at distinct downsampling rates captures both µs-scale signals and trend structure. Designed for parallel inference at ultra-low latency. Best fit for FPGA, also fine for GPU ONNX.

### 4. [PG] DeepLOB / LOBFrame — CNN+LSTM with stationary LOB transforms
Open-source benchmark code; the most-replicated baseline in the field. Reliable fast-loop building block; cheap to retrain for your broker's tick stream.
→ arXiv 2403.09267

### 5. [PG] Convolutional-Transformer fill-probability via survival analysis
Different angle: instead of predicting price, predicts **probability your limit order fills within N ticks**. Patentable execution layer — directly usable to choose between market vs limit.

## Patented trading-system controls and execution

### 6. [PATENT] US20240412289 — Controlling operation of a trading algorithm based on operating condition rules (Dec 2024)
Rule-engine wrapper around any trading algo: pause / throttle / swap strategy based on regime/operating conditions. Reference for the **risk gate** between AI signal and `mt5.order_send`.

### 7. [PATENT] US8140416B2 — Algorithmic trading system and method (granted)
Order-slicing, child-order placement, venue routing logic. Old but cited in newer execution patents — useful for "how do I split a signal into actual orders."

### 8. [PATENT] US8571967B1 — System and method for algorithmic trading strategies
Strategy lifecycle, parameter calibration, performance monitoring. Maps onto orchestration around the model.

### 9. [PATENT] Renaissance Technologies — atomic-clock synchronized trading (2016 filing)
Cesium-clock time-sync for sub-nanosecond order coordination across venues. Overkill for retail, but the timestamp-discipline ideas (canonical clock, drift compensation) translate to how you label training data — fixes a common silent leakage source.

## LLM side (off the hot path — sentiment / fundamentals only)

### 10. [PATENT] US20220092697A1 — Deep Learning from Earning Calls for Stock Price Movement Prediction
End-to-end pipeline: scrape transcripts → embed → predict. Cleanest patented blueprint for using NLP for signals **without putting an LLM on the tick path** — output is a scalar feature.

> **mk5 status:** this layer is OFF for mk5 per the no-fundamentals/macros decision. Documented for completeness in case a future mk6 wants to revisit on a strict cost budget.

---

## Honorable mentions (papers, not patents)

- **FinGPT-based end-to-end LLM trading system** — sentiment from news+social, fed as features. → arXiv 2502.01574
- **DK-CoT (Domain-Knowledge Chain-of-Thought)** — measurably lifts financial NLP accuracy.
- **LLM + PPO portfolio optimizer** — Refinitiv news + LLaMA 3.3 → ACL 2025 REALM
- **Adversarial-news robustness** (manipulating headlines vs LLM-driven trading) → arXiv 2601.13082 — read **before** any sentiment signal influences orders.
- **Triple-barrier method** (Lopez de Prado) — exit policy formulation; baked into intelligence-stack L5.

---

## Highest-leverage clones for mk5

#1 (TLOB), #4 (DeepLOB), #5 (fill-probability), #6 (rule-engine risk gate). Of these, **TLOB is the build-now choice** (see `05_model_design_TLOB.md`).
