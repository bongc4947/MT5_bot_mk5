# 10 — Design Guidelines & Two Implementation Proposals

This consolidates the research into a set of governing principles, then presents the two genuine strategic choices for what to build first. The choice is not "Python vs MQL5" — that's already decided. The real choice is **where to invest the next 3 months**: chasing new alpha (microstructure) or extracting more from existing alpha (risk + exits + self-update).

---

## Part 1 — Design Guidelines (governing principles)

These principles apply to whichever proposal is chosen. They are derived from the research and from mk4's lessons.

### G1. Single-process Python, no MQL5
- One language, one debugger, one deploy artifact.
- Headless MT5 terminal is the broker adapter; everything else is Python.
- No file-based IPC between cooperating components within the executor process.

### G2. Price + microstructure data only — no macro, no fundamentals, no LLM
- All training inputs are derivable from market data the broker exposes (ticks, L2, derived).
- No external API dependencies in the training pipeline.
- LLMs may exist in offline tooling (code generation, postmortem analysis); never in the live decision loop.

### G3. ONNX as the universal model artifact
- Every model exports cleanly to ONNX opset 17.
- Live runtime is `onnxruntime`, hot-reloadable via filesystem watcher with atomic session swap.
- PyTorch is for training only; never imported by the live executor.

### G4. Closed-form risk math beats learned risk math
- Position sizing, stop placement floors, drawdown gates, and portfolio heat are computed from explicit formulas, not neural nets.
- Models output *beliefs* (direction, confidence, fill probability); risk math turns beliefs into *exposure*.
- This makes risk decisions auditable, reproducible, and rollback-safe.

### G5. Bounded autonomy in self-update
- No model weight ever reaches production without passing: drift detector → shadow mode (≥200 trades) → Sharpe-softmax gate → EMA smoothing.
- The system can retrain itself, but not redeploy itself unilaterally.
- Manual override always available; manual override must be one keystroke.

### G6. Validation before alpha
- Every claim about a strategy must come from purged k-fold or combinatorial-purged CV (not naive train/test split).
- Reality Check / Deflated Sharpe applied to multi-model selection.
- Regime-stratified evaluation: a strategy that wins in trending markets but breaks in sideways ones is *not* a winning strategy.

### G7. Capture-forward for non-recoverable data
- Live FX L2 cannot be backfilled at retail prices.
- Capture daemons start before any model that depends on them.
- Days not captured are days of training data permanently lost.

### G8. Slow over fast, when in doubt
- Cadence is M5 minimum for direction decisions; tick cadence only for execution timing within an active position.
- "Faster" is not the goal; the goal is "better signal that's stable enough to size into."
- True HFT (sub-µs competition) is explicitly out of scope.

### G9. One source of truth per concept
- One config (`config.py`), one symbol map, one feature schema, one risk model.
- If two modules need the same number, one of them computes it and the other reads.
- No "EA constant must match Python constant" coupling.

### G10. Build the safety nets before the engine
- Drift detector, kill switch, position-reconciliation, manual override, runbooks — built and tested *before* any new model goes live.
- A bug-free engine with no safety net is more dangerous than a buggy engine with one.

---

## Part 2 — Two Proposals

### Proposal A — **Microstructure Alpha**
*"Bet on TLOB and L2 order book being the missing edge."*

#### Scope
- Full headless Python migration (Stream B in build order).
- T2 tick capture + T3 L2 capture daemons running from week 1.
- TLOB as the centerpiece: 5th specialist agent, integrated into meta-controller's Sharpe-softmax pool.
- Fill-probability head added for execution-side EV reasoning.
- Intelligence-stack layers added later, after TLOB is producing signal.

#### Implementation order
1. Stream A1–A5 (data capture)
2. Stream B (full headless migration)
3. Stream D2 (TLOB training, gated by ≥30 days of L2)
4. Stream C1 (drift + champion/challenger) — minimum safety
5. Streams C2–C7 (rest of intelligence stack) over the following months

#### Advantages
- **High alpha ceiling.** Microstructure signal is genuinely new information mk4 has never seen. Order flow imbalance has 43% feature importance in 2025 LOB ML benchmarks; you'd be adding the strongest single category of signal.
- **Defensible moat.** Other retail bots almost universally lack L2 — this is a real differentiator.
- **Forces architectural cleanup.** The headless migration eliminates 32 `.mqh` files and the entire JSON IPC layer; pays compounding interest on every future change.
- **Future-proofs the platform.** Once tick + L2 capture exists, every future model (LiT, DeepLOB, fill-prob, vol-of-vol) becomes cheap to bolt on.

#### Disadvantages
- **Hard dependency on broker L2 quality.** If your current broker exposes only top-of-book, the entire alpha case collapses and you're either switching brokers (operational disruption, account opening, KYC, capital transfer) or falling back to weaker top-of-book features.
- **Time-to-first-value is long.** Capture needs 30–60 days minimum before TLOB has enough data to train. Headless migration is 3–4 weeks. Realistic timeline from start to TLOB-in-production: **8–12 weeks**, with no PnL improvement during weeks 1–8.
- **Two big risks compound.** You're simultaneously rewriting the execution surface (mk4 EA → mk5 Python) AND introducing a new model class. Each is risky alone; together they make incident root-causing harder.
- **Storage and compute step up.** ~250–400 GB active disk + cloud GPU costs (~$30–60/mo for nightly retrains). Not huge, but a step up from mk4.

#### Feasibility — **Medium-High** (conditional)
- **Technical:** all components are well-understood (open-source TLOB code, Tardis as crypto fallback, headless MT5 is documented).
- **Conditional gate:** broker L2 validation (1 hour of work, must be done first). If pass → Medium-High feasibility. If fail → drops to Low without a broker switch.
- **Operational:** requires running mk4 in production while building mk5 in parallel; doable but dual-maintenance is real overhead.
- **Capital:** ~$40–80/mo run-rate (VPS + cloud storage + occasional GPU); negligible relative to trading capital.

---

### Proposal B — **Capital Efficiency**
*"Make the existing alpha pay more, faster."*

#### Scope
- **Stay on mk4 chassis** for now. EA + JSON IPC kept; migration deferred to mk6.
- No new data sources; works entirely on existing 1000-dim features.
- Focus: intelligence-stack layers L4 (risk-aware sizer) + L5 (triple-barrier exits) + L6a/c (drift + champion/challenger).
- All five PRISM/GNN/APEX/CE agents stay; no new specialists.

#### Implementation order
1. Stream C1 (drift detector + champion/challenger framework) — week 1–2
2. Stream C3 (risk-aware sizer replacing `CalcLotDRM`) — week 2–3
3. Stream C4 (triple-barrier + EV exit, rewriting `modify_net.py` head) — week 3–5
4. Stream C7 (regime + drift refinements) — week 5–6
5. Stream C8 (reservoir replay buffer) — week 6–8
6. Optional: Stream C5 (trade-type router) and C6 (self-state) — week 8–10

#### Advantages
- **PnL improvement starts week 3.** Risk-aware sizer alone typically lifts Sharpe 0.2–0.4 on existing models by reducing oversized losses on weak signals.
- **No infrastructure risk.** Production stays on mk4; no execution-surface rewrite, no new failure modes.
- **No data dependency.** Works with whatever your broker gives you today; no L2 capture wait, no new fetcher modules.
- **Each layer is independently shippable.** L4 can ship without L5; L5 without L6. Easy to halt and assess after each.
- **Compound improvement.** The same model that loses money with bad exits and bad sizing often makes money with good exits and good sizing. You're upgrading the capital allocator and the trade-management layer, both of which multiply through every existing signal.
- **De-risks Proposal A later.** Once drift detection + champion/challenger are in place, *any* future model (including TLOB in mk6) lands in a safer harness.

#### Disadvantages
- **Lower alpha ceiling.** You're refining what mk4 already produces; no new signal source. If mk4's underlying direction models are weak, polishing risk math has limits.
- **Keeps the mk4 architectural debt.** EA stays. JSON IPC stays. Defines.mqh ↔ config.py sync burden stays. mk5 migration just gets pushed to mk6.
- **Short-term-optimal, long-term-suboptimal.** Three months from now, you may have a more profitable mk4 but no stronger platform.
- **Doesn't address the data gap.** Microstructure remains invisible to your models. Competitors who do this work are still ahead in signal quality.

#### Feasibility — **High**
- **Technical:** every component is closed-form math or a small head swap on existing PyTorch models. ~15–20 dev-days total.
- **No external dependencies.** No broker validation required, no data subscriptions, no new VPS.
- **Operational:** zero deployment changes except dropping new ONNX files into Common Files; existing hot-reload picks them up.
- **Capital:** zero incremental cost.
- **Reversibility:** every change is per-symbol per-model; rollback is moving one file.

---

## Part 3 — Honest Comparison

| Dimension | Proposal A (Microstructure) | Proposal B (Capital Efficiency) |
|---|---|---|
| Time-to-first-value | 8–12 weeks | 2–3 weeks |
| Total dev effort | 30–45 dev-days | 15–20 dev-days |
| Run-rate cost | $40–80/mo | $0 |
| Alpha ceiling | High (new signal source) | Medium (better extraction of existing alpha) |
| Feasibility | Medium-High (conditional on broker L2) | High |
| Safety net built? | Yes (C1 included) | Yes (C1 first) |
| Architectural debt change | Pays it down | Defers it |
| PnL improvement during build | None until week 8+ | Starts week 3 |
| Production risk added | High (new exec surface + new model) | Low (model heads only) |
| Future optionality | Opens platform for many new models | Limits to mk4-class models |

## Part 4 — Recommendation

**Build Proposal B first, then Proposal A.**

Reasoning:

1. **Proposal B's safety nets (C1) are needed by Proposal A anyway.** Drift detection + champion/challenger are mandatory before any TLOB deploy. Building them as part of B costs nothing extra and de-risks A.

2. **The risk-aware sizer (C3) and triple-barrier exits (C4) lift PnL on whatever models exist.** This includes TLOB when it eventually ships. The work is not redone.

3. **PnL during the build matters.** 8 weeks of zero improvement (Proposal A) is hard to justify against 2 weeks to first PnL bump (Proposal B). Compound interest on a working strategy beats betting it all on one big upgrade.

4. **Broker L2 validation is the gate, not a deliverable.** You can do the L2 validation script (1 hour) during Proposal B's week 1 and know whether Proposal A is even feasible before committing to it.

5. **Proposal A becomes "Proposal B + microstructure" rather than a parallel rewrite.** This is the cheapest path to the same end state.

### Concrete sequencing

| Phase | Calendar | Work |
|---|---|---|
| **Phase 1** (weeks 1–8) | Proposal B in full | C1 → C3 → C4 → C7 → C8 |
| **Phase 1.5** (week 1, parallel) | Broker L2 validation | 1-hour spike; informs go/no-go for Phase 2 |
| **Phase 1.5** (weeks 1–8, parallel) | Tick + L2 capture daemons (if L2 valid) | Capturing while building Phase 1 — no waste |
| **Phase 2** (weeks 9–16) | Proposal A (headless migration + TLOB) | Stream B + Stream D2, into the C1-built safety harness |
| **Phase 3** (weeks 17+) | Remainder of intelligence stack | C2 (OFI/VPIN), C5 (router), C6 (self-state), full L1/L2 |

Net result: profitable improvements landing in week 3, the architectural rewrite landing around week 12, and microstructure alpha landing around week 16 — all under one safety harness built first.

### When to deviate

- **Choose pure Proposal A** if you have evidence that mk4's risk and exit logic are already near-optimal (your `audit_execution.py` shows minimal opportunity cost and well-calibrated SL hits). Then the only place left to add value is new signal.
- **Choose pure Proposal B and stop** if the L2 validation fails AND your broker has poor L2 prospects without switching, AND switching brokers is operationally infeasible. In that case the entire microstructure investment is gated and Proposal B becomes the only sensible play until that gate opens.
