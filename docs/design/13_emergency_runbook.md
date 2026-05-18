# 13 — Emergency Runbook (CC.3)

One page per failure mode. Every entry: **detection signal → first action → recovery → postmortem template**. Print this and tape it next to the trading machine.

---

## 1. Model is buying everything (or selling everything)

**Detection.** Live monitor shows >5 consecutive same-side trades within 5 minutes; or open position count exceeds DRM `max_concurrent` × 2.

**First action.** Run `python -m ops.kill_switch --reason="model_runaway"` (sets `HYDRA4_kill_switch.json` → EA reads on next tick → blocks all new entries; existing positions managed normally).

**Recovery.**
1. Inspect `HYDRA4_resolved_signals.csv` for the last 100 signals — look for a feature that's stuck (e.g. `vol_state=NaN` or a frozen JSON state file).
2. Restart the relevant Python worker.
3. Confirm fresh signals look diverse before clearing kill switch.

**Postmortem template.** What feature was stuck? Why didn't drift detector fire? Add a unit test that triggers on the same condition.

---

## 2. Risk-aware sizer divides by zero / returns NaN

**Detection.** `HYDRA4_sizing_decision.json` contains `final_lot=NaN` or `final_lot=Inf`; or EA logs `ERR_INVALID_LOT`.

**First action.** EA falls back to `min_lot` automatically (configured behaviour). Run `python -m sizing.risk_aware_sizer --debug` to find the input that broke it.

**Recovery.**
1. Check `equity`, `sl_distance`, `vol_std_estimate` in the logged `SizingDecision.as_dict()` for non-finite values.
2. Patch input source (usually a worker emitting bad JSON).
3. Re-run sizer's unit tests with the failing input added as a regression case.

**Postmortem template.** Which input was bad? Add validation at its source.

---

## 3. Drift detector flapping (warning → ok → warning rapidly)

**Detection.** `HYDRA4_drift_state.json` severity changes >5 times in 30 minutes.

**First action.** None automatic. Flapping itself is not dangerous; *acting* on it is.

**Recovery.**
1. Inspect the underlying error rate series — is the model truly oscillating, or is the detector mis-tuned?
2. Increase DDM `min_n` (smoother estimates) or KL `window_size` (slower response).
3. If the model genuinely oscillates, it's in a transition regime — switch to `REDUCED` mode manually until it stabilises.

**Postmortem template.** Was the flap real or a detector artefact? Adjust thresholds or model.

---

## 4. Broker disconnect (terminal connection lost)

**Detection.** `mt5.terminal_info().connected == False` for >30s.

**First action.** Live executor freezes new entries automatically (`session_keepalive.py`). Open positions remain on the broker side and continue to be SL/TP-managed by the broker.

**Recovery.**
1. Wait 60s for auto-reconnect via `mt5.initialize()` retry loop.
2. If still down: restart MT5 terminal (`taskkill /IM terminal64.exe`; relaunch via shortcut).
3. Confirm position-reconciliation: compare `mt5.positions_get()` to `live_executor.expected_positions()` — discrepancies must be resolved before unfreezing entries.

**Postmortem template.** Disconnect duration? Did position reconciliation match? Did any SL/TP fire while disconnected?

---

## 5. Terminal crash (process not running)

**Detection.** `mt5.initialize()` returns False; OS shows `terminal64.exe` not in process list.

**First action.** Kill switch fires; live executor exits cleanly; positions remain at broker.

**Recovery.**
1. Restart terminal headless via subprocess: `subprocess.Popen([TERMINAL_PATH, "/portable"])`.
2. Wait for `mt5.initialize()` success.
3. Position reconcile (as above).
4. Restart live executor.

**Postmortem template.** Crash dump location? Last log line before exit? File a Metaquotes bug report if reproducible.

---

## 6. VPS network outage

**Detection.** External health-check (Cloudflare or Pingdom) misses >2 consecutive pings to VPS.

**First action.** Cloud monitor pages oncall via SMS. No automatic action — broker side keeps running.

**Recovery.**
1. Connect to VPS via out-of-band (cloud-provider console).
2. If VPS is up but network down: contact provider.
3. If VPS is down: failover by re-attaching cloud volume to a fresh VM in the same region.

**Postmortem template.** Outage duration? PnL impact during outage? Was failover procedure tested in the last 90 days?

---

## 7. Champion/challenger promoted a model that lost money

**Detection.** Sharpe over the last 100 post-promotion trades is worse than the previous 100 pre-promotion trades.

**First action.** Run `python -m self_update.force_demote --symbol=X --agent=Y --version=PREV`. EA hot-reload picks up the previous ONNX within 30s.

**Recovery.**
1. Investigate why the promotion gate accepted a bad model — was the shadow window too short? Did DM test fail to reject?
2. Tighten gate (raise `sharpe_delta`, lower `dm_p_threshold`).
3. Re-run the historical shadow comparison with the tightened gate to confirm it would have rejected.

**Postmortem template.** What was wrong with the promotion criteria? What new test would have caught it?

---

## 8. Hot-reload corrupts the model (truncated ONNX file)

**Detection.** `onnxruntime.InferenceSession()` raises during `maybe_reload()`; log line "ONNX validation failed".

**First action.** `HotReloadableSession` keeps the previous session active on exception (no swap occurs). EA continues trading on the old model.

**Recovery.**
1. Inspect the ONNX file: `python -c "import onnx; onnx.checker.check_model(...)"`
2. Re-export from training cache; copy to Common Files atomically (write to `.tmp`, then rename).

**Postmortem template.** Why was the file corrupt? Was it written non-atomically? Add `os.fsync` + atomic rename to the exporter.

---

## 9. Daily DD breach (account drawdown > 5% from session high)

**Detection.** Live monitor: `current_dd_pct > 0.05`.

**First action.** Automated: DRM flips to `DEFENSIVE`; new entries blocked except for hedges.

**Recovery.**
1. Allow DRM to keep DEFENSIVE for the rest of the trading day.
2. Manual review at end of day: which trades caused the DD? Single-symbol or portfolio-wide?
3. If single-symbol: pause that symbol for 24h via `HYDRA4_symbol_pause.json`.

**Postmortem template.** What model + what regime caused the loss? Was drift detector firing? Did sizer cap correctly?

---

## 10. Hard DD breach (account drawdown > 10% from start-of-week)

**Detection.** Live monitor: `weekly_dd_pct > 0.10`.

**First action.** Automated **hard shutdown**: `live_executor.shutdown(reason="hard_dd")` → flatten all positions, exit cleanly. Account stays disconnected until manual restart.

**Recovery.**
1. **Do not restart the system the same day.**
2. Full review: equity curve, signal stream, all model versions, all worker JSON snapshots from the last 48h.
3. Rollback to last known-good model versions on all symbols.
4. Restart in `DEFENSIVE`-only mode for at least 7 days.

**Postmortem template.** Was this a model failure, a market event, or a bug? Could it have been prevented by tighter sizing, faster drift detection, or a kill switch on a sub-condition?

---

## Standing rules

- **Never** restart the live executor under stress without first running `position_reconcile.py` and confirming clean state.
- **Always** confirm a kill-switched system actually stopped trading by checking `mt5.positions_get()` for new positions opened after the kill timestamp.
- **Never** edit ONNX files directly. Always go through the exporter + champion/challenger gate.
- **Always** keep at least one prior ONNX version per symbol per agent in `models/archive/` for emergency rollback.
- **Always** preserve evidence (logs, CSVs, JSON snapshots) before remediating — postmortem quality depends on it.
