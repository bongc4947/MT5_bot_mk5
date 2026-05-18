"""run_smoke.py -- end-to-end demonstration of mk5 Phase 0-4 components.

Composes:
  1. Synthetic price data + signals
  2. Risk-aware sizer (Phase 1)
  3. TripleBarrierEVExit (Phase 2)
  4. Backtester with purged k-fold CV
  5. DDM drift detection on the simulated trade stream (Phase 0)
  6. VPIN proxy + DRM coupling (Phase 3)
  7. Champion/challenger comparison via Diebold-Mariano (Phase 0)
  8. Reservoir buffer demonstration (Phase 4)

Run:
    python tools/run_smoke.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent / "python"
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from eval.simulator import simulate, Signal
from eval.exits import TripleBarrierEVExit, FixedSLTPExit
from eval.slippage import SymbolCostModel
from eval.backtester import BacktestRequest, run_backtest

from sizing.risk_aware_sizer import RiskAwareSizer

from self_update.drift import DDMDetector, DriftSeverity
from self_update.shadow_runner import ShadowRunner
from self_update.promotion_gate import PromotionGate
from self_update.reservoir import RegimeBucketReservoir

from quant.vpin_proxy import VPINProxy
from quant.drm_coupling import decide_drm_mode

from ops.metrics import full_metrics_dict
from ops.kill_switch import set_kill, clear_kill, is_killed
from ops.run_logger import RunLogger
from live.position_reconcile import PositionView, reconcile_positions
from live.supervisor import LiveSupervisor, SupervisorConfig
from eval.acceptance import phase1_sizer_gate, phase2_exit_gate
from eval.backtester import BacktestRequest
from eval.exits import FixedSLTPExit
from eval.sweep import sweep_phase1, SymbolSweepInput
from live.onnx_session import StubSession
from live.hot_reload import HotReloadableSession
from live.session_keepalive import SessionKeepalive, State as KeepaliveState
from live.feature_encoder import FeatureEncoder, DIR_FEATURE_DIM
from ops.dashboard import snapshot_from_dir
from self_update.persistence import (
    StateSaver, snapshot_drift_detectors, restore_drift_detectors,
)
from self_update.drift import DDMDetector


def synth_bars(n: int, seed: int = 0, drift: float = 0.0001) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rets = rng.normal(drift, 0.001, size=n)
    close = 100.0 * np.exp(np.cumsum(rets))
    high = close * (1 + np.abs(rng.normal(0, 0.0005, n)))
    low = close * (1 - np.abs(rng.normal(0, 0.0005, n)))
    open_ = np.concatenate([[100.0], close[:-1]])
    atr = pd.Series(close).pct_change().abs().rolling(14).mean().fillna(0.001).to_numpy() * close
    vol = rng.poisson(50, size=n).astype(float)
    return pd.DataFrame({
        "open": open_, "high": high, "low": low, "close": close,
        "atr14": atr, "tick_volume": vol,
    })


def synth_signals(bars: pd.DataFrame, every_n: int = 20) -> list[Signal]:
    sigs = []
    for i in range(50, len(bars) - 50, every_n):
        close = float(bars.iloc[i]["close"])
        atr = float(bars.iloc[i]["atr14"])
        sigs.append(Signal(
            bar_idx=i, symbol="EURUSD", side=1, confidence=0.62, rr=2.0,
            sl_price=close - atr, tp_price=close + 2 * atr,
        ))
    return sigs


def main() -> int:
    print("=" * 70)
    print(" HYDRA mk5 -- End-to-End Smoke Test")
    print("=" * 70)

    bars = synth_bars(2000, seed=42)
    signals = synth_signals(bars)
    cost_model = SymbolCostModel(symbol="EURUSD", typical_spread=0.00012,
                                 spread_vol_mult=1.5, impact_coef=1e-5,
                                 typical_lot=0.10)

    # ----- Phase 1: risk-aware sizer ----------------------------------------
    print("\n[Phase 1] Risk-aware Kelly chain -- sample sizing decision")
    sz = RiskAwareSizer()
    decision = sz.decide(model_p=0.65, rr=2.0, equity=10_000, sl_distance=10.0,
                         current_dd=0.02, max_dd_target=0.10,
                         portfolio_corr_sum=0.5, vol_std_estimate=0.005)
    print(f"  raw_kelly       = {decision.raw_kelly:.4f}")
    print(f"  fractional      = {decision.fractional:.4f}")
    print(f"  cvar_capped     = {decision.cvar_capped:.4f}")
    print(f"  dd_adjusted     = {decision.dd_adjusted:.4f}")
    print(f"  corr_capped     = {decision.corr_capped:.4f}")
    print(f"  drm_scaled      = {decision.drm_scaled:.4f}")
    print(f"  final_fraction  = {decision.final_fraction:.4f}  ({decision.binding_step})")
    print(f"  final_lot       = {decision.final_lot:.4f}")

    # ----- Phase 2 + Backtester --------------------------------------------
    print("\n[Phase 2] Backtest with TripleBarrierEVExit + Kelly sizer (purged k-fold)")
    sizer_fn = lambda sig, acct: sz.size_trade(
        model_p=sig.confidence, rr=sig.rr,
        equity=acct.equity, sl_distance=abs(sig.tp_price - sig.sl_price) / max(1e-9, sig.rr),
        drm_mode="FULL", current_dd=acct.current_drawdown,
        max_dd_target=acct.peak_equity * 0.10,
        portfolio_corr_sum=0.0, vol_std_estimate=0.005,
    )
    req = BacktestRequest(
        symbol="EURUSD", bars=bars, signals=signals,
        cost_model=cost_model, sizer=sizer_fn,
        exit_policy=TripleBarrierEVExit(time_barrier_bars=96, ev_check=False),
        splits="purged_kfold", n_folds=5, label_horizon=20, n_trials=1,
    )
    report = run_backtest(req)
    agg = report.aggregate
    print(f"  folds run       = {len(report.per_fold_metrics)}")
    print(f"  total trades    = {report.n_total_trades}")
    print(f"  agg sharpe      = {agg.sharpe}")
    print(f"  agg PF          = {agg.profit_factor}")
    print(f"  agg max DD      = {agg.max_drawdown:.4f}")
    print(f"  agg total ret   = {agg.total_return:.4f}")
    print(f"  deflated SR     = {report.deflated_sharpe:.4f}")
    print(f"  cost paid       = {report.cost_breakdown}")

    # ----- Phase 0: drift detector ------------------------------------------
    print("\n[Phase 0] DDM drift detector under simulated regime shift")
    ddm = DDMDetector(min_n=30, warn_k=2.0, drift_k=3.0)
    rng = np.random.default_rng(7)
    fired_at = None
    for i in range(600):
        # First 300: 10% error rate; then 50%
        err_rate = 0.10 if i < 300 else 0.50
        sig = ddm.update(int(rng.random() < err_rate))
        if sig.severity == DriftSeverity.DRIFT and fired_at is None:
            fired_at = i
    print(f"  drift fired at trade {fired_at} (regime shift at trade 300)")

    # ----- Phase 3: VPIN proxy + DRM mode -----------------------------------
    print("\n[Phase 3] VPIN proxy + drift -> DRM coupling")
    vpin = VPINProxy(bucket_size=200.0, sigma_window=50)
    last_vpin = None
    for i in range(len(bars)):
        last_vpin = vpin.update(close=float(bars.iloc[i]["close"]),
                                tick_volume=float(bars.iloc[i]["tick_volume"]))
    p95 = 0.5  # synthetic threshold
    drm = decide_drm_mode(vol_state=0.4, vpin_proxy=last_vpin, vpin_p95=p95)
    print(f"  latest vpin     = {last_vpin:.4f}")
    print(f"  decided mode    = {drm.mode}  (max_risk={drm.max_risk_pct:.3f}, "
          f"max_concurrent={drm.max_concurrent})")
    print(f"  reasons         = {drm.reasons}")

    # ----- Phase 0: champion/challenger Diebold-Mariano ---------------------
    print("\n[Phase 0] Champion/Challenger via Diebold-Mariano gate")
    sr_champ = ShadowRunner("EURUSD", "PRISM", "v1")
    sr_chal  = ShadowRunner("EURUSD", "PRISM", "v2")
    for _ in range(300):
        # champion 50% accurate, challenger 70% accurate
        out_c = int(rng.random() < 0.50)
        sr_champ.record(predicted_p=0.5, realized_pnl=(1.0 if out_c else -1.0),
                        realized_outcome=out_c)
        out_x = int(rng.random() < 0.70)
        p_x = 0.7 if out_x else 0.3
        sr_chal.record(predicted_p=p_x, realized_pnl=(1.5 if out_x else -0.7),
                       realized_outcome=out_x)
    decision = PromotionGate(min_trades=200, sharpe_delta=0.02).decide(
        sr_champ.snapshot(), sr_chal.snapshot())
    print(f"  promote         = {decision.promote}")
    print(f"  reason          = {decision.reason}")
    print(f"  sharpe_delta    = {decision.sharpe_delta:.4f}")
    print(f"  dm_p_value      = {decision.dm_p_value:.4f}")

    # ----- Phase 4: reservoir buffer ----------------------------------------
    print("\n[Phase 4] Reservoir buffer with regime quotas")
    rb = RegimeBucketReservoir(quotas={
        "normal": 300, "medium_vol": 400, "high_vol": 200, "crisis": 100,
    })
    for i in range(50_000):
        bucket = rng.choice(["normal", "medium_vol", "high_vol", "crisis"],
                            p=[0.6, 0.3, 0.07, 0.03])
        rb.add(bucket, i)
    sizes = rb.bucket_sizes()
    print(f"  bucket sizes    = {sizes}")
    print(f"  total samples   = {sum(sizes.values())}")

    # ----- Metrics catalog --------------------------------------------------
    print("\n[Ops] Full metrics catalog on backtest equity")
    eq = np.array([10000.0])
    for m in report.per_fold_metrics:
        eq = np.concatenate([eq, np.array([eq[-1] + m.total_return])])
    pnls = np.array([m.expected_value for m in report.per_fold_metrics])
    metrics = full_metrics_dict(per_trade_pnl=pnls, equity=eq)
    for k, v in metrics.items():
        print(f"  {k:18s} = {v}")

    # ----- Phase 1 acceptance gate (Sharpe Δ + MDD Δ) -----------------------
    # Compare baseline fixed-fractional (0.5%) vs Kelly chain capped at 1%.
    # Both produce comparable lot sizes; treatment varies by signal conviction.
    print("\n[Acceptance] Phase 1 sizer gate (fixed 0.5% vs capped Kelly)")
    cm = SymbolCostModel(symbol="EURUSD", typical_spread=0.0001)
    base_sizer = lambda s, a: max(0.01,
        round(0.005 * a.equity / max(1e-9, abs(s.tp_price - s.sl_price) / s.rr) / 0.01) * 0.01)
    sz_capped = RiskAwareSizer(max_fraction=0.01)
    capped_sizer = lambda s, a: sz_capped.size_trade(
        model_p=s.confidence, rr=s.rr, equity=a.equity,
        sl_distance=abs(s.tp_price - s.sl_price) / max(1e-9, s.rr),
        drm_mode="FULL", current_dd=a.current_drawdown,
        max_dd_target=a.peak_equity * 0.10,
        portfolio_corr_sum=0.0, vol_std_estimate=0.005,
    )
    base_req = BacktestRequest(
        symbol="EURUSD", bars=bars, signals=signals,
        cost_model=cm, sizer=base_sizer,
        exit_policy=TripleBarrierEVExit(time_barrier_bars=48, ev_check=False),
        splits="purged_kfold", n_folds=4, label_horizon=20,
    )
    treat_req = BacktestRequest(
        symbol="EURUSD", bars=bars, signals=signals,
        cost_model=cm, sizer=capped_sizer,
        exit_policy=TripleBarrierEVExit(time_barrier_bars=48, ev_check=False),
        splits="purged_kfold", n_folds=4, label_horizon=20,
    )
    g1 = phase1_sizer_gate(baseline=base_req, treatment=treat_req)
    print(f"  pass            = {g1.pass_gate}  ({g1.reason})")
    print(f"  trades base/tr  = {g1.n_trades_baseline}/{g1.n_trades_treatment}")
    print(f"  sharpe baseline = {g1.sharpe_baseline:.4f}")
    print(f"  sharpe treat    = {g1.sharpe_treatment:.4f}  (delta {g1.sharpe_delta:+.4f})")
    print(f"  mdd baseline    = {g1.mdd_baseline:.4f}")
    print(f"  mdd treat       = {g1.mdd_treatment:.4f}  (reduction {g1.mdd_reduction:+.2%})")

    # ----- Phase 2 acceptance gate (PF Δ + payoff Δ) ------------------------
    # Compare FixedSLTP (no time-out) vs TripleBarrier (time-out at 24 bars).
    # Time-out exits change the win/loss distribution, which drives PF/payoff.
    print("\n[Acceptance] Phase 2 exit gate (FixedSLTP vs TripleBarrier+time)")
    base_req2 = BacktestRequest(
        symbol="EURUSD", bars=bars, signals=signals,
        cost_model=cm, sizer=base_sizer,
        exit_policy=FixedSLTPExit(),
        splits="purged_kfold", n_folds=4, label_horizon=20,
    )
    treat_req2 = BacktestRequest(
        symbol="EURUSD", bars=bars, signals=signals,
        cost_model=cm, sizer=base_sizer,
        exit_policy=TripleBarrierEVExit(time_barrier_bars=6, ev_check=False),
        splits="purged_kfold", n_folds=4, label_horizon=20,
    )
    g2 = phase2_exit_gate(baseline=base_req2, treatment=treat_req2)
    print(f"  pass            = {g2.pass_gate}  ({g2.reason})")
    print(f"  trades base/tr  = {g2.n_trades_baseline}/{g2.n_trades_treatment}")
    print(f"  PF baseline     = {g2.pf_baseline:.4f}")
    print(f"  PF treat        = {g2.pf_treatment:.4f}  (delta {g2.pf_delta:+.4f})")
    print(f"  payoff baseline = {g2.payoff_baseline:.4f}")
    print(f"  payoff treat    = {g2.payoff_treatment:.4f}  (delta {g2.payoff_delta:+.4f})")

    # ----- Ops: kill switch + run logger + supervisor -----------------------
    print("\n[Ops] Kill switch + RunLogger + LiveSupervisor scaffold")
    import tempfile
    tmp = Path(tempfile.mkdtemp(prefix="mk5_smoke_"))
    sup_cfg = SupervisorConfig(log_dir=tmp / "logs", kill_switch_path=tmp / "kill.json")

    placed: list = []
    def placer(sym, side, lot, sl, tp, comment):
        placed.append((sym, side, lot)); return 100 + len(placed)
    sup = LiveSupervisor(
        sup_cfg,
        signal_provider=lambda: [Signal(0, "EURUSD", 1, 0.65, 2.0, 99.0, 102.0)],
        position_reader=lambda: [],
        order_placer=placer,
        order_closer=lambda t, p, r: True,
        bar_provider=lambda s: {"close": 100.0, "high": 100.5, "low": 99.5, "atr14": 0.5},
        outcome_reader=lambda: [],
        exit_policy=FixedSLTPExit(),
    )
    print(f"  step (no kill)   = {sup.step()}")
    set_kill("smoke_demo", path=sup_cfg.kill_switch_path)
    print(f"  step (killed)    = {sup.step()}")
    clear_kill(path=sup_cfg.kill_switch_path)
    print(f"  step (recovered) = {sup.step()}")

    # Reconcile demo
    broker = [PositionView(1, "EURUSD", 1, 0.10, 100.0)]
    local  = [PositionView(1, "EURUSD", 1, 0.05, 100.0)]
    rep = reconcile_positions(broker, local)
    print(f"  reconcile        = {rep.summary}")

    sup.stop()

    # ----- Live: hot-reload session + keepalive ------------------------------
    print("\n[Live] HotReloadableSession + SessionKeepalive scaffold")
    model_path = tmp / "model.bin"
    model_path.write_bytes(b"v1")
    counter = {"n": 0}
    def _factory(p):
        counter["n"] += 1
        return StubSession(lambda x: np.array([0.5 + 0.05 * counter["n"]]))
    sess = HotReloadableSession(model_path, factory=_factory)
    print(f"  initial inference = {sess.run(np.zeros(1)).point}")
    time.sleep(0.05)
    model_path.write_bytes(b"v2")
    sess.maybe_reload()
    print(f"  after hot reload  = {sess.run(np.zeros(1)).point}  (n_reloads={sess.stats.n_reloads})")

    # Keepalive happy path
    flips = {"n": 0}
    ka = SessionKeepalive(
        connect_fn=lambda: True, ping_fn=lambda: True,
        on_thaw=lambda: flips.update(n=flips["n"] + 1),
    )
    states = [ka.tick().value for _ in range(3)]
    print(f"  keepalive states  = {states}  (thaws fired: {flips['n']})")

    # ----- Live: FeatureEncoder ---------------------------------------------
    print("\n[Live] FeatureEncoder produces 1000-dim vector (macro block zero)")
    enc = FeatureEncoder()
    feats = enc.encode({"m5": bars}, cross_assets={})
    macro_offset = sum(d for k, d in {
        "m5": 400, "h1": 150, "h4": 80, "h8": 80, "d1": 80,
        "spectral": 60, "pattern": 50, "statreg": 60, "xasset": 20,
    }.items())
    print(f"  vector shape      = {feats.shape}  dtype={feats.dtype}")
    print(f"  macro block zero  = {bool((feats[macro_offset:] == 0).all())}")

    # ----- Acceptance: multi-symbol sweep -----------------------------------
    print("\n[Acceptance] Multi-symbol Phase 1 sweep across 3 synthetic symbols")
    sweep_in = []
    for s_name in ("EURUSD", "GBPUSD", "USDJPY"):
        b = synth_bars(800, seed=hash(s_name) & 0xFF, drift=0.00005)
        sweep_in.append(SymbolSweepInput(
            symbol=s_name, bars=b, signals=synth_signals(b, every_n=20),
            cost_model=SymbolCostModel(symbol=s_name, typical_spread=0.0001),
        ))
    sweep_rep = sweep_phase1(
        sweep_in,
        baseline_sizer=lambda s, a: 0.01,
        treatment_sizer=lambda s, a: 0.05,
        exit_policy=FixedSLTPExit(),
        n_folds=3, n_pass_required_pct=0.5,
    )
    for sym, res in sweep_rep.per_symbol.items():
        flag = "PASS" if res['pass_gate'] else "FAIL"
        print(f"  {sym}: {flag}  reason={res['reason']}")
    print(f"  overall pass = {sweep_rep.overall_pass}  ({sweep_rep.n_pass}/{sweep_rep.n_pass+sweep_rep.n_fail})")

    # ----- Ops: dashboard snapshot ------------------------------------------
    print("\n[Ops] Dashboard snapshot of run_logger events")
    dash = snapshot_from_dir(sup_cfg.log_dir)
    print(f"  events seen       = {dash.n_events}")
    print(f"  by_kind           = {dash.by_kind}")
    print(f"  open_entries      = {dash.open_entries}")
    print(f"  realized_pnl      = {dash.realized_pnl}")

    # ----- Self-update: drift state persistence ------------------------------
    print("\n[Self-update] Drift state survives restart")
    ddm = DDMDetector(min_n=10)
    for i in range(50):
        ddm.update(int(i % 5 == 0))
    saver = StateSaver(tmp / "drift_state.json")
    saver.save(snapshot_drift_detectors(ddm=ddm))
    ddm2 = DDMDetector(min_n=10)
    restore_drift_detectors(saver.load(), ddm=ddm2)
    print(f"  pre-restart  n={ddm.n}  err={ddm.err_count}  p_min={ddm.p_min:.4f}")
    print(f"  post-restart n={ddm2.n}  err={ddm2.err_count}  p_min={ddm2.p_min:.4f}")
    assert ddm2.n == ddm.n and ddm2.err_count == ddm.err_count

    print("\n" + "=" * 70)
    print(" SMOKE TEST PASSED -- mk5 prototype, all components composed")
    print("=" * 70)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
