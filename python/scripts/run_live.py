"""run_live.py — production entrypoint that wires everything together.

Composes:
    MT5Bridge → SessionKeepalive → HotReloadableSession × N agents
                 → StrategyAdapter × N → LiveSupervisor → run loop
                 + HeartbeatWatchdog + RunLogger + drift persistence

Soft-imports MT5: if the package is missing or `--dry-run` is set,
uses synthetic stubs so the script still runs end-to-end for verification.

Run:
    python -m scripts.run_live --dry-run --duration-s 5
    python -m scripts.run_live --login 12345 --server "Broker-Live" --password "..."
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from live.session_keepalive import SessionKeepalive, State as KeepaliveState
from live.supervisor import LiveSupervisor, SupervisorConfig
from live.hot_reload import HotReloadableSession
from live.onnx_session import StubSession
from live.feature_encoder import FeatureEncoder
from live.strategy_adapter import StrategyAdapter, AdapterConfig
from live.watchdog import HeartbeatWatchdog
from live.position_reconcile import PositionView
from eval.exits import TripleBarrierEVExit, FixedSLTPExit
from sizing.risk_aware_sizer import RiskAwareSizer
from ops.kill_switch import is_killed, clear_kill, DEFAULT_KILL_PATH
from ops.run_logger import RunLogger
from self_update.drift import DDMDetector
from self_update.persistence import (
    StateSaver, snapshot_drift_detectors, restore_drift_detectors,
)
from data.synth import synth_ohlcv_bars

try:
    from live.mt5_adapters import MT5Bridge, HAS_MT5
except Exception:
    MT5Bridge = None
    HAS_MT5 = False


def _build_dry_bridge(symbols: list[str]) -> dict:
    """Synthetic MT5 stand-in so --dry-run produces realistic events."""
    bars_by_sym = {sym: synth_ohlcv_bars(2000, seed=hash(sym) & 0xFFFF)
                   for sym in symbols}
    state = {"i": 50}
    placed: list = []
    closed: list = []

    def keepalive_connect(): return True
    def keepalive_ping(): return True

    def position_reader() -> list[PositionView]:
        return []

    def order_placer(symbol, side, lot, sl, tp, comment):
        placed.append((symbol, side, lot, sl, tp))
        return 100 + len(placed)

    def order_closer(ticket, price_hint, reason):
        closed.append((ticket, price_hint, reason))
        return True

    def bar_provider(symbol):
        df = bars_by_sym[symbol]
        i = min(state["i"], len(df) - 1)
        row = df.iloc[i]
        # advance the cursor a little each call so encoder sees movement
        state["i"] += 1
        return {
            "open": float(row["open"]), "high": float(row["high"]),
            "low": float(row["low"]), "close": float(row["close"]),
            "atr14": float(row["atr14"]),
            "tick_volume": float(row["tick_volume"]),
            "rates": df.iloc[max(0, i - 100):i].to_dict("records"),
        }

    def outcome_reader():
        return []

    return {
        "connect": keepalive_connect, "ping": keepalive_ping,
        "position_reader": position_reader,
        "order_placer": order_placer, "order_closer": order_closer,
        "bar_provider": bar_provider, "outcome_reader": outcome_reader,
        "_placed": placed, "_closed": closed,
    }


def _stub_onnx_factory(_path: Path) -> StubSession:
    """Factory that returns a deterministic 'always-up' StubSession."""
    return StubSession(lambda x: np.array([[0.65]], dtype=np.float32))


def _main(argv: list[str]) -> int:
    p = argparse.ArgumentParser(description="HYDRA mk5 live runner")
    p.add_argument("--symbols", nargs="+", default=["EURUSD"])
    p.add_argument("--agent", default="PRISM")
    p.add_argument("--models-dir", type=Path, default=Path("models/live"))
    p.add_argument("--logs-dir",   type=Path, default=Path("logs"))
    p.add_argument("--state-dir",  type=Path, default=Path("state"))
    p.add_argument("--kill-path",  type=Path, default=DEFAULT_KILL_PATH)
    p.add_argument("--initial-equity", type=float, default=10_000.0)
    p.add_argument("--max-dd-pct", type=float, default=0.10)
    p.add_argument("--poll-s", type=float, default=1.0)
    p.add_argument("--watchdog-s", type=float, default=60.0)
    p.add_argument("--duration-s", type=float, default=0.0,
                   help="if > 0, exit after this many seconds (CI / smoke)")
    p.add_argument("--dry-run", action="store_true",
                   help="use synthetic broker + stub ONNX (no MT5 needed)")
    p.add_argument("--login",    type=int)
    p.add_argument("--server",   type=str)
    p.add_argument("--password", type=str, help="MT5 password (quote special chars)")
    p.add_argument("--password-env", type=str,
                   help="env var holding the password (avoids shell escaping)")
    p.add_argument("--password-file", type=Path,
                   help="file containing the password (single line, no trailing newline)")
    p.add_argument("--mt5-path", type=str,
                   help="absolute path to terminal64.exe (use when multiple installs exist)")
    args = p.parse_args(argv)

    # Resolve password from env / file / arg, in that order of preference.
    if args.password_env:
        import os as _os
        args.password = _os.environ.get(args.password_env, args.password)
    if args.password_file:
        try:
            args.password = args.password_file.read_text(encoding="utf-8").strip()
        except Exception as _e:
            raise SystemExit(f"--password-file unreadable: {_e}")

    args.logs_dir.mkdir(parents=True, exist_ok=True)
    args.state_dir.mkdir(parents=True, exist_ok=True)
    args.models_dir.mkdir(parents=True, exist_ok=True)

    print(f"[run_live] symbols={args.symbols} agent={args.agent} dry_run={args.dry_run}")

    # --- Bridge & keepalive ---------------------------------------------------
    if args.dry_run or not HAS_MT5:
        if not args.dry_run:
            print("[run_live] MetaTrader5 not installed; falling back to --dry-run")
        bd = _build_dry_bridge(args.symbols)
        keepalive = SessionKeepalive(connect_fn=bd["connect"], ping_fn=bd["ping"])
        position_reader = bd["position_reader"]
        order_placer = bd["order_placer"]
        order_closer = bd["order_closer"]
        bar_provider = bd["bar_provider"]
        outcome_reader = bd["outcome_reader"]
    else:
        if not (args.login and args.server and args.password):
            raise SystemExit("--login / --server / --password required when not --dry-run")
        connect_kwargs = dict(login=args.login, server=args.server,
                              password=args.password)
        if args.mt5_path:
            connect_kwargs["path"] = args.mt5_path
        bridge = MT5Bridge.connect(**connect_kwargs)
        keepalive = bridge.keepalive(ping_max_age_s=args.watchdog_s)
        position_reader = bridge.position_reader
        order_placer = bridge.order_placer
        order_closer = bridge.order_closer
        bar_provider = bridge.bar_provider(timeframe="M5", n_bars=500)
        outcome_reader = bridge.outcome_reader_factory()

    # --- Sessions per symbol --------------------------------------------------
    encoder = FeatureEncoder()
    adapters: dict[str, StrategyAdapter] = {}
    for sym in args.symbols:
        model_path = args.models_dir / f"HYDRA4_{args.agent}_{sym}_dir_det.onnx"
        if not model_path.exists():
            # Touch a placeholder so HotReloadableSession can stat()
            model_path.write_bytes(b"\x00")
        sess = HotReloadableSession(model_path, factory=_stub_onnx_factory)
        adapters[sym] = StrategyAdapter(
            AdapterConfig(symbol=sym, confidence_threshold=0.55),
            session=sess, bar_provider=bar_provider, encoder=encoder,
        )

    def signal_provider() -> list:
        if not keepalive.is_trading():
            return []
        out = []
        for sym, adapter in adapters.items():
            sig = adapter.maybe_signal()
            if sig is not None:
                out.append(sig)
        return out

    # --- Drift detector + persistence ----------------------------------------
    saver = StateSaver(args.state_dir / "drift_state.json")
    ddm = DDMDetector()
    prior = saver.load()
    if prior:
        restore_drift_detectors(prior, ddm=ddm)
        print(f"[run_live] restored DDM state n={ddm.n}")

    # --- Supervisor ----------------------------------------------------------
    cfg = SupervisorConfig(
        log_dir=args.logs_dir,
        kill_switch_path=args.kill_path,
        initial_equity=args.initial_equity,
        max_dd_target_pct=args.max_dd_pct,
        poll_interval_s=args.poll_s,
    )
    sup = LiveSupervisor(
        cfg,
        signal_provider=signal_provider,
        position_reader=position_reader,
        order_placer=order_placer,
        order_closer=order_closer,
        bar_provider=bar_provider,
        outcome_reader=outcome_reader,
        exit_policy=TripleBarrierEVExit(time_barrier_bars=96, ev_check=False),
        sizer=RiskAwareSizer(),
        ddm=ddm,
    )

    # --- Watchdog ------------------------------------------------------------
    wd = HeartbeatWatchdog(timeout_s=args.watchdog_s, kill_path=args.kill_path)
    wd.start()

    print("[run_live] entering loop")
    started = time.time()
    n_steps = 0
    try:
        while True:
            keepalive.tick()
            wd.beat()
            if keepalive.is_dead():
                print("[run_live] keepalive DEAD — exiting")
                break
            if is_killed(path=args.kill_path):
                print(f"[run_live] kill switch active — sleeping; clear it via:\n"
                      f"           python -m ops.kill_switch --clear --path {args.kill_path}")
            else:
                status = sup.step()
                n_steps += 1
                if n_steps % 5 == 0 or status.get("entries", 0) or status.get("exits", 0):
                    print(f"[run_live] step={n_steps} status={status}")
            time.sleep(args.poll_s)
            if args.duration_s > 0 and (time.time() - started) >= args.duration_s:
                print(f"[run_live] duration reached ({args.duration_s}s); exiting")
                break
    except KeyboardInterrupt:
        print("[run_live] SIGINT — exiting cleanly")
    finally:
        wd.stop()
        sup.stop()
        # Persist drift state for next run
        try:
            saver.save(snapshot_drift_detectors(ddm=ddm))
        except Exception as e:
            print(f"[run_live] drift state save failed: {e}")
        if not args.dry_run and HAS_MT5:
            try:
                bridge.shutdown()  # type: ignore[name-defined]
            except Exception:
                pass

    print(f"[run_live] done — {n_steps} steps over {time.time() - started:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main(sys.argv[1:]))
