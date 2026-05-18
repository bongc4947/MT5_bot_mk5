"""force_promote.py — manual model version override (operator escape hatch).

Mirrors the in-band champion/challenger gate but bypasses Sharpe-Δ + DM checks.
Used in the emergency runbook for rollbacks and forced promotions.

CLI:
    python -m ops.force_promote --symbol EURUSD --agent PRISM --version v17 --reason "rollback after 2026-05-09 incident"
    python -m ops.force_demote  --symbol EURUSD --agent PRISM --version v18 --reason "shadow regret > threshold"
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass
class PromotionRecord:
    symbol:       str
    agent:        str
    version:      str
    action:       str            # "force_promote" | "force_demote"
    reason:       str
    operator:     str
    unix_ts:      float


def _audit_log(record: PromotionRecord, audit_dir: Path) -> Path:
    audit_dir.mkdir(parents=True, exist_ok=True)
    fname = f"{int(record.unix_ts)}_{record.symbol}_{record.agent}_{record.action}.json"
    p = audit_dir / fname
    p.write_text(json.dumps(asdict(record), indent=2))
    return p


def force_promote(
    *,
    symbol: str, agent: str, version: str, reason: str, operator: str = "cli",
    candidates_dir: Path,
    live_dir: Path,
    audit_dir: Path,
) -> PromotionRecord:
    """Copy candidate ONNX + meta from candidates_dir into live_dir."""
    src_onnx = candidates_dir / f"HYDRA4_{agent}_{symbol}_dir_det_{version}.onnx"
    src_meta = candidates_dir / f"HYDRA4_{agent}_{symbol}_meta_{version}.json"
    if not src_onnx.exists():
        raise FileNotFoundError(src_onnx)
    if not src_meta.exists():
        raise FileNotFoundError(src_meta)

    live_dir.mkdir(parents=True, exist_ok=True)
    dst_onnx = live_dir / f"HYDRA4_{agent}_{symbol}_dir_det.onnx"
    dst_meta = live_dir / f"HYDRA4_{agent}_{symbol}_meta.json"
    _atomic_copy(src_onnx, dst_onnx)
    _atomic_copy(src_meta, dst_meta)

    rec = PromotionRecord(symbol=symbol, agent=agent, version=version,
                          action="force_promote", reason=reason,
                          operator=operator, unix_ts=time.time())
    _audit_log(rec, audit_dir)
    return rec


def force_demote(
    *,
    symbol: str, agent: str, version: str, reason: str, operator: str = "cli",
    archive_dir: Path,
    live_dir: Path,
    audit_dir: Path,
) -> PromotionRecord:
    """Restore archived ONNX (typically a previous version) into live_dir."""
    src_onnx = archive_dir / f"HYDRA4_{agent}_{symbol}_dir_det_{version}.onnx"
    src_meta = archive_dir / f"HYDRA4_{agent}_{symbol}_meta_{version}.json"
    if not src_onnx.exists():
        raise FileNotFoundError(src_onnx)
    if not src_meta.exists():
        raise FileNotFoundError(src_meta)

    live_dir.mkdir(parents=True, exist_ok=True)
    dst_onnx = live_dir / f"HYDRA4_{agent}_{symbol}_dir_det.onnx"
    dst_meta = live_dir / f"HYDRA4_{agent}_{symbol}_meta.json"
    _atomic_copy(src_onnx, dst_onnx)
    _atomic_copy(src_meta, dst_meta)

    rec = PromotionRecord(symbol=symbol, agent=agent, version=version,
                          action="force_demote", reason=reason,
                          operator=operator, unix_ts=time.time())
    _audit_log(rec, audit_dir)
    return rec


def _atomic_copy(src: Path, dst: Path) -> None:
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    shutil.copy2(src, tmp)
    tmp.replace(dst)


def _main(argv: list[str]) -> int:
    p = argparse.ArgumentParser(description="HYDRA mk5 force-promote / force-demote")
    sub = p.add_subparsers(dest="action", required=True)

    pro = sub.add_parser("promote", help="Force-promote a candidate model")
    pro.add_argument("--symbol",  required=True)
    pro.add_argument("--agent",   required=True)
    pro.add_argument("--version", required=True)
    pro.add_argument("--reason",  required=True)
    pro.add_argument("--candidates-dir", type=Path, default=Path("models/candidates"))
    pro.add_argument("--live-dir",       type=Path, default=Path("models/live"))
    pro.add_argument("--audit-dir",      type=Path, default=Path("models/audit"))
    pro.add_argument("--operator",       default="cli")

    dem = sub.add_parser("demote", help="Force-demote (rollback) to an archived version")
    dem.add_argument("--symbol",  required=True)
    dem.add_argument("--agent",   required=True)
    dem.add_argument("--version", required=True)
    dem.add_argument("--reason",  required=True)
    dem.add_argument("--archive-dir", type=Path, default=Path("models/archive"))
    dem.add_argument("--live-dir",    type=Path, default=Path("models/live"))
    dem.add_argument("--audit-dir",   type=Path, default=Path("models/audit"))
    dem.add_argument("--operator",    default="cli")

    args = p.parse_args(argv)
    if args.action == "promote":
        rec = force_promote(symbol=args.symbol, agent=args.agent,
                            version=args.version, reason=args.reason,
                            operator=args.operator,
                            candidates_dir=args.candidates_dir,
                            live_dir=args.live_dir, audit_dir=args.audit_dir)
    else:
        rec = force_demote(symbol=args.symbol, agent=args.agent,
                           version=args.version, reason=args.reason,
                           operator=args.operator,
                           archive_dir=args.archive_dir,
                           live_dir=args.live_dir, audit_dir=args.audit_dir)
    print(json.dumps(asdict(rec), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(_main(sys.argv[1:]))
