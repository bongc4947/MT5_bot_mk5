"""notebook_entry.py — the function the Kaggle/Colab cell calls.

`run()` is fully environment + hardware aware:
    1. detect platform + device class
    2. resolve the data bundle (Kaggle dataset / Colab Drive / local / synthetic)
    3. pick the training tier from the hardware (auto) or honour an override
    4. train the picked tier for every symbol  + ALWAYS also Tier-S (local floor)
    5. collect ONNX artifacts into out_dir, print a manifest + download hints

It NEVER hard-fails on missing data — if no parquet bundle is found it falls
back to synthetic bars so the notebook always completes end-to-end (useful
for a first dry verification of the pipeline on any platform).
"""

from __future__ import annotations

import json
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Optional

from .hardware import detect_environment, Platform
from .model_tiers import TIERS, tier_for_training


def _force_utf8_console() -> None:
    """torch 2.11's ONNX exporter prints emoji; a Windows cp1252 console
    raises UnicodeEncodeError on them. Reconfigure to UTF-8 (no-op on Linux)."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass


def _resolve_data_dir(platform: Platform, repo_dir: Path,
                      explicit: Optional[str]) -> Optional[Path]:
    """Find a directory containing OHLCV parquet bars; None => use synthetic."""
    if explicit:
        p = Path(explicit)
        if p.exists():
            return p
    candidates: list[Path] = []
    if platform == Platform.KAGGLE:
        candidates.append(Path("/kaggle/input"))
    if platform == Platform.COLAB:
        candidates.append(Path("/content/drive/MyDrive/HYDRA5"))
    candidates += [repo_dir / "data" / "parquet", repo_dir / "data", Path("data")]
    for c in candidates:
        if c.exists():
            try:
                if any(c.rglob("*.parquet")):
                    return c
            except Exception:
                continue
    return None


def run(
    *,
    repo_dir:     Optional[str] = None,
    out_dir:      Optional[str] = None,
    data_dir:     Optional[str] = None,
    agent:        str = "PRISM",
    symbols:      Optional[list[str]] = None,
    train_tier:   str = "auto",
    epochs:       int = 30,
    lookback:     int = 256,
    horizon:      int = 12,
    max_seconds_per_model: float = 0.0,
    synthetic_bars: int = 8000,
) -> dict:
    """Main cloud-training entrypoint. Returns a manifest dict."""
    import pandas as pd

    _force_utf8_console()
    env = detect_environment()
    print("=" * 70)
    print(" HYDRA mk5 — cloud training")
    print("=" * 70)
    print(env.summary())
    for n in env.notes:
        print(f"  note: {n}")

    repo = Path(repo_dir) if repo_dir else Path.cwd()
    out = Path(out_dir) if out_dir else (repo / "onnx_out")
    out.mkdir(parents=True, exist_ok=True)

    # --- which tiers to train ---------------------------------------------
    picked = tier_for_training(env, requested=train_tier)
    tiers_to_train = [picked]
    if picked.name != "S":
        tiers_to_train.append(TIERS["S"])     # local-first floor guarantee
    print(f"\n[tiers] training: {[t.name for t in tiers_to_train]}  "
          f"(picked {picked.name} for this hardware; S added as local floor)")

    # --- resolve data ------------------------------------------------------
    dd = _resolve_data_dir(env.platform, repo, data_dir)
    bundle: dict[str, "pd.DataFrame"] = {}
    if dd is not None:
        from .dataset import load_bundle
        bundle = load_bundle(dd)
        print(f"[data] {len(bundle)} symbol(s) loaded from {dd}")
    if not bundle:
        from data.synth import synth_ohlcv_bars
        syms = symbols or ["EURUSD"]
        print(f"[data] no parquet bundle found — SYNTHETIC fallback "
              f"({synthetic_bars} bars/symbol, {len(syms)} symbol(s))")
        bundle = {s: synth_ohlcv_bars(synthetic_bars, seed=hash(s) & 0xFFFF)
                  for s in syms}

    if symbols:
        bundle = {s: df for s, df in bundle.items() if s in symbols}

    # --- train -------------------------------------------------------------
    from .train_cloud import train_one
    results: list[dict] = []
    t_start = time.time()
    for sym, df in bundle.items():
        for tier in tiers_to_train:
            print(f"\n[train] symbol={sym} tier={tier.name} "
                  f"({tier.label}, ~{tier.approx_params/1e6:.1f}M params)")
            try:
                r = train_one(
                    bars=df, tier=tier, env=env, symbol=sym, agent=agent,
                    out_dir=out, epochs=epochs, lookback=lookback,
                    horizon=horizon, max_seconds=max_seconds_per_model,
                )
                results.append({
                    "symbol": sym, "tier": r.tier, "val_dir_acc": r.val_dir_acc,
                    "val_loss": r.val_loss, "epochs": r.epochs_run,
                    "params": r.params, "seconds": round(r.seconds, 1),
                    "onnx": r.onnx_path.name,
                })
                print(f"  -> {r.onnx_path.name}  "
                      f"val_dir_acc={r.val_dir_acc:.4f}  {r.seconds:.1f}s")
            except Exception as e:
                print(f"  [ERROR] {sym}/{tier.name}: {e!r}")
                results.append({"symbol": sym, "tier": tier.name, "error": repr(e)})

    manifest = {
        "env": env.as_dict(),
        "tiers_trained": [t.name for t in tiers_to_train],
        "results": results,
        "out_dir": str(out),
        "total_seconds": round(time.time() - t_start, 1),
    }
    (out / "run_manifest.json").write_text(json.dumps(manifest, indent=2, default=str))

    print("\n" + "=" * 70)
    print(" TRAINING COMPLETE")
    print("=" * 70)
    ok = [r for r in results if "error" not in r]
    print(f"  {len(ok)}/{len(results)} models trained in {manifest['total_seconds']}s")
    for r in ok:
        print(f"    {r['onnx']:<40} acc={r['val_dir_acc']:.4f}")
    print(f"  artifacts in: {out}")
    _print_download_hint(env.platform, out)
    return manifest


def _print_download_hint(platform: Platform, out: Path) -> None:
    print("\n  --- how to retrieve the ONNX models ---")
    if platform == Platform.KAGGLE:
        print("  Kaggle: 'Save Version' (Commit), then Output tab -> onnx_out/ -> Download.")
    elif platform == Platform.COLAB:
        print("  Colab:  from google.colab import files; "
              "files.download(<onnx path>)   — or copy to Drive.")
    elif platform == Platform.CLOUD:
        print(f"  Cloud:  scp -r <user>@<host>:{out}/ ./   (or aws s3 cp ...)")
    else:
        print(f"  Local:  models already on disk at {out}")
    print("  Then drop them into the live models dir; the EA's "
          "select_inference_tier() picks the largest tier this box can run.")
