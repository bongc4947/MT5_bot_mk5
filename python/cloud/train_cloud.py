"""train_cloud.py — hardware-aware training driver for the PatchTST stack.

Given an EnvInfo + a bar DataFrame, it:
    1. picks batch size from VRAM/RAM
    2. builds windows + multi-task labels (dataset.py)
    3. trains PatchTST with a purged time-split (train | embargo | val)
    4. exports the deployable single-output ONNX (p_up)
    5. writes meta.json

Multi-task loss = CE(direction) + MSE(volatility) + pinball(quantiles).
The auxiliary heads improve the shared representation; only direction is
exported for inference.
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from .hardware import EnvInfo, suggest_batch_size
from .model_tiers import ModelTier


_QUANTILE_LEVELS = (0.10, 0.25, 0.50, 0.75, 0.90)


@dataclass
class TrainResult:
    tier:          str
    onnx_path:     Path
    meta_path:     Path
    val_dir_acc:   float
    val_loss:      float
    n_train:       int
    n_val:         int
    epochs_run:    int
    params:        int
    seconds:       float


def _pinball_loss(pred, target, levels):
    """pred: (B, Q), target: (B, 1). Mean pinball across quantile levels."""
    import torch
    target = target.expand_as(pred)
    lv = torch.tensor(levels, dtype=pred.dtype, device=pred.device).view(1, -1)
    err = target - pred
    return torch.maximum(lv * err, (lv - 1.0) * err).mean()


def train_one(
    *,
    bars: pd.DataFrame,
    tier: ModelTier,
    env: EnvInfo,
    symbol: str,
    agent: str,
    out_dir: Path,
    epochs: int = 30,
    lookback: int = 256,
    horizon: int = 12,
    seed: int = 42,
    val_frac: float = 0.15,
    lr: float = 3e-4,
    max_seconds: float = 0.0,        # 0 = no wall-clock cap
    verbose: bool = True,
) -> TrainResult:
    """Train one PatchTST tier for one symbol; export ONNX + meta."""
    import torch
    from torch.utils.data import DataLoader, TensorDataset

    from .patchtst import PatchTSTConfig, PatchTSTMultiTask, DirectionExport, count_params
    from .dataset import build_training_arrays, N_CHANNELS

    torch.manual_seed(seed)
    np.random.seed(seed)
    t0 = time.time()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    arr = build_training_arrays(bars, lookback=lookback, horizon=horizon)
    X, y_dir, y_vol, y_ret = arr["X"], arr["y_dir"], arr["y_vol"], arr["y_ret"]
    n = len(X)

    # Purged time split: train | embargo(=horizon) | val  — no leakage.
    n_val = max(1, int(n * val_frac))
    val_lo = n - n_val
    train_hi = max(1, val_lo - horizon)          # embargo gap
    tr = slice(0, train_hi)
    va = slice(val_lo, n)

    device = torch.device(env.device if env.device in ("cuda", "mps") else "cpu")
    cfg = PatchTSTConfig.from_tier(tier, lookback=lookback, n_channels=N_CHANNELS)
    model = PatchTSTMultiTask(cfg).to(device)
    n_params = count_params(model)

    per_sample_bytes = max(8192, cfg.d_model * cfg.n_layers * 512)
    batch = min(suggest_batch_size(env, per_sample_bytes=per_sample_bytes),
                max(8, train_hi))

    def _loader(sl, shuffle):
        ds = TensorDataset(
            torch.from_numpy(X[sl]), torch.from_numpy(y_dir[sl]),
            torch.from_numpy(y_vol[sl]).unsqueeze(1),
            torch.from_numpy(y_ret[sl]).unsqueeze(1),
        )
        return DataLoader(ds, batch_size=batch, shuffle=shuffle, drop_last=False)

    train_dl = _loader(tr, True)
    val_dl = _loader(va, False)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
    ce = torch.nn.CrossEntropyLoss()
    mse = torch.nn.MSELoss()
    use_amp = bool(env.amp_ok and device.type == "cuda")
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    best_val = float("inf")
    best_state = None
    epochs_run = 0

    for ep in range(epochs):
        model.train()
        for xb, db, vb, rb in train_dl:
            xb = xb.to(device); db = db.to(device)
            vb = vb.to(device); rb = rb.to(device)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=use_amp):
                out = model(xb)
                loss = (ce(out["dir"], db)
                        + 0.3 * mse(out["vol"], vb)
                        + 0.3 * _pinball_loss(out["quant"], rb, _QUANTILE_LEVELS))
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
        sched.step()
        epochs_run = ep + 1

        # validation
        model.eval()
        vloss, vcorrect, vtot = 0.0, 0, 0
        with torch.no_grad():
            for xb, db, vb, rb in val_dl:
                xb = xb.to(device); db = db.to(device)
                vb = vb.to(device); rb = rb.to(device)
                out = model(xb)
                l = (ce(out["dir"], db)
                     + 0.3 * mse(out["vol"], vb)
                     + 0.3 * _pinball_loss(out["quant"], rb, _QUANTILE_LEVELS))
                vloss += float(l) * len(xb)
                vcorrect += int((out["dir"].argmax(1) == db).sum())
                vtot += len(xb)
        vloss /= max(1, vtot)
        vacc = vcorrect / max(1, vtot)
        if verbose:
            print(f"  [{symbol} {tier.name}] epoch {ep+1}/{epochs} "
                  f"val_loss={vloss:.4f} val_dir_acc={vacc:.4f}")
        if vloss < best_val:
            best_val = vloss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if max_seconds > 0 and (time.time() - t0) > max_seconds:
            if verbose:
                print(f"  [{symbol} {tier.name}] wall-clock cap hit — stopping early")
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    # final val accuracy
    model.eval()
    vcorrect, vtot = 0, 0
    with torch.no_grad():
        for xb, db, vb, rb in val_dl:
            xb = xb.to(device); db = db.to(device)
            vcorrect += int((model(xb)["dir"].argmax(1) == db).sum())
            vtot += len(xb)
    val_acc = vcorrect / max(1, vtot)

    onnx_path, meta_path = _export_onnx(
        model=model, cfg=cfg, tier=tier, symbol=symbol, agent=agent,
        out_dir=out_dir, val_acc=val_acc, val_loss=best_val,
        horizon=horizon, n_params=n_params, device=device,
    )

    return TrainResult(
        tier=tier.name, onnx_path=onnx_path, meta_path=meta_path,
        val_dir_acc=val_acc, val_loss=best_val,
        n_train=train_hi, n_val=n_val, epochs_run=epochs_run,
        params=n_params, seconds=time.time() - t0,
    )


def _export_onnx(*, model, cfg, tier, symbol, agent, out_dir,
                 val_acc, val_loss, horizon, n_params, device):
    """Export the single-output (p_up) deployable ONNX + meta.json."""
    import sys
    import torch
    from .patchtst import DirectionExport

    # torch's ONNX exporter prints emoji — keep a cp1252 console from crashing.
    for _s in (sys.stdout, sys.stderr):
        try:
            _s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

    export_model = DirectionExport(model).to(device).eval()
    dummy = torch.randn(1, cfg.lookback, cfg.n_channels, device=device)
    onnx_name = f"HYDRA5_{agent}_{symbol}_dir_{tier.name}.onnx"
    onnx_path = out_dir / onnx_name
    tmp = onnx_path.with_suffix(".onnx.tmp")

    # No explicit opset_version: torch 2.11 emits its native (recent) opset.
    # Forcing a down-convert trips onnx's version_converter on attention
    # Squeeze/Unsqueeze nodes; onnxruntime >= 1.17 handles the native opset
    # directly, so we skip the conversion entirely.
    torch.onnx.export(
        export_model, dummy, str(tmp),
        input_names=["x"], output_names=["p_up"],
        dynamic_axes={"x": {0: "batch"}, "p_up": {0: "batch"}},
    )
    tmp.replace(onnx_path)

    checksum = hashlib.sha256(onnx_path.read_bytes()).hexdigest()[:16]
    meta = {
        "schema": "hydra5.patchtst.v1",
        "agent": agent, "symbol": symbol, "tier": tier.name,
        "tier_label": tier.label,
        "lookback": cfg.lookback, "n_channels": cfg.n_channels,
        "patch_len": cfg.patch_len, "d_model": cfg.d_model,
        "n_layers": cfg.n_layers, "n_heads": cfg.n_heads,
        "horizon": horizon, "params": n_params,
        "val_dir_acc": round(float(val_acc), 4),
        "val_loss": round(float(val_loss), 6),
        "output": "p_up", "checksum": checksum,
        "trained_unix": time.time(),
    }
    meta_path = out_dir / f"HYDRA5_{agent}_{symbol}_meta_{tier.name}.json"
    meta_path.write_text(json.dumps(meta, indent=2))

    # best-effort ONNX-Runtime validation
    try:
        import onnxruntime as ort
        sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        out = sess.run(None, {"x": dummy.cpu().numpy()})[0]
        assert out.shape[0] == 1 and 0.0 <= float(out.reshape(-1)[0]) <= 1.0
    except ImportError:
        pass
    except Exception as e:
        print(f"  [warn] ONNX validation failed: {e}")

    return onnx_path, meta_path
