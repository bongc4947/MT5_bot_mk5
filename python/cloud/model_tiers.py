"""model_tiers.py — the Tier-S / Tier-M / Tier-L transformer registry.

The central guarantee of the cloud-train / local-infer split:

    The cloud may train a model as large as the cloud GPU allows, but the
    pipeline ALWAYS also produces Tier-S, and the local inference loop ALWAYS
    loads the largest tier whose ONNX fits the local device. So there is
    always a deployable model for the user's current hardware, and the day
    they upgrade, the SAME detector picks a bigger tier with no code change.

Architecture is PatchTST (channel-independent patch transformer) — see
docs/design/15. Each tier is the same architecture at a different width/depth.

A tier is "deployable" on a device if its estimated ONNX inference working
set fits inside the device's memory headroom. Tier-S is sized so it runs on
a 2 GB laptop GPU AND on CPU — i.e. the floor is the user's current MX250.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from .hardware import DeviceClass, EnvInfo


@dataclass(frozen=True)
class ModelTier:
    name:        str          # 'S' | 'M' | 'L'
    label:       str          # human name
    d_model:     int
    n_heads:     int
    n_layers:    int
    d_ff:        int
    patch_len:   int
    dropout:     float
    # capacity / footprint estimates (filled by _finalize)
    approx_params:        int = 0
    approx_onnx_mb:       float = 0.0
    infer_working_mb:     float = 0.0     # peak RAM/VRAM for a batch-1 forward pass
    min_train_vram_gb:    float = 0.0     # VRAM needed to TRAIN this tier

    def describe(self) -> str:
        return (f"Tier-{self.name} ({self.label}): "
                f"d_model={self.d_model} layers={self.n_layers} heads={self.n_heads} "
                f"~{self.approx_params/1e6:.1f}M params, "
                f"ONNX~{self.approx_onnx_mb:.1f}MB, infer~{self.infer_working_mb:.0f}MB, "
                f"train on >= {_TIER_MIN_TRAIN_CLASS[self.name]}")


# Reference training batch per tier (realistic — larger tiers use smaller
# batches because each sample costs more activation memory) and the rough
# patch-sequence length the encoder sees.
_REF_TRAIN_BATCH = {"S": 2048, "M": 1024, "L": 512}
_N_PATCHES = 64


def _estimate(d_model: int, n_layers: int, d_ff: int,
              n_heads: int, patch_len: int, dropout: float,
              name: str, label: str) -> ModelTier:
    """Fill capacity/footprint estimates for a PatchTST tier.

    Param count per transformer encoder layer ≈
        attention: 4 * d_model^2   (q,k,v,o projections)
        FFN:       2 * d_model * d_ff
        layernorm: ~4 * d_model
    plus patch embedding, positional, and the multi-task heads.

    Training VRAM is dominated by *activations*, not weights:
        act_bytes ≈ batch * n_patches * d_model * n_layers * 2(fp16) * overhead
    The weight/grad/Adam term (params * 4B * 4) is added on top.
    """
    per_layer = 4 * d_model * d_model + 2 * d_model * d_ff + 4 * d_model
    embed = patch_len * d_model + _N_PATCHES * d_model        # patch proj + pos
    heads = d_model * (3 + 1 + 5 + 1)                          # dir/vol/quantile/fill
    params = n_layers * per_layer + embed + heads

    onnx_mb = params * 4 / 1e6                                 # float32 weights

    # Inference working set (batch-1 forward): weights + a few activation
    # buffers. Short sequence + shallow stack → ~4x the weight size.
    infer_mb = max(2.0, onnx_mb * 4.0)

    # Training VRAM: activations (dominant) + weights/grads/optimizer state.
    ref_batch = _REF_TRAIN_BATCH[name]
    act_overhead = 6          # attention scores + FFN intermediates + grads
    act_bytes = ref_batch * _N_PATCHES * d_model * n_layers * 2 * act_overhead
    wts_bytes = params * 4 * 4                                 # w + grad + Adam m,v
    train_vram = (act_bytes + wts_bytes) / 1e9 * 1.3           # +30% fragmentation

    return ModelTier(
        name=name, label=label, d_model=d_model, n_heads=n_heads,
        n_layers=n_layers, d_ff=d_ff, patch_len=patch_len, dropout=dropout,
        approx_params=int(params), approx_onnx_mb=round(onnx_mb, 2),
        infer_working_mb=round(infer_mb, 1),
        min_train_vram_gb=round(max(0.5, train_vram), 1),
    )


# --- the three tiers --------------------------------------------------------
# Tier-S is deliberately sized so its inference working set (~tens of MB) fits
# the user's current 2 GB MX250 with huge headroom AND runs on CPU in a few ms.

TIER_S = _estimate(d_model=64,  n_layers=2, d_ff=128, n_heads=4,
                   patch_len=16, dropout=0.10, name="S", label="Scout")
TIER_M = _estimate(d_model=128, n_layers=4, d_ff=256, n_heads=8,
                   patch_len=16, dropout=0.10, name="M", label="Hunter")
TIER_L = _estimate(d_model=256, n_layers=6, d_ff=512, n_heads=8,
                   patch_len=16, dropout=0.15, name="L", label="Apex")

TIERS: dict[str, ModelTier] = {"S": TIER_S, "M": TIER_M, "L": TIER_L}
_ORDER = ["S", "M", "L"]

# PatchTST is small enough that VRAM rarely binds — the real limit on a weak
# GPU is COMPUTE THROUGHPUT (an MX250 would need hours/epoch for Tier-L).
# So training is gated on device CLASS, which already encodes that judgment.
_CLASS_MAX_TRAIN_TIER = {
    DeviceClass.CPU_ONLY:   "S",     # works, but slow — last resort
    DeviceClass.GPU_TINY:   "S",     # MX250 etc.: inference-grade only
    DeviceClass.MPS:        "M",     # Apple silicon: comfortable up to M
    DeviceClass.GPU_SMALL:  "M",     # 4-8 GB: M trains in reasonable time
    DeviceClass.GPU_MEDIUM: "L",     # T4 / P100 / 4070: full Tier-L
    DeviceClass.GPU_LARGE:  "L",     # A100 / H100: Tier-L, large batch
}
# Smallest device class on which each tier trains in a *practical* time.
_TIER_MIN_TRAIN_CLASS = {
    "S": "GPU_TINY / CPU",
    "M": "GPU_SMALL (4-8GB)",
    "L": "GPU_MEDIUM (Kaggle T4)",
}


# ---------------------------------------------------------------------------
# Training-side: which tier can THIS (cloud) box train?
# ---------------------------------------------------------------------------

def tier_for_training(env: EnvInfo, *, requested: str = "auto") -> ModelTier:
    """Pick the tier to train, gated on device CLASS (compute throughput).

    requested='auto' → the largest tier this device class trains practically.
    requested='S'/'M'/'L' → that tier, capped down to what the class supports.

    A VRAM-fit guard is applied on top: if the requested tier somehow exceeds
    the box's VRAM it is capped further (rare — PatchTST is small).
    """
    cap_name = _CLASS_MAX_TRAIN_TIER.get(env.device_class, "S")
    cap_rank = _ORDER.index(cap_name)

    if requested == "auto":
        want_rank = cap_rank
    else:
        r = requested.upper()
        want_rank = _ORDER.index(r) if r in TIERS else cap_rank
    chosen_rank = min(want_rank, cap_rank)

    # Secondary VRAM-fit guard (only meaningful on a real CUDA device).
    if env.device == "cuda" and env.vram_gb > 0:
        while chosen_rank > 0 and TIERS[_ORDER[chosen_rank]].min_train_vram_gb > env.vram_gb:
            chosen_rank -= 1

    return TIERS[_ORDER[chosen_rank]]


# ---------------------------------------------------------------------------
# Inference-side ("EA"): which tier can the LOCAL box RUN?
# ---------------------------------------------------------------------------

def local_deployable_tier(env: EnvInfo, *, safety_headroom: float = 0.50) -> ModelTier:
    """Largest tier whose inference working set fits the local device.

    On a GPU, budget = vram * (1 - safety_headroom) to leave room for the OS,
    other apps, and ONNX-Runtime arenas. On CPU, budget against RAM.
    Tier-S is the floor — it is guaranteed to fit any box this code runs on.
    """
    if env.device in ("cuda", "mps") and env.vram_gb > 0:
        budget_mb = env.vram_gb * (1.0 - safety_headroom) * 1024
    else:
        budget_mb = env.ram_gb * 0.25 * 1024     # CPU inference: 25% of RAM

    fits = [TIERS[k] for k in _ORDER if TIERS[k].infer_working_mb <= budget_mb]
    return fits[-1] if fits else TIER_S


def select_inference_tier(env: EnvInfo, available: list[str]) -> Optional[ModelTier]:
    """From the ONNX tiers actually present on disk (`available`), pick the
    largest one the local box can run. Returns None if `available` is empty.

    This is what the live loop calls at start-up and after every model sync:
    it never loads a model the hardware can't run, and it auto-upgrades the
    moment a bigger tier appears AND the hardware can handle it.
    """
    if not available:
        return None
    deployable = local_deployable_tier(env)
    deployable_rank = _ORDER.index(deployable.name)
    present = sorted(
        [TIERS[a.upper()] for a in available if a.upper() in TIERS],
        key=lambda t: _ORDER.index(t.name),
    )
    runnable = [t for t in present if _ORDER.index(t.name) <= deployable_rank]
    if runnable:
        return runnable[-1]
    # Nothing the box can comfortably run — fall back to the smallest present
    # tier (Tier-S always fits; this only triggers if S itself is absent).
    return present[0] if present else None


def all_tiers_summary() -> str:
    return "\n".join(TIERS[k].describe() for k in _ORDER)


if __name__ == "__main__":
    from .hardware import detect_environment
    env = detect_environment()
    print(env.summary(), "\n")
    print(all_tiers_summary(), "\n")
    print("train tier (auto) :", tier_for_training(env).describe())
    print("local deployable  :", local_deployable_tier(env).describe())
