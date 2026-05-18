"""Tests for cloud.model_tiers — the cloud-train / local-infer tier guarantees."""

from __future__ import annotations

from cloud.hardware import EnvInfo, Platform, DeviceClass
from cloud.model_tiers import (
    TIERS, TIER_S, TIER_M, TIER_L,
    tier_for_training, local_deployable_tier, select_inference_tier,
)


def _env(device_class, device, vram, ram=16.0):
    return EnvInfo(Platform.CLOUD, device_class, device,
                   "GPU" if device == "cuda" else None,
                   vram, ram, 8, device == "cuda", device == "cuda")


# ---- tier ordering / monotonicity ------------------------------------------

def test_tiers_increase_in_capacity():
    assert TIER_S.approx_params < TIER_M.approx_params < TIER_L.approx_params
    assert TIER_S.infer_working_mb < TIER_M.infer_working_mb < TIER_L.infer_working_mb


# ---- training-side gating --------------------------------------------------

def test_tiny_gpu_trains_only_S():
    env = _env(DeviceClass.GPU_TINY, "cuda", 2.0)
    assert tier_for_training(env).name == "S"


def test_cpu_trains_only_S():
    env = _env(DeviceClass.CPU_ONLY, "cpu", 0.0)
    assert tier_for_training(env).name == "S"


def test_small_gpu_trains_up_to_M():
    env = _env(DeviceClass.GPU_SMALL, "cuda", 6.0)
    assert tier_for_training(env).name == "M"


def test_medium_gpu_trains_L():
    env = _env(DeviceClass.GPU_MEDIUM, "cuda", 16.0)
    assert tier_for_training(env).name == "L"


def test_requested_tier_capped_by_class():
    """Asking for L on a tiny GPU must cap down to S."""
    env = _env(DeviceClass.GPU_TINY, "cuda", 2.0)
    assert tier_for_training(env, requested="L").name == "S"


def test_requested_smaller_tier_honored():
    """Asking for S on a T4 must give S (don't force the biggest)."""
    env = _env(DeviceClass.GPU_MEDIUM, "cuda", 16.0)
    assert tier_for_training(env, requested="S").name == "S"


# ---- inference-side selection ----------------------------------------------

def test_local_deployable_floor_is_S():
    """Even a CPU-only box must be able to deploy at least Tier-S."""
    env = _env(DeviceClass.CPU_ONLY, "cpu", 0.0, ram=4.0)
    assert local_deployable_tier(env).name in ("S", "M", "L")


def test_tiny_gpu_can_still_infer_large_tier():
    """A 2GB GPU runs Tier-L inference fine (3M-param forward pass is cheap)."""
    env = _env(DeviceClass.GPU_TINY, "cuda", 2.0)
    # Tier-L infer working set ~51MB << 2GB → deployable
    assert local_deployable_tier(env).name == "L"


def test_select_inference_tier_picks_largest_available_runnable():
    env = _env(DeviceClass.GPU_MEDIUM, "cuda", 16.0)
    assert select_inference_tier(env, ["S", "M", "L"]).name == "L"
    assert select_inference_tier(env, ["S", "M"]).name == "M"
    assert select_inference_tier(env, ["S"]).name == "S"


def test_select_inference_tier_empty_returns_none():
    env = _env(DeviceClass.GPU_MEDIUM, "cuda", 16.0)
    assert select_inference_tier(env, []) is None


def test_select_inference_tier_auto_upgrades_when_bigger_appears():
    """The day a bigger ONNX is synced, select() picks it up — no code change."""
    env = _env(DeviceClass.GPU_MEDIUM, "cuda", 16.0)
    before = select_inference_tier(env, ["S"])
    after = select_inference_tier(env, ["S", "L"])
    assert before.name == "S"
    assert after.name == "L"
