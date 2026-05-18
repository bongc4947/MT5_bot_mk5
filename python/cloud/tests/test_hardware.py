"""Tests for cloud.hardware — detection must never raise, and must classify sanely."""

from __future__ import annotations

from cloud.hardware import (
    detect_environment, detect_platform, suggest_batch_size,
    _classify_gpu, EnvInfo, Platform, DeviceClass,
)


def test_detect_environment_never_raises():
    env = detect_environment()
    assert isinstance(env, EnvInfo)
    assert env.cpu_cores >= 1
    assert env.ram_gb >= 0.0
    assert env.device in ("cuda", "mps", "cpu")


def test_detect_platform_returns_enum():
    p = detect_platform()
    assert isinstance(p, Platform)


def test_classify_gpu_thresholds():
    assert _classify_gpu(0.0)  == DeviceClass.CPU_ONLY
    assert _classify_gpu(2.0)  == DeviceClass.GPU_TINY
    assert _classify_gpu(6.0)  == DeviceClass.GPU_SMALL
    assert _classify_gpu(12.0) == DeviceClass.GPU_MEDIUM
    assert _classify_gpu(24.0) == DeviceClass.GPU_LARGE


def test_summary_is_stringable():
    env = detect_environment()
    s = env.summary()
    assert isinstance(s, str) and env.platform.value in s


def test_suggest_batch_size_is_power_of_two():
    for dc, vram in [(DeviceClass.GPU_LARGE, 40.0),
                     (DeviceClass.GPU_MEDIUM, 16.0),
                     (DeviceClass.CPU_ONLY, 0.0)]:
        env = EnvInfo(Platform.CLOUD, dc,
                      "cuda" if vram else "cpu", "X", vram, 32.0, 8, bool(vram), bool(vram))
        bs = suggest_batch_size(env)
        assert bs >= 16
        assert (bs & (bs - 1)) == 0, f"{bs} not a power of two"


def test_bigger_vram_gives_bigger_batch():
    big = EnvInfo(Platform.CLOUD, DeviceClass.GPU_LARGE, "cuda", "A100", 40.0, 64.0, 8, True, True)
    small = EnvInfo(Platform.CLOUD, DeviceClass.GPU_MEDIUM, "cuda", "T4", 16.0, 16.0, 4, True, True)
    assert suggest_batch_size(big) >= suggest_batch_size(small)


def test_as_dict_roundtrips_enum_values():
    env = detect_environment()
    d = env.as_dict()
    assert d["platform"] in {p.value for p in Platform}
    assert d["device_class"] in {c.value for c in DeviceClass}
