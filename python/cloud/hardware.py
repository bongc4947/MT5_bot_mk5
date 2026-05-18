"""hardware.py — one detector used by BOTH the cloud trainer and the local
inference loop.

It answers two questions:
    1. WHERE am I running?   (Kaggle / Colab / generic cloud / local)
    2. WHAT can this box do? (CUDA tier / MPS / CPU-only, with VRAM + RAM)

The cloud trainer uses it to pick batch size + which model tier to train.
The local inference loop ("EA") uses it to pick which model tier to LOAD,
so a 2 GB laptop GPU runs the small ONNX and a 16 GB box runs the large one,
with zero code change between them.

Pure stdlib + psutil. `torch` is probed only if importable — never required.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Optional


class Platform(str, Enum):
    KAGGLE = "kaggle"
    COLAB  = "colab"
    CLOUD  = "cloud"      # RunPod / vast.ai / Lambda / Paperspace / generic
    LOCAL  = "local"


class DeviceClass(str, Enum):
    """Coarse compute class — drives batch size + trainable model tier."""
    CPU_ONLY   = "cpu_only"        # no usable accelerator
    GPU_TINY   = "gpu_tiny"        # < 4 GB VRAM   (e.g. MX250, GTX 1050)
    GPU_SMALL  = "gpu_small"       # 4-8 GB VRAM   (RTX 3050/4060 laptop)
    GPU_MEDIUM = "gpu_medium"      # 8-16 GB VRAM  (RTX 4070/4080, T4, P100)
    GPU_LARGE  = "gpu_large"       # 16 GB+ VRAM   (A100, H100, RTX 6000 Ada)
    MPS        = "mps"             # Apple-silicon unified memory


@dataclass
class EnvInfo:
    platform:     Platform
    device_class: DeviceClass
    device:       str                  # 'cuda' | 'mps' | 'cpu'
    gpu_name:     Optional[str]
    vram_gb:      float
    ram_gb:       float
    cpu_cores:    int
    torch_cuda:   bool
    amp_ok:       bool                  # mixed-precision recommended
    notes:        list = field(default_factory=list)

    def summary(self) -> str:
        return (f"[{self.platform.value}] device={self.device} "
                f"class={self.device_class.value} "
                f"gpu={self.gpu_name or 'none'} "
                f"vram={self.vram_gb:.1f}GB ram={self.ram_gb:.1f}GB "
                f"cores={self.cpu_cores} amp={self.amp_ok}")

    def as_dict(self) -> dict:
        d = dict(self.__dict__)
        d["platform"] = self.platform.value
        d["device_class"] = self.device_class.value
        return d


# ---------------------------------------------------------------------------
# Platform detection
# ---------------------------------------------------------------------------

def detect_platform() -> Platform:
    if Path("/kaggle/working").exists() or os.environ.get("KAGGLE_KERNEL_RUN_TYPE"):
        return Platform.KAGGLE
    try:
        import google.colab  # noqa: F401
        return Platform.COLAB
    except Exception:
        pass
    if os.environ.get("COLAB_GPU") or os.environ.get("COLAB_RELEASE_TAG"):
        return Platform.COLAB
    if Path("/workspace").is_dir() and os.access("/workspace", os.W_OK):
        return Platform.CLOUD
    return Platform.LOCAL


# ---------------------------------------------------------------------------
# Hardware probing
# ---------------------------------------------------------------------------

def _ram_gb() -> float:
    try:
        import psutil
        return psutil.virtual_memory().total / 1e9
    except Exception:
        # Fallback: os.sysconf on POSIX, else unknown
        try:
            return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9
        except Exception:
            return 0.0


def _nvidia_smi_vram() -> tuple[Optional[str], float]:
    """Returns (gpu_name, vram_gb) via nvidia-smi, or (None, 0.0)."""
    if shutil.which("nvidia-smi") is None:
        return None, 0.0
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=8,
        )
        if out.returncode != 0 or not out.stdout.strip():
            return None, 0.0
        first = out.stdout.strip().splitlines()[0]
        name, mem_mib = [p.strip() for p in first.split(",")]
        return name, float(mem_mib) / 1024.0
    except Exception:
        return None, 0.0


def _classify_gpu(vram_gb: float) -> DeviceClass:
    if vram_gb >= 16.0:
        return DeviceClass.GPU_LARGE
    if vram_gb >= 8.0:
        return DeviceClass.GPU_MEDIUM
    if vram_gb >= 4.0:
        return DeviceClass.GPU_SMALL
    if vram_gb > 0.0:
        return DeviceClass.GPU_TINY
    return DeviceClass.CPU_ONLY


def detect_environment() -> EnvInfo:
    """Full probe. Safe to call on any box; never raises."""
    platform = detect_platform()
    ram = _ram_gb()
    cores = os.cpu_count() or 1
    notes: list[str] = []

    device = "cpu"
    gpu_name: Optional[str] = None
    vram = 0.0
    torch_cuda = False
    amp_ok = False

    # Probe torch if available — authoritative for device + VRAM.
    try:
        import torch  # type: ignore
        if torch.cuda.is_available():
            torch_cuda = True
            device = "cuda"
            props = torch.cuda.get_device_properties(0)
            gpu_name = props.name
            vram = props.total_memory / 1e9
            amp_ok = True
        elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            device = "mps"
            gpu_name = "Apple-MPS"
            vram = ram        # unified memory
            amp_ok = False
    except Exception:
        pass

    # If torch missed the GPU, fall back to nvidia-smi (e.g. CPU-only torch
    # installed but a real CUDA card present — common laptop mistake).
    if device == "cpu":
        smi_name, smi_vram = _nvidia_smi_vram()
        if smi_name:
            gpu_name = smi_name
            vram = smi_vram
            notes.append(
                "NVIDIA GPU present but torch.cuda unavailable — install CUDA "
                "torch to use it for training (inference can still use ONNX-CUDA)."
            )

    if device == "mps":
        device_class = DeviceClass.MPS
    elif device == "cuda" or vram > 0:
        device_class = _classify_gpu(vram)
    else:
        device_class = DeviceClass.CPU_ONLY

    if device_class == DeviceClass.GPU_TINY:
        notes.append(
            f"GPU '{gpu_name}' has only {vram:.1f}GB VRAM — fine for INFERENCE, "
            "too small to TRAIN a transformer. Train in the cloud (Kaggle T4)."
        )

    return EnvInfo(
        platform=platform, device_class=device_class, device=device,
        gpu_name=gpu_name, vram_gb=vram, ram_gb=ram, cpu_cores=cores,
        torch_cuda=torch_cuda, amp_ok=amp_ok, notes=notes,
    )


# ---------------------------------------------------------------------------
# Batch-size heuristic (training side)
# ---------------------------------------------------------------------------

def suggest_batch_size(env: EnvInfo, *, per_sample_bytes: int = 65_536) -> int:
    """Pick a power-of-two batch size from the VRAM (or RAM, for CPU) budget.

    per_sample_bytes ≈ activation + grad + optimizer footprint of ONE training
    sample for the chosen model tier. 64 KB is a sane default for the Tier-M
    PatchTST; the trainer passes the tier's real figure.
    """
    if env.device == "cuda":
        budget = env.vram_gb * 0.80 * 1e9
    elif env.device == "mps":
        budget = env.ram_gb * 0.45 * 1e9
    else:
        budget = env.ram_gb * 0.30 * 1e9
    est = int(budget // max(1, per_sample_bytes))
    ladder = [16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768]
    fit = [b for b in ladder if b <= est]
    return fit[-1] if fit else ladder[0]


if __name__ == "__main__":
    e = detect_environment()
    print(e.summary())
    for n in e.notes:
        print(f"  note: {n}")
    print(f"  suggested batch size: {suggest_batch_size(e)}")
