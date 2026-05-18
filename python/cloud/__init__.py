"""mk5 cloud-training + hardware-adaptivity package.

    hardware.py      detect platform (kaggle/colab/cloud/local) + device tier
    model_tiers.py   Tier-S/M/L transformer configs + local-deployable guarantee
    notebook_entry   paste-into-Kaggle entrypoint (added in the training build)
    train_cloud      hardware-aware training driver (added in the training build)
"""

from __future__ import annotations

from .hardware import detect_environment, EnvInfo, Platform, DeviceClass  # noqa: F401
from .model_tiers import (  # noqa: F401
    TIERS, ModelTier, tier_for_training, local_deployable_tier,
    select_inference_tier,
)
