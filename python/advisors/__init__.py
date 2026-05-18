"""advisors — off-hot-path advisors that emit priors, never positions.

Each advisor returns an `AdvisorSignal` (or None). The supervisor decides
how to fold the signal into the meta-controller; the advisor itself
never sizes, never places orders, and never bypasses the kill switch.
"""
from .quantagent_bridge import (
    AdvisorSignal,
    QuantAgentAdvisor,
    QuantAgentConfig,
    bars_to_kline_dict,
)

__all__ = [
    "AdvisorSignal",
    "QuantAgentAdvisor",
    "QuantAgentConfig",
    "bars_to_kline_dict",
]
