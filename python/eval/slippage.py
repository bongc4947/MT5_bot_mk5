"""slippage.py — per-symbol cost models for realistic backtests."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Literal


@dataclass(frozen=True)
class SymbolCostModel:
    symbol:                       str
    typical_spread:               float          # in price units
    spread_vol_mult:              float = 1.5
    impact_coef:                  float = 0.0
    typical_lot:                  float = 1.0
    swap_long_per_lot_per_day:    float = 0.0
    swap_short_per_lot_per_day:   float = 0.0
    commission_per_lot:           float = 0.0


def realized_cost(
    *,
    cost_model: SymbolCostModel,
    side: Literal[-1, 1],
    lot: float,
    vol_state: float,
    holding_bars: int,
    bar: str = "M5",
) -> float:
    """Total round-trip cost in price units (subtract from gross PnL)."""
    if lot <= 0:
        return 0.0
    vol_state = max(0.0, min(1.0, float(vol_state)))

    spread_cost = cost_model.typical_spread * (1.0 + cost_model.spread_vol_mult * vol_state)
    impact_cost = cost_model.impact_coef * (lot / max(1e-9, cost_model.typical_lot))
    commission = cost_model.commission_per_lot * lot

    days = _holding_days(holding_bars, bar)
    swap_per_day = cost_model.swap_long_per_lot_per_day if side > 0 else cost_model.swap_short_per_lot_per_day
    swap_cost = swap_per_day * days * lot
    # Convention: positive swap_cost = cost; broker swaps may be either sign
    swap_cost = max(0.0, -swap_cost) if swap_per_day < 0 else swap_cost

    return float(spread_cost + impact_cost + commission + swap_cost)


def load_cost_models(path: Path) -> dict[str, SymbolCostModel]:
    import yaml
    raw = yaml.safe_load(Path(path).read_text())
    out: dict[str, SymbolCostModel] = {}
    if not raw:
        return out
    for sym, cfg in raw.items():
        out[sym] = SymbolCostModel(
            symbol=sym,
            typical_spread=float(cfg.get("typical_spread", 0.0)),
            spread_vol_mult=float(cfg.get("spread_vol_mult", 1.5)),
            impact_coef=float(cfg.get("impact_coef", 0.0)),
            typical_lot=float(cfg.get("typical_lot", 1.0)),
            swap_long_per_lot_per_day=float(cfg.get("swap_long_per_lot_per_day", 0.0)),
            swap_short_per_lot_per_day=float(cfg.get("swap_short_per_lot_per_day", 0.0)),
            commission_per_lot=float(cfg.get("commission_per_lot", 0.0)),
        )
    return out


_BAR_BARS_PER_DAY = {"M1": 1440, "M5": 288, "M15": 96, "H1": 24, "H4": 6, "D1": 1}


def _holding_days(holding_bars: int, bar: str) -> float:
    return holding_bars / float(_BAR_BARS_PER_DAY.get(bar, 288))
