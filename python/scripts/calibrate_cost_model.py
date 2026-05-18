"""calibrate_cost_model.py — fit SymbolCostModel from historical fills.

Input: CSV with columns at minimum:
    symbol, fill_price, signal_price, lot, holding_bars, vol_state, swap_paid

Output: YAML matching configs/cost_models.yaml schema.

Procedure:
    typical_spread = median |fill_price - signal_price| at vol_state ≤ 0.33
    spread_vol_mult = (median |slip| at vol≥0.67) / (median |slip| at vol≤0.33)
    impact_coef    = OLS slope of |slip| on lot, after spread subtracted
    swap_*         = mean swap_paid per (lot * holding_days) by side
    commission_per_lot taken from --commission flag (broker-advertised)

Re-calibrate quarterly per docs/design/12_backtester_spec.md.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import yaml


def calibrate_one(df: pd.DataFrame, *, commission_per_lot: float = 0.0,
                  bar: str = "M5") -> dict:
    df = df.copy()
    df["abs_slip"] = (df["fill_price"] - df["signal_price"]).abs()

    low_vol = df[df["vol_state"] <= 0.33]
    hi_vol  = df[df["vol_state"] >= 0.67]
    typical_spread = float(low_vol["abs_slip"].median()) if len(low_vol) > 5 else \
                    float(df["abs_slip"].median())

    if len(low_vol) > 5 and len(hi_vol) > 5 and low_vol["abs_slip"].median() > 0:
        spread_vol_mult = float(hi_vol["abs_slip"].median() / low_vol["abs_slip"].median())
    else:
        spread_vol_mult = 1.5

    # Linear impact: slip_excess = slip - typical_spread; slope vs lot
    df["slip_excess"] = df["abs_slip"] - typical_spread
    valid = df[df["lot"] > 0]
    if len(valid) > 10 and valid["lot"].std() > 0:
        slope, intercept = np.polyfit(valid["lot"], valid["slip_excess"], 1)
        impact_coef = float(max(0.0, slope))
        typical_lot = float(valid["lot"].median())
    else:
        impact_coef = 0.0
        typical_lot = 0.10

    # Swap per lot per day, split by side (sign of position)
    bar_to_per_day = {"M1": 1440, "M5": 288, "M15": 96, "H1": 24, "H4": 6, "D1": 1}
    bpd = bar_to_per_day.get(bar, 288)
    df["holding_days"] = df["holding_bars"] / bpd
    long_rows  = df[df["side"] > 0]
    short_rows = df[df["side"] < 0]

    swap_long = _mean_swap_per_lot_day(long_rows)
    swap_short = _mean_swap_per_lot_day(short_rows)

    return {
        "typical_spread":             round(typical_spread, 8),
        "spread_vol_mult":            round(spread_vol_mult, 4),
        "impact_coef":                round(impact_coef, 8),
        "typical_lot":                round(typical_lot, 4),
        "swap_long_per_lot_per_day":  round(swap_long, 6),
        "swap_short_per_lot_per_day": round(swap_short, 6),
        "commission_per_lot":         float(commission_per_lot),
    }


def _mean_swap_per_lot_day(df: pd.DataFrame) -> float:
    if len(df) == 0:
        return 0.0
    denom = df["lot"] * df["holding_days"]
    valid = denom > 0
    if not valid.any():
        return 0.0
    return float((df.loc[valid, "swap_paid"] / denom[valid]).mean())


def _main(argv: list[str]) -> int:
    p = argparse.ArgumentParser(description="Calibrate SymbolCostModel from fills.")
    p.add_argument("--input", type=Path, required=True,
                   help="CSV with symbol, fill_price, signal_price, lot, holding_bars, vol_state, swap_paid, side")
    p.add_argument("--out",   type=Path, required=True, help="YAML output path")
    p.add_argument("--commission-per-lot", type=float, default=0.0)
    p.add_argument("--bar",   default="M5")
    args = p.parse_args(argv)

    df = pd.read_csv(args.input)
    needed = {"symbol", "fill_price", "signal_price", "lot",
              "holding_bars", "vol_state", "swap_paid", "side"}
    missing = needed - set(df.columns)
    if missing:
        raise SystemExit(f"missing columns: {missing}")

    out: dict = {}
    for sym, grp in df.groupby("symbol"):
        if len(grp) < 30:
            print(f"[skip] {sym}: only {len(grp)} fills (need >= 30)")
            continue
        out[sym] = calibrate_one(grp, commission_per_lot=args.commission_per_lot,
                                 bar=args.bar)
        print(f"[ok]   {sym}: {len(grp)} fills calibrated")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(yaml.safe_dump(out, sort_keys=True))
    print(f"\nwrote {args.out}  ({len(out)} symbols)")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main(sys.argv[1:]))
