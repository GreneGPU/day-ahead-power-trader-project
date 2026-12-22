"""Test whether the price range improves trading, on every day that has a range.

    python scripts/build_range_trading.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from api.index import _load_deployment_results  # noqa: E402
from intraday_power_quant.custom_strategy import prepare_custom_signals, run_custom_strategy, size_multipliers  # noqa: E402
from intraday_power_quant.lab_presets import preset_request, presets_for_setup  # noqa: E402
from intraday_power_quant.prop_trading import PropConfig, simulate_prop_positions_with_eod_imbalance  # noqa: E402
from intraday_power_quant.range_trading import (  # noqa: E402
    CAUTION_LEVELS, SMALLEST_SIZE, careful_prices, describe_days, edge_over_range, likely_difference,
    plan_battery_day, plan_result,
)
from intraday_power_quant.trading import BatteryConfig  # noqa: E402


def build() -> dict:
    history = _load_deployment_results()[0]
    history = history[history["Range_P50"].notna()].reset_index(drop=True)
    day = history["HourUTC"].dt.tz_convert("Europe/Copenhagen").dt.date.to_numpy()
    low, middle, high = (history[f"Range_{name}_DKK"] for name in ("P10", "P50", "P90"))

    def daily(intervals: pd.DataFrame) -> np.ndarray:
        return intervals["Cashflow"].groupby(day).sum().to_numpy()

    result: dict = {"days": len(np.unique(day)), "start": str(day.min()), "end": str(day.max()), "rules": {}}
    for setup in ("prop", "battery"):
        rows = []
        for preset in presets_for_setup(setup):
            request = preset_request(preset, setup)
            frame = prepare_custom_signals(history, request)
            action = frame["Requested_Action"].to_numpy()
            ratio = edge_over_range(frame["HourUTC"], action, low, middle, high)
            base = daily(run_custom_strategy(frame, request)[0])
            skip = daily(run_custom_strategy(frame.assign(Requested_Action=np.where(ratio >= 1, action, "hold")), request)[0])
            row = {"name": preset["name"], "now": describe_days(base),
                   "skip": {**describe_days(skip), "difference": likely_difference(skip, base)},
                   "kept": float((ratio >= 1).sum() / max(1, (action != "hold").sum()))}
            if setup == "prop":
                size = size_multipliers(frame["Custom_Signal"], request) * np.clip(ratio, SMALLEST_SIZE, 1)
                sized = frame.assign(Signal_Action=np.where(ratio > SMALLEST_SIZE, action, "hold"), Size_Multiplier=size)
                smaller = daily(simulate_prop_positions_with_eod_imbalance(sized, PropConfig(**request.prop.model_dump()))[0])
                row["smaller"] = {**describe_days(smaller), "difference": likely_difference(smaller, base)}
            rows.append(row)
        result["rules"][setup] = rows

    battery = BatteryConfig(**preset_request(presets_for_setup("battery")[0], "battery").battery.model_dump())
    actual = history["Actual_Price_DKK"].to_numpy()
    days = [np.flatnonzero(day == this) for this in np.unique(day)]

    def planned(buy: pd.Series, sell: pd.Series) -> tuple[np.ndarray, float]:
        plans = [(rows, *plan_battery_day(buy.to_numpy()[rows], sell.to_numpy()[rows], battery)) for rows in days]
        return (np.array([plan_result(c, d, actual[rows], battery) for rows, c, d in plans]),
                float(sum(c.sum() for _, c, _ in plans) * battery.charge_efficiency / battery.capacity_mwh))

    forecast = history["Prediction_DKK"]
    base, cycles = planned(forecast, forecast)
    plans = [{"name": "One forecast, no range", "cycles": cycles, **describe_days(base)}]
    for caution in CAUTION_LEVELS:
        values, cycles = planned(*careful_prices(low, middle, high, caution))
        plans.append({"caution": caution, "cycles": cycles, **describe_days(values), "difference": likely_difference(values, base)})
    best, cycles = planned(history["Actual_Price_DKK"], history["Actual_Price_DKK"])
    result["battery_plans"] = plans
    result["perfect"] = {"cycles": cycles, **describe_days(best)}
    return result


if __name__ == "__main__":
    built = build()
    path = ROOT / "public" / "data" / "range-trading.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(built, separators=(",", ":")), encoding="utf-8")
    for plan in built["battery_plans"]:
        print({k: round(v, 3) if isinstance(v, float) else v for k, v in plan.items()})
    for setup, rows in built["rules"].items():
        for kind in ("skip", "smaller"):
            tested = [row for row in rows if kind in row]
            if tested:
                print(setup, kind, "clearly better", sum(r[kind]["difference"][0] > 0 for r in tested), "clearly worse",
                      sum(r[kind]["difference"][1] < 0 for r in tested), "milder worst days",
                      sum(r[kind]["worst_days"] > r["now"]["worst_days"] for r in tested), "of", len(tested))
