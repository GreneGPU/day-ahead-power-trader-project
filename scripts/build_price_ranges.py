"""Build the price range around the website's main forecast, and check it on the days it covers.

Run after export_walk_forward.py whenever the forecasts change:

    python scripts/build_price_ranges.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from intraday_power_quant.price_range import QUANTILES, check_ranges, price_ranges  # noqa: E402


def build(data_dir: Path) -> dict[str, object]:
    frame = pd.read_csv(data_dir / "predictions.csv.gz")
    times = pd.to_datetime(frame["HourUTC"], utc=True)
    ranges = price_ranges(times, frame["Prediction"], frame["Actual_Price"])
    wind = frame["Wind_Total_DayAhead_MW"]
    check = check_ranges(times, frame["Actual_Price"], ranges, wind)
    # The same recipe around a guess anyone can make: tomorrow repeats today's prices.
    guess = frame["Actual_Price"].shift(96)
    simple = price_ranges(times, guess, frame["Actual_Price"]).where(ranges["P50"].notna())
    first = check_ranges(times, frame["Actual_Price"], simple, wind)
    common = simple["P50"].notna()
    check["simple"] = {"days": first["days"], "inside": first["all"]["inside"], "width": first["all"]["width"], "loss": first["loss"],
                       "main_loss": check_ranges(times, frame["Actual_Price"], ranges.where(common), wind)["loss"]}
    output = pd.concat([frame["HourUTC"], ranges[list(QUANTILES)].round(3)], axis=1)
    output.to_csv(data_dir / "price_ranges.csv.gz", index=False,
                  compression={"method": "gzip", "compresslevel": 9, "mtime": 0})
    (data_dir / "price_range_check.json").write_text(json.dumps(check, indent=2) + "\n", encoding="utf-8")
    return check


if __name__ == "__main__":
    print(json.dumps(build(PROJECT_ROOT / "deployment_data"), indent=1))
