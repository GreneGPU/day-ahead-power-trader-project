"""Rewrite the modeling data so that every input was public before the auction closed at 12:00 the day before.

    python scripts/collect_stages.py
    python scripts/build_in_time_data.py

Reads data/processed and writes data/in_time, with the same file and column names. The wind and sun forecasts come
from models that learned from weather forecasts issued two days ahead, retrained every month on earlier data only.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

from build_stage_test import ROOT, load, production
from intraday_power_quant.stages import only_known_in_time

SOURCE, TARGET = ROOT / "data" / "processed", ROOT / "data" / "in_time"
FILES = {"final_day_ahead_safe_modeling_dataset.csv": 1, "final_15min_day_ahead_safe_modeling_dataset.csv": 4}


def main() -> None:
    TARGET.mkdir(parents=True, exist_ok=True)
    _, system, weather, _ = load()
    with ProcessPoolExecutor(2) as pool:
        own = pd.concat(pool.map(production, [("wind", weather.index), ("sun", weather.index)]), axis=1)
    own.to_csv(TARGET / "wind_and_sun.csv")
    for name, rows_per_hour in FILES.items():
        frame = pd.read_csv(SOURCE / name)
        frame.index = pd.DatetimeIndex(pd.to_datetime(frame["HourUTC"], utc=True))
        found = only_known_in_time(frame, own, rows_per_hour)
        found.to_csv(TARGET / name, index=False)
        actual = system.reindex(frame.index.floor("h")).set_axis(frame.index)
        covered = own["wind"].reindex(frame.index.floor("h")).notna().to_numpy()
        misses = {column: [round(float((values[column] - actual[kind])[covered].abs().mean())) for values in (found, frame)]
                  for column, kind in (("wind_total_fc", "wind"), ("solar_fc", "sun"))}
        print(f"{name}: {len(found)} rows, {len(found.columns) - 2} inputs, own forecasts in {covered.mean():.0%} of rows, "
              f"missing values {int(found.isna().sum().sum())}, average miss in MW [own, official] {misses}")


if __name__ == "__main__":
    main()
