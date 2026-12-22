"""Correct the demand columns of the 15-minute modeling data, which ran ahead of time after October 2025.

    python scripts/repair_demand.py            # fetch the reference if needed, then write the corrected file
    python -m intraday_power_quant.cli walk-forward --data-dir data/processed --output-dir outputs/walk_forward

* ``load_fc``: 15 repeated hours were lost between October and March, so by March it was 15 hours early. The
  gaps are found by comparing with the day-ahead forecast for all of Denmark from Energy-Charts (CC BY 4.0).
* ``load_actual``: 4 hours early from the clock change on 26 October, found from settled consumption in DK1.

The original in data/raw is never changed. With an ENTSO-E key the columns can be downloaded again instead.
"""
from __future__ import annotations

import json
from pathlib import Path
import shutil
import sys
import time
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from intraday_power_quant.time_repair import find_lags, move_later  # noqa: E402

RAW, OUTPUT = ROOT / "data" / "raw", ROOT / "data" / "processed"
QUARTERS, HOURLY = "final_15min_day_ahead_safe_modeling_dataset.csv", "final_day_ahead_safe_modeling_dataset.csv"
LAGS = (96, 192, 672)


def reference_forecast(start: pd.Timestamp, end: pd.Timestamp) -> pd.Series:
    """Day-ahead demand forecast for all of Denmark, hourly, with its own timestamps."""
    path = OUTPUT / "denmark_demand_forecast.csv"
    if not path.exists():
        parts, first = [], start.normalize()
        while first <= end:
            last = min(first + pd.Timedelta(days=40), end)
            query = urlencode({"country": "dk", "production_type": "load", "forecast_type": "day-ahead",
                               "start": f"{first:%Y-%m-%d}", "end": f"{last:%Y-%m-%d}"})
            request = Request(f"https://api.energy-charts.info/public_power_forecast?{query}", headers={"User-Agent": "research-script"})
            with urlopen(request, timeout=60) as response:  # noqa: S310
                found = json.load(response)
            parts.append(pd.Series(found["forecast_values"], index=pd.to_datetime(found["unix_seconds"], unit="s", utc=True), dtype=float))
            first = last + pd.Timedelta(days=1)
            time.sleep(1)
        joined = pd.concat(parts)
        joined[~joined.index.duplicated()].sort_index().resample("1h").mean().rename("load_fc").to_csv(path)
    saved = pd.read_csv(path, index_col=0)["load_fc"]
    saved.index = pd.to_datetime(saved.index, utc=True)
    return saved


def known_history(frame: pd.DataFrame, name: str) -> pd.Series:
    """A quarter-hourly series rebuilt from its lag columns, reaching a week before the file starts."""
    pieces = [frame[f"{name}_lag_{lag}"].rename(None).set_axis(frame.index - pd.Timedelta(minutes=15 * lag)) for lag in LAGS]
    if name in frame:
        pieces.insert(0, frame[name])
    joined = pd.concat(pieces)
    return joined[~joined.index.duplicated()].sort_index()


def repaired(frame: pd.DataFrame, name: str, reference: pd.Series) -> tuple[pd.DataFrame, list[str]]:
    """The series and its lag columns at their right times, and when each hour was lost."""
    series = known_history(frame, name)
    hourly = series.resample("1h").mean()
    whole = hourly.interpolate(limit_direction="both")
    lags = find_lags(whole.to_numpy(), reference.reindex(hourly.index).to_numpy())
    fixed = pd.Series(move_later(whole.to_numpy(), lags), index=hourly.index)
    quarters = fixed.reindex(series.index.union(frame.index).floor("h").unique()).reindex(
        pd.date_range(series.index[0], frame.index[-1], freq="15min").floor("h"))
    quarters.index = pd.date_range(series.index[0], frame.index[-1], freq="15min")
    columns = {f"{name}_lag_{lag}": quarters.reindex(frame.index - pd.Timedelta(minutes=15 * lag)).to_numpy() for lag in LAGS}
    if name in frame:
        columns[name] = quarters.reindex(frame.index).to_numpy()
    moments = [str(hourly.index[i]) for i in np.flatnonzero(np.diff(lags) > 0) + 1]
    return pd.DataFrame(columns, index=frame.index), moments


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    source = pd.read_csv(RAW / QUARTERS)
    frame = source.set_axis(pd.to_datetime(source["HourUTC"], utc=True))
    settled = known_history(frame, "GrossConsumptionMWh").resample("1h").mean()
    result = source.copy()
    for name, reference in (("load_fc", reference_forecast(frame.index[0] - pd.Timedelta(days=8), frame.index[-1])),
                            ("load_actual", settled)):
        columns, moments = repaired(frame, name, reference)
        for column in columns:
            values = columns[column].to_numpy()
            result[column] = np.where(np.isfinite(values), values, source[column])
        print(name, "hours lost:", len(moments), moments)
    result.to_csv(OUTPUT / QUARTERS, index=False)
    shutil.copyfile(RAW / HOURLY, OUTPUT / HOURLY)
    changed = [column for column in source if not source[column].equals(result[column])]
    print("columns changed:", changed)


if __name__ == "__main__":
    main()
