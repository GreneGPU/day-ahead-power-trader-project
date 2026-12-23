"""Add the wind and sun forecasts the trading rules use to the website's forecast file.

    python scripts/build_in_time_data.py
    python scripts/enrich_deployment_features.py

They are the project's own forecasts, made from weather forecasts issued two days ahead. Energinet's day-ahead
forecast was used here before, but it is published at 18:00, after the auction has closed.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FORECASTS = ROOT / "deployment_data" / "predictions.csv.gz"
MANIFEST = ROOT / "deployment_data" / "manifest.json"
OWN = ROOT / "data" / "in_time" / "wind_and_sun.csv"
COLUMNS = {"Wind_Total_DayAhead_MW": "wind", "Solar_DayAhead_MW": "sun"}
OLD = ["Wind_Offshore_DayAhead_MW", "Wind_Onshore_DayAhead_MW", "Wind_Total_Intraday_MW", "Wind_Intraday_Revision_MW"]


def main() -> None:
    table = pd.read_csv(FORECASTS).drop(columns=OLD, errors="ignore")
    own = pd.read_csv(OWN, index_col=0)
    own.index = pd.to_datetime(own.index, utc=True)
    hours = pd.to_datetime(table["HourUTC"], utc=True).dt.floor("h")
    for column, name in COLUMNS.items():
        table[column] = own[name].reindex(hours).round(2).to_numpy()
    if table[list(COLUMNS)].isna().any().any():
        raise RuntimeError("The wind and sun forecasts do not cover every interval.")
    table.to_csv(FORECASTS, index=False, compression={"method": "gzip", "compresslevel": 9, "mtime": 0})
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    for key in ("feature_gap_filled_hours", "feature_gap_fill_source"):
        manifest.pop(key, None)
    manifest |= {"feature_columns": list(COLUMNS), "feature_source": "Own forecasts from weather forecasts issued two days ahead (Open-Meteo), DK1",
                 "feature_source_url": "https://open-meteo.com/en/docs/previous-runs-api"}
    MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Added {len(COLUMNS)} forecasts to {len(table)} intervals.")


if __name__ == "__main__":
    main()
