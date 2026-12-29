"""Save what Energinet paid for reserves in western Denmark over the days the lab tests on.

    python scripts/import_reserve_prices.py

Writes deployment_data/reserve_prices.csv.gz, in EUR for each MW and hour. It starts two days early, because an offer is
made from the prices of the day before. FCR is the frequency reserve, mFRR (upward) the manual one.
"""
from __future__ import annotations

import json
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen

import pandas as pd

DATA = Path(__file__).resolve().parents[1] / "deployment_data"
SOURCES = {"fcr": ("FcrDK1", "HourUTC", "FCRdk_EUR", {}),
           "mfrr": ("mFRRCapacityMarket", "TimeUTC", "UpPriceEUR", {"filter": json.dumps({"PriceArea": ["DK1"]})})}


def main() -> None:
    times = pd.to_datetime(pd.read_csv(DATA / "predictions.csv.gz")["HourUTC"], utc=True)
    first, last = times.min().floor("D") - pd.Timedelta(days=2), times.max().ceil("D") + pd.Timedelta(days=1)
    found = {}
    for name, (dataset, time_column, price, extra) in SOURCES.items():
        query = urlencode({"start": f"{first:%Y-%m-%d}", "end": f"{last:%Y-%m-%d}", "limit": 0, "columns": f"{time_column},{price}", **extra})
        with urlopen(f"https://api.energidataservice.dk/dataset/{dataset}?{query}", timeout=60) as answer:
            rows = pd.DataFrame(json.load(answer)["records"])
        found[name] = rows.set_index(pd.to_datetime(rows[time_column], utc=True))[price].astype(float)
    table = pd.DataFrame(found).sort_index()
    needed = pd.date_range(times.min().floor("h") - pd.Timedelta(days=1), times.max().floor("h"), freq="h")
    if table.reindex(needed).isna().any().any():
        raise SystemExit("Some hours have no reserve price.")
    table.index = table.index.strftime("%Y-%m-%dT%H:%M:%SZ")
    table.rename_axis("HourUTC").round(4).to_csv(DATA / "reserve_prices.csv.gz", compression={"method": "gzip", "mtime": 0})
    print(f"{len(table)} hours, {table.index[0]} to {table.index[-1]}")


if __name__ == "__main__":
    main()
