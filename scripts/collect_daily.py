"""Collect what the daily forecast needs: prices, gas, reservoirs, imbalance prices, reserve prices, measured wind and sun, and weather forecasts.

    python scripts/collect_daily.py

Free and without a key. Keeps everything in data/daily (not in git) and only asks for what is new, so the first run
takes several minutes and later ones about one. Energinet allows about one request a minute for each dataset.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
import json
from pathlib import Path
import re
import sys
import time
from urllib.parse import urlencode

import pandas as pd

from collect_stages import PLACES, SUN, WEATHER, WEATHER_FROM, WEATHER_MODELS, WIND, ask, collect_reservoirs

FOLDER = Path(__file__).resolve().parents[1] / "data" / "daily"
AREAS = ["DK1", "DE", "NO2", "SE3"]
QUARTERS_FROM = "2025-10-01"  # prices are set for each quarter-hour from this day, for each hour before it
AGAIN = 6  # days fetched once more, because late corrections happen


def fetch(url: str, tries: int = 6, timeout: float = 60):
    """Ask again after a dropped connection, a busy server or a limit, so that one hiccup does not cost the day."""
    for attempt in range(1, tries + 1):
        try:
            return ask(url, timeout=timeout)
        except OSError as error:  # covers timeouts, dropped connections and HTTP errors
            code = getattr(error, "code", None)
            if attempt == tries or (code is not None and code != 429 and code < 500):
                raise
            told = re.search(rb"again in (\d+) seconds", error.read()) if code == 429 else None
            wait = min(int(told.group(1)), 310) + 3 if told else 65 if code == 429 else 5 * attempt
            print(f"{url.split('?')[0]}: {error}, trying again in {wait} seconds", flush=True)
            time.sleep(wait)


def energinet(dataset: str, **query) -> list[dict]:
    return fetch(f"https://api.energidataservice.dk/dataset/{dataset}?" + urlencode({"limit": 0, **query}))["records"]


def read(name: str) -> pd.DataFrame | None:
    path = FOLDER / f"{name}.csv"
    if not path.exists():
        return None
    table = pd.read_csv(path, index_col=0)
    table.index = pd.to_datetime(table.index, utc=True)
    return table


def keep(name: str, new: pd.DataFrame) -> pd.DataFrame:
    """Add new rows to what is stored; where both have a time, the new value wins unless it is empty."""
    old = read(name)
    table = new if old is None else new.combine_first(old)
    table = table[~table.index.duplicated(keep="last")].sort_index()
    table.to_csv(FOLDER / f"{name}.csv")
    return table


def since(name: str, first: str) -> str:
    old = read(name)
    return first if old is None else max(first, f"{old.dropna(how='all').index[-1] - pd.Timedelta(days=AGAIN):%Y-%m-%d}")


def by_area(rows: list[dict]) -> pd.DataFrame:
    table = pd.DataFrame(rows).set_axis(["time", "area", "price"], axis=1).pivot_table(index="time", columns="area", values="price", aggfunc="last")
    table.index = pd.to_datetime(table.index, utc=True)
    return table


def prices(tomorrow: date) -> pd.DataFrame:
    """EUR/MWh for each area. Hourly prices from before October 2025 are stored at the start of their hour."""
    start = since("prices", WEATHER_FROM)
    if start < QUARTERS_FROM:
        rows = energinet("Elspotprices", start=start, end=QUARTERS_FROM, filter=json.dumps({"PriceArea": AREAS}), columns="HourUTC,PriceArea,SpotPriceEUR")
        keep("prices", by_area(rows))
        start = QUARTERS_FROM
    rows = energinet("DayAheadPrices", start=start, end=f"{tomorrow + timedelta(days=1)}", filter=json.dumps({"PriceArea": AREAS}), columns="TimeUTC,PriceArea,DayAheadPriceEUR")
    return keep("prices", by_area(rows))


def gas() -> pd.DataFrame:
    rows = energinet("GasDailyBalancingPrice", start="2024-01-01", columns="GasDay,EEXSpotIndexEUR_MWh")
    table = pd.DataFrame(rows).set_axis(["day", "gas"], axis=1).dropna().set_index("day").astype(float)
    table.index = pd.to_datetime(table.index, utc=True)
    return keep("gas", table)


def imbalance() -> pd.DataFrame:
    """The price that settles what is still open at the end of a day, EUR/MWh. Out within the hour. Only for the lab's trader."""
    rows = energinet("ImbalancePrice", start=since("imbalance", "2026-10-24"), filter=json.dumps({"PriceArea": ["DK1"]}), columns="TimeUTC,ImbalancePriceEUR")
    table = pd.DataFrame(rows).set_axis(["time", "imbalance"], axis=1).dropna().set_index("time").astype(float)
    table.index = pd.to_datetime(table.index, utc=True)
    return keep("imbalance", table)


def capacity() -> pd.DataFrame:
    """What Energinet pays for reserves in western Denmark, EUR for each MW and hour. Set the morning before delivery."""
    start, parts = since("capacity", "2025-12-30"), []
    for dataset, time_column, price, name, area in (("FcrDK1", "HourUTC", "FCRdk_EUR", "fcr", {}), ("mFRRCapacityMarket", "TimeUTC", "UpPriceEUR", "mfrr", {"filter": json.dumps({"PriceArea": ["DK1"]})})):
        rows = pd.DataFrame(energinet(dataset, start=start, columns=f"{time_column},{price}", **area)).set_index(time_column)[price].astype(float)
        rows.index = pd.to_datetime(rows.index, utc=True)
        parts.append(rows.rename(name))
    return keep("capacity", pd.concat(parts, axis=1, sort=True))


def measured() -> pd.DataFrame:
    """Settled wind and sun output and consumption, which come 9 to 15 days late. Only used to learn from, and to guess demand."""
    old = read("measured")
    start = since("measured", WEATHER_FROM) if old is not None and "demand" in old else WEATHER_FROM
    rows = energinet("ProductionConsumptionSettlement", start=start, filter=json.dumps({"PriceArea": ["DK1"]}), columns=",".join(["HourUTC", *WIND, *SUN, "GrossConsumptionMWh"]))
    raw = pd.DataFrame(rows).set_index("HourUTC").astype(float)
    raw.index = pd.to_datetime(raw.index, utc=True)
    return keep("measured", pd.DataFrame({"wind": raw[WIND].sum(axis=1, min_count=1), "sun": raw[SUN].sum(axis=1, min_count=1), "demand": raw["GrossConsumptionMWh"]}))


def weather(tomorrow: date) -> pd.DataFrame:
    """Forecasts issued 48 hours before the hour they are for. Tomorrow's are therefore already final this morning."""
    start = since("weather", WEATHER_FROM)

    def one(job: tuple[str, str]) -> pd.DataFrame:
        place, model = job
        time.sleep(8 if start == WEATHER_FROM else 0)
        latitude, longitude = PLACES[place]
        hourly = fetch("https://previous-runs-api.open-meteo.com/v1/forecast?" + urlencode({
            "latitude": latitude, "longitude": longitude, "start_date": start, "end_date": tomorrow.isoformat(), "models": model,
            "wind_speed_unit": "ms", "hourly": ",".join(f"{name}_previous_day2" for name in WEATHER)}), timeout=20)["hourly"]  # answers in 2 seconds, but some connections from GitHub hang
        times = pd.DatetimeIndex(pd.to_datetime(hourly["time"], utc=True))
        return pd.DataFrame({f"{place}_{short}_{model[:3]}": pd.Series(hourly[f"{name}_previous_day2"], times, dtype=float) for name, short in WEATHER.items()})

    # The whole archive at once is a lot to ask for, so the first run goes slowly to stay within the free limit.
    first_run = start == WEATHER_FROM
    with ThreadPoolExecutor(1 if first_run else 4) as pool:
        parts = list(pool.map(one, [(place, model) for place in PLACES for model in WEATHER_MODELS]))
    return keep("weather", pd.concat(parts, axis=1, sort=True))


def reservoirs() -> pd.DataFrame:
    table = collect_reservoirs()
    table.index = pd.to_datetime(table.index, utc=True)
    return keep("reservoirs", table)


def main() -> None:
    FOLDER.mkdir(parents=True, exist_ok=True)
    tomorrow = pd.Timestamp.now(tz="Europe/Copenhagen").date() + timedelta(days=1)
    jobs = {"prices": lambda: prices(tomorrow), "gas": gas, "imbalance": imbalance, "capacity": capacity, "measured": measured, "reservoirs": reservoirs, "weather": lambda: weather(tomorrow)}

    def run(name: str) -> None:
        try:
            table = jobs[name]()
        except Exception as error:  # the others still count, and run_daily.py says so if what is stored is too old
            print(f"::warning::{name} could not be fetched: {error!r}", flush=True)
            return
        print(f"{name}: {len(table)} rows, {table.index[0]:%Y-%m-%d} to {table.index[-1]:%Y-%m-%d %H:%M}, empty {int(table.isna().sum().sum())}", flush=True)

    # Different sources, or different Energinet datasets, which each have their own limit.
    with ThreadPoolExecutor(len(jobs)) as pool:
        list(pool.map(run, [name for name in jobs if name in sys.argv[1:] or not sys.argv[1:]]))


if __name__ == "__main__":
    main()
