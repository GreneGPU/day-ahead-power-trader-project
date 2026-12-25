"""Collect what the blackouts page is built from. Free and without a key, about fifteen minutes the first time.

    python scripts/collect_blackouts.py            # everything
    python scripts/collect_blackouts.py flows       # one part: messages, flows, balancing, prices, weather, lines, limits, shadow, domain

Kept in data/blackouts, which git ignores. Messages about outages come from Nord Pool, prices and flows from Energinet,
and the limits of the flow-based market from JAO's publication tool, which gives two days at a time.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys
from urllib.parse import urlencode

import pandas as pd

import collect_outages
from collect_daily import energinet, fetch

FOLDER = Path(__file__).resolve().parents[1] / "data" / "blackouts"
AREAS = {"DK1": "10YDK-1--------W", "DK2": "10YDK-2--------M"}
BALANCING_FROM = "2025-03-04"  # the current rules for the balancing price
PRICES_FROM = "2023-01-01"
FLOW_BASED_FROM = "2024-10-31"
QUARTERS_FROM = "2025-10-01"
JAO = "https://publicationtool.jao.eu/nordic/api/data/"
DOMAIN_HOURS = (2, 16)  # UTC: a quiet hour of the night and a busy one in the afternoon
CANCELLED = 3
DANISH = json.dumps({"PriceArea": list(AREAS)})


def today() -> pd.Timestamp:
    return pd.Timestamp.now(tz="UTC").tz_localize(None).normalize()


def pieces(dataset: str, start: str, months: int, stop: str | None = None, **query) -> pd.DataFrame:
    """A long period in parts, because one answer with all of it is too large."""
    last = pd.Timestamp(stop) if stop else today() + pd.Timedelta(days=1)
    edges = [pd.Timestamp(start)]
    while edges[-1] < last:
        edges.append(min(edges[-1] + pd.DateOffset(months=months), last))
    return pd.DataFrame([row for a, b in zip(edges, edges[1:])
                         for row in energinet(dataset, start=f"{a:%Y-%m-%d}", end=f"{b:%Y-%m-%d}", timezone="utc", **query)])


def messages() -> pd.DataFrame:
    """Every version of the messages about each area, one row per unit and period."""
    rows = []
    for area, code in AREAS.items():
        collect_outages.AREA = code
        months = pd.date_range(PRICES_FROM, today(), freq="MS")
        with ThreadPoolExecutor(3) as pool:
            for item in (item for part in pool.map(collect_outages.month, months) for item in part):
                for kind in ("transmissionUnits", "generationUnits" if item.get("generationUnits") else "productionUnits"):
                    for unit in item.get(kind) or []:
                        for period in unit.get("timePeriods") or []:
                            rows.append({"id": item["messageId"], "version": item["version"], "published": item["publicationDate"][:19],
                                         "unplanned": item.get("unavailabilityType") == 1, "cancelled": item.get("eventStatus") == CANCELLED,
                                         "cable": kind == "transmissionUnits", "name": unit.get("name"), "area": unit.get("inAreaName") or unit.get("areaName"),
                                         "to": unit.get("outAreaName"), "fuel": unit.get("fuelType"), "installed": unit.get("installedCapacity"),
                                         "start": period["eventStart"][:19], "stop": period["eventStop"][:19], "missing": period.get("unavailableCapacity"),
                                         "reason": item.get("unavailabilityReason")})
    return pd.DataFrame(rows).drop_duplicates()


def flows() -> pd.DataFrame:
    return pieces("ElectricityProdex5MinRealtime", BALANCING_FROM, 3, filter=DANISH).drop(columns="Minutes5DK")


def balancing() -> pd.DataFrame:
    return pieces("ImbalancePrice", BALANCING_FROM, 6, filter=DANISH, columns="TimeUTC,PriceArea,ImbalancePriceEUR,SpotPriceEUR")


def prices() -> pd.DataFrame:
    old = pieces("Elspotprices", PRICES_FROM, 12, QUARTERS_FROM, columns="HourUTC,PriceArea,SpotPriceEUR").set_axis(["time", "area", "price"], axis=1)
    new = pieces("DayAheadPrices", QUARTERS_FROM, 6, columns="TimeUTC,PriceArea,DayAheadPriceEUR").set_axis(["time", "area", "price"], axis=1)
    return pd.concat([old, new])


def weather() -> pd.DataFrame:
    """Energinet's day-ahead forecast of wind and sun, and the demand, for each hour."""
    ahead = pieces("Forecasts_Hour", PRICES_FROM, 12, filter=DANISH, columns="HourUTC,PriceArea,ForecastDayAhead")
    demand = pieces("ProductionConsumptionSettlement", PRICES_FROM, 12, filter=DANISH, columns="HourUTC,PriceArea,GrossConsumptionMWh")
    output = ahead.groupby(["HourUTC", "PriceArea"])["ForecastDayAhead"].sum(min_count=1).rename("wind_and_sun")
    return demand.set_index(["HourUTC", "PriceArea"])["GrossConsumptionMWh"].rename("demand").to_frame().join(output, how="outer").reset_index()


def lines() -> pd.DataFrame:
    """What each connection could carry, before the flow-based market."""
    return pieces("Transmissionlines", PRICES_FROM, 12, "2024-10-30", filter=DANISH, columns="HourUTC,PriceArea,ConnectedArea,ImportCapacity,ExportCapacity")


def jao(name: str, start: pd.Timestamp, stop: pd.Timestamp, only: dict | None = None) -> list[dict]:
    rows: list[dict] = []
    while True:
        query = {"FromUtc": f"{start:%Y-%m-%dT%H:%M}:00.000Z", "ToUtc": f"{stop:%Y-%m-%dT%H:%M}:00.000Z", "Skip": len(rows), "Take": 5000}
        answer = fetch(f"{JAO}{name}?" + urlencode({**query, **({"Filter": json.dumps(only)} if only else {})}), timeout=90)
        rows += answer["data"]
        if not answer["data"] or len(rows) >= (answer.get("totalRowsWithFilter") or 0):
            return rows


def two_days_at_a_time(name: str, only: dict | None = None) -> pd.DataFrame:
    starts = pd.date_range(FLOW_BASED_FROM, today(), freq="2D")
    with ThreadPoolExecutor(3) as pool:
        parts = pool.map(lambda start: jao(name, start, start + pd.Timedelta(days=2), only), starts)
        return pd.DataFrame([row for part in parts for row in part]).drop(columns="contingencies", errors="ignore")


def limits() -> pd.DataFrame:
    return two_days_at_a_time("maxNetPos")


def shadow() -> pd.DataFrame:
    """The limits that held the market back, with what one more megawatt would have been worth."""
    table = two_days_at_a_time("fbDomainShadowPrice", {"HasShadowPrice": True})
    danish = [c for c in table if c.startswith("ptdf_DK")]
    return table[["dateTimeUtc", "cnecName", "contName", "tso", "ram", "shadowPrice", *danish]]


def domain() -> pd.DataFrame:
    """The whole set of limits in two hours of every fourth day of the past year. Limits that can never matter are left out."""
    hours = [day + pd.Timedelta(hours=hour) for day in pd.date_range(today() - pd.Timedelta(days=364), today(), freq="4D") for hour in DOMAIN_HOURS]
    with ThreadPoolExecutor(3) as pool:
        parts = pool.map(lambda hour: jao("fbDomainShadowPrice", hour, hour + pd.Timedelta(hours=1), {"NonRedundant": True}), hours)
        table = pd.DataFrame([row for part in parts for row in part if row["dateTimeUtc"].endswith(":00:00Z")])
    return table[["dateTimeUtc", "cnecName", "ram", *[c for c in table if c.startswith("ptdf_")]]]


PARTS = {part.__name__: part for part in (messages, flows, balancing, prices, weather, lines, limits, shadow, domain)}


def main() -> None:
    FOLDER.mkdir(parents=True, exist_ok=True)
    names = sys.argv[1:] or list(PARTS)
    # Three different sources; within Energinet each dataset has its own limit.
    with ThreadPoolExecutor(4) as pool:
        for name, table in zip(names, pool.map(lambda name: PARTS[name](), names)):
            table.to_csv(FOLDER / f"{name}.csv.gz", index=False)
            print(f"{name}: {len(table)} rows", flush=True)


if __name__ == "__main__":
    main()
