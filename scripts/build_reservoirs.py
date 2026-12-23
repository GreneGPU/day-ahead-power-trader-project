"""Data for the page about stored energy (public/reservoirs.html): Norway's reservoirs and Denmark's gas stores.

    python scripts/build_reservoirs.py

Sources, all open and without a key: NVE (Norway's water and energy directorate), also for snow and weather, and Energinet.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from intraday_power_quant.norway_weather import country as mountains, known_on_wednesday  # noqa: E402
from intraday_power_quant.reservoirs import FIRST_SCORED_YEAR, WEEKS_AHEAD, against_earlier_years, forecasts, score  # noqa: E402

SHOWN_WEEKS = 104
AREAS = {1: "South-east", 2: "South-west", 3: "Middle", 4: "North", 5: "West"}  # price areas NO1 to NO5


def ask(url: str) -> object:
    with urlopen(Request(url, headers={"Accept": "application/json"}), timeout=90) as response:  # noqa: S310
        return json.loads(response.read())


def numbers(values: pd.Series, digits: int = 2) -> list:
    return [None if pd.isna(value) else round(float(value), digits) for value in values]


def shown(levels: pd.Series, least: int) -> dict:
    """The last two years of weeks, next to the same weeks of the years before them."""
    earlier = against_earlier_years(levels, least)
    return {"first": levels.index[-SHOWN_WEEKS].date().isoformat(), "last": levels.index[-1].date().isoformat(),
            "level": numbers(levels[-SHOWN_WEEKS:]), **{name: numbers(earlier[name][-SHOWN_WEEKS:]) for name in earlier}}


def build(water: pd.DataFrame, gas: pd.Series, daily: pd.DataFrame) -> dict:
    water = water.assign(week_end=pd.to_datetime(water["dato_Id"])).sort_values("week_end")
    country = water[water["omrType"] == "NO"].set_index("week_end")
    stored = country["fylling_TWh"]
    now = country.iloc[-1]
    # What is usual for the coming weeks: the same weeks of earlier years, found by adding empty weeks at the end.
    coming = pd.date_range(stored.index[-1], periods=WEEKS_AHEAD + 1, freq="7D")[1:]
    later = against_earlier_years(pd.concat([stored, pd.Series(float("nan"), coming)]))[-WEEKS_AHEAD:]
    known = known_on_wednesday(stored, daily)
    if known.iloc[-1].isna().any():
        raise ValueError("Snow or weather is missing for the last week.")
    ahead, scores = [], []
    for weeks in range(1, WEEKS_AHEAD + 1):
        found = forecasts(stored, weeks, known)
        ahead.append({"week_end": coming[weeks - 1].date().isoformat(), **{k: round(float(found[k].iloc[-1]), 2) for k in ("low", "middle", "high")}})
        scores.append({"weeks_ahead": weeks, **{k: round(v, 3) for k, v in score(found).items()}})
    areas = []
    for number, name in AREAS.items():
        own = water[(water["omrType"] == "EL") & (water["omrnr"] == number)].set_index("week_end")
        if own.index[-1] != stored.index[-1]:
            raise ValueError(f"{name} is not as recent as the whole country.")
        areas.append({"area": f"NO{number}", "name": name, "capacity": round(float(own["kapasitet_TWh"].iloc[-1]), 1),
                      "full": round(float(own["fyllingsgrad"].iloc[-1]), 3), "usual": round(float(against_earlier_years(own["fyllingsgrad"])["usual"].iloc[-1]), 3)})
    sundays = gas.asfreq("D").ffill(limit=7).pipe(lambda daily: daily[daily.index.day_of_week == 6])
    return {"water": {**shown(stored, 10), "capacity": round(float(now["kapasitet_TWh"]), 1), "full": round(float(now["fyllingsgrad"]), 3),
                      "coming": {name: numbers(later[name]) for name in later}},
            "ahead": ahead, "scores": scores, "scored_from": FIRST_SCORED_YEAR, "areas": areas,
            "snow": shown(known["snow"], 10), "gas": shown(sundays, 5)}


if __name__ == "__main__":
    water = pd.DataFrame(ask("https://biapi.nve.no/magasinstatistikk/api/Magasinstatistikk/HentOffentligData"))
    records = ask("https://api.energidataservice.dk/dataset/StorageUtilization?" + urlencode({"columns": "GasDay,StoredTotal", "sort": "GasDay asc", "limit": 0}))["records"]
    gas = pd.Series([row["StoredTotal"] / 1e6 for row in records], pd.to_datetime([row["GasDay"] for row in records]))  # MWh to TWh
    result = build(water, gas, mountains(pd.Timestamp.now("UTC").date().isoformat()))
    (ROOT / "public" / "data" / "reservoirs.json").write_text(json.dumps(result, separators=(",", ":"), allow_nan=False), encoding="utf-8")
    print(result["water"]["last"], result["water"]["level"][-1], "TWh;", result["ahead"][0], result["scores"][0], result["areas"], result["gas"]["last"], result["gas"]["level"][-1])
