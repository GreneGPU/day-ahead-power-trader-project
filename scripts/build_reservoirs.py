"""Data for the page about stored energy (public/reservoirs.html): Norway's reservoirs and Denmark's gas stores.

    python scripts/build_reservoirs.py

Sources, all open and without a key: NVE (Norway's water and energy directorate), also for snow and weather, and Energinet.
The weather forecasts come from scripts/collect_norway_weather.py, which has to run first.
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

from intraday_power_quant.norway_weather import country, known_on_wednesday, measured, rest_forecast, rest_measured, weights_in  # noqa: E402
from intraday_power_quant.reservoirs import FIRST_SCORED_YEAR, WEEKS_AHEAD, against_earlier_years, forecasts, same_week, score  # noqa: E402

SHOWN_WEEKS = 104
RAIN_WEEKS = 2  # the rain of the five days needs some time to run into the lakes
AREAS = {1: "South-east", 2: "South-west", 3: "Middle", 4: "North", 5: "West"}  # price areas NO1 to NO5


def ask(url: str) -> object:
    with urlopen(Request(url, headers={"Accept": "application/json"}), timeout=90) as response:  # noqa: S310
        return json.loads(response.read())


def numbers(values: pd.Series, digits: int = 2) -> list:
    return [None if pd.isna(value) else round(float(value), digits) for value in values]


def shown(levels: pd.Series, least: int) -> dict:
    """The last two years of weeks, next to the same weeks of the years before them."""
    earlier, years = against_earlier_years(levels, least), same_week(levels)
    return {"first": levels.index[-SHOWN_WEEKS].date().isoformat(), "last": levels.index[-1].date().isoformat(),
            "level": numbers(levels[-SHOWN_WEEKS:]),
            "years": {"year": years["year"].tolist(), "level": numbers(years["level"])}, **{name: numbers(earlier[name][-SHOWN_WEEKS:]) for name in earlier}}


def with_rain(stored: pd.Series, area: int, places: dict[str, pd.DataFrame], issued: pd.DataFrame, today: pd.Timestamp) -> dict | None:
    """One area two weeks on: with the rain that is forecast, and with none of it.

    The forecast is a straight line in the amount of rain, so these two give the level for any other amount.
    """
    weights = weights_in(area)
    newest = stored.index[-1]
    coming = issued[issued["week_end"] == newest]
    if len(coming) != 5 * len(weights):
        return None
    known, turned_out = known_on_wednesday(stored, country(places, weights)), rest_measured(stored.index, places, today, weights)

    def level(rain: pd.DataFrame) -> pd.DataFrame:
        return forecasts(stored, RAIN_WEEKS, known, turned_out, rest_forecast(stored.index, rain, places["snow"], turned_out, weights))
    found, dry = level(issued), level(issued.assign(rain=issued["rain"].where(issued["week_end"] != newest, 0.0)))
    if not found["has_weather"].iloc[-1]:
        return None
    falling = float((coming.groupby("place")["rain"].sum() * weights).sum())
    warm = coming.assign(rain=coming["rain"].where(coming["warmth"] > 0.5, 0.0))
    past = country(places, weights)["rain"]
    earlier = [past.reindex(pd.date_range(newest + pd.Timedelta(days=4) - pd.DateOffset(years=back), periods=5)).sum(min_count=5) for back in range(1, 21)]
    tested = score(found, only_weather=True)
    return {"rain": round(falling, 1), "as_rain": round(float((warm.groupby("place")["rain"].sum() * weights).sum()), 1), "usual_rain": round(float(pd.Series(earlier).mean()), 1),
            **{name: round(float(found[name].iloc[-1]), 3) for name in ("low", "middle", "high")}, "dry": round(float(dry["middle"].iloc[-1]), 3),
            "miss": round(tested["middle"], 3), "miss_without": round(tested["without"], 3), "miss_usual": round(tested["usual"], 3), "weeks": tested["weeks"]}


def build(water: pd.DataFrame, gas: pd.Series, places: dict[str, pd.DataFrame], issued: pd.DataFrame, today: pd.Timestamp) -> dict:
    water = water.assign(week_end=pd.to_datetime(water["dato_Id"])).sort_values("week_end")
    whole = water[water["omrType"] == "NO"].set_index("week_end")
    stored = whole["fylling_TWh"]
    now = whole.iloc[-1]
    # What is usual for the coming weeks: the same weeks of earlier years, found by adding empty weeks at the end.
    coming = pd.date_range(stored.index[-1], periods=WEEKS_AHEAD + 1, freq="7D")[1:]
    later = against_earlier_years(pd.concat([stored, pd.Series(float("nan"), coming)]))[-WEEKS_AHEAD:]
    known = known_on_wednesday(stored, country(places))
    turned_out = rest_measured(stored.index, places, today)
    weather = rest_forecast(stored.index, issued, places["snow"], turned_out)
    if known.iloc[-1].isna().any():
        raise ValueError("Snow or weather is missing for the last week.")
    ahead, scores, longer = [], [], []
    for weeks in range(1, WEEKS_AHEAD + 1):
        found = forecasts(stored, weeks, known, turned_out, weather)
        ahead.append({"week_end": coming[weeks - 1].date().isoformat(), **{k: round(float(found[k].iloc[-1]), 2) for k in ("low", "middle", "high")}})
        scores.append({"weeks_ahead": weeks, **{k: round(v, 3) for k, v in score(found, only_weather=True).items()}})
        longer.append({"weeks_ahead": weeks, **{k: round(v, 3) for k, v in score(found).items()}})
    areas = []
    for number, name in AREAS.items():
        own = water[(water["omrType"] == "EL") & (water["omrnr"] == number)].set_index("week_end")
        if own.index[-1] != stored.index[-1]:
            raise ValueError(f"{name} is not as recent as the whole country.")
        rain = with_rain(own["fylling_TWh"], number, places, issued, today)
        areas.append({"area": f"NO{number}", "name": name, "capacity": round(float(own["kapasitet_TWh"].iloc[-1]), 1),
                      "full": round(float(own["fyllingsgrad"].iloc[-1]), 3), "usual": round(float(against_earlier_years(own["fyllingsgrad"])["usual"].iloc[-1]), 3),
                      "now": round(float(own["fylling_TWh"].iloc[-1]), 3), "rain": rain})
    sundays = gas.asfreq("D").ffill(limit=7).pipe(lambda daily: daily[daily.index.day_of_week == 6])
    return {"water": {**shown(stored, 10), "capacity": round(float(now["kapasitet_TWh"]), 1), "full": round(float(now["fyllingsgrad"]), 3),
                      "coming": {name: numbers(later[name]) for name in later}},
            "ahead": ahead, "scores": scores, "scored_since": weather.dropna().index[0].date().isoformat(),
            "uses_weather_forecast": bool(found["has_weather"].iloc[-1]), "longer": longer, "longer_since": FIRST_SCORED_YEAR, "areas": areas,
            "rain_days": [(stored.index[-1] + pd.Timedelta(days=day)).date().isoformat() for day in (3, 7)], "rain_until": coming[RAIN_WEEKS - 1].date().isoformat(),
            "snow": shown(known["snow"], 10), "gas": shown(sundays, 5)}


if __name__ == "__main__":
    water = pd.DataFrame(ask("https://biapi.nve.no/magasinstatistikk/api/Magasinstatistikk/HentOffentligData"))
    records = ask("https://api.energidataservice.dk/dataset/StorageUtilization?" + urlencode({"columns": "GasDay,StoredTotal", "sort": "GasDay asc", "limit": 0}))["records"]
    gas = pd.Series([row["StoredTotal"] / 1e6 for row in records], pd.to_datetime([row["GasDay"] for row in records]))  # MWh to TWh
    today = pd.Timestamp.now("UTC").tz_localize(None).normalize()
    issued = pd.read_csv(ROOT / "data" / "norway_weather_forecasts.csv", parse_dates=["week_end"])
    result = build(water, gas, measured(today.date().isoformat()), issued, today)
    (ROOT / "public" / "data" / "reservoirs.json").write_text(json.dumps(result, separators=(",", ":"), allow_nan=False), encoding="utf-8")
    print(result["water"]["last"], result["water"]["level"][-1], "TWh;", result["ahead"][0], "with weather forecast:", result["uses_weather_forecast"], result["scores"][0], result["areas"], result["gas"]["last"], result["gas"]["level"][-1])
