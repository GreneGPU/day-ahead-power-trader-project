"""The morning note: what moves tomorrow's price, and why the last published forecast missed.

    python scripts/collect_daily.py
    python scripts/build_note.py          # every morning, after run_daily.py
    python scripts/build_note.py test     # how much of the misses since July 2026 come from wind and sun

A note is written once, before the auction closes. A miss is explained when the prices and Energinet's own forecast of
wind and sun are out. The auction prices what was expected, so that forecast is the fair comparison, not the weather.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from datetime import timedelta
import json
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from build_daily_test import FINAL, HISTORY, tables  # noqa: E402
from collect_daily import energinet  # noqa: E402
from intraday_power_quant.daily import fit_hours  # noqa: E402
from intraday_power_quant.note import PARTS, adjusted, tomorrow, why  # noqa: E402
from intraday_power_quant.stages import DANISH  # noqa: E402
from run_daily import AUCTION_CLOSES, FOLDER as FORECASTS, clock, saved, write  # noqa: E402

FOLDER = ROOT / "public" / "data" / "notes"
MISSES, TEST = FOLDER / "misses.json", FOLDER / "test.json"


def market_forecast(first: pd.Timestamp, last: pd.Timestamp) -> pd.DataFrame:
    """Energinet's forecast of wind and sun, published at 18:00 the day before."""
    rows = energinet("Forecasts_Hour", start=f"{first:%Y-%m-%d}", end=f"{last:%Y-%m-%d}", filter=json.dumps({"PriceArea": ["DK1"]}), columns="HourUTC,ForecastType,ForecastDayAhead")
    if not rows:
        return pd.DataFrame(columns=["wind", "sun"], index=pd.DatetimeIndex([], tz="UTC"), dtype=float)
    table = pd.DataFrame(rows).pivot_table(index="HourUTC", columns="ForecastType", values="ForecastDayAhead", aggfunc="last").astype(float)
    table.index = pd.to_datetime(table.index, utc=True)
    return pd.DataFrame({"wind": table["Offshore Wind"] + table["Onshore Wind"], "sun": table["Solar"]})


def explain_misses(hours: pd.DataFrame, price: pd.Series) -> dict:
    kept = json.loads(MISSES.read_text(encoding="utf-8"))["days"] if MISSES.exists() else []
    seen, published = {row["day"] for row in kept}, saved(FORECASTS)
    for name, rows in published.groupby("day"):
        day = pd.Timestamp(name, tz=DANISH)
        if name in seen or price.reindex(rows.index).isna().any():
            continue
        after = day + pd.DateOffset(days=1)
        market = market_forecast(day, after)
        if len(market.dropna()) < 23:
            continue  # not published yet
        kept.append(why(day, rows["forecast"].astype(float), price, adjusted(hours, fit_hours(hours, day), day, after, market)))
    return {"unit": "EUR/MWh", "days": sorted(kept, key=lambda row: row["day"])[-30:]}


def _block(job: tuple) -> pd.DataFrame:
    hours, first, last, market = job
    return adjusted(hours, fit_hours(hours, first), first, last, market)


def test(hours: pd.DataFrame, price: pd.Series) -> dict:
    """Every day since July, with models trained again every 14 days as in build_daily_test.py."""
    past = pd.read_csv(HISTORY, index_col=0)
    past.index = pd.to_datetime(past.index, utc=True)
    past = past[past.index >= FINAL]
    end = (past.index[-1] + pd.Timedelta(minutes=15)).tz_convert(DANISH)
    market = market_forecast(FINAL, end)
    starts = list(pd.date_range("2026-01-01", end, freq="14D", tz=DANISH))
    jobs = [(hours, a, min(b, end), market) for a, b in zip(starts, [*starts[1:], end]) if b > FINAL and a < end]
    with ProcessPoolExecutor(3) as pool:
        moved = pd.concat(pool.map(_block, jobs))
    away = moved[["wind", "sun"]].reindex(past.index.floor("h")).set_axis(past.index)
    error = past["forecast"] - past["actual"]
    hour = past.index.tz_convert(DANISH).hour
    size = lambda values: round(float(values.abs().mean()), 2)
    return {"unit": "EUR/MWh", "first": f"{FINAL:%Y-%m-%d}", "last": f"{end - pd.Timedelta(days=1):%Y-%m-%d}", "miss": size(error), "with_market_wind": size(error + away["wind"]),
            "with_both": size(error + away["wind"] + away["sun"]), "parts": {name: size(error[(hour >= a) & (hour < b)]) for name, (a, b) in PARTS.items()},
            "own_wind": round(float(moved["own_wind"].mean())), "market_wind": round(float(moved["market_wind"].mean()))}


def main() -> None:
    FOLDER.mkdir(parents=True, exist_ok=True)
    now, (hours, _, price) = clock(), tables()
    if "test" in sys.argv:
        write(TEST, found := test(hours, price))
        print(json.dumps(found))
        return
    day = f"{now.date() + timedelta(days=1)}"
    path, published = FOLDER / f"{day}.json", saved(FORECASTS)
    rows = published[published["day"] == day]
    if len(rows) and not path.exists() and now.hour < AUCTION_CLOSES:
        start = now.normalize()
        today = price[(price.index >= start) & (price.index < start + pd.DateOffset(days=1))]
        note = tomorrow(hours, start + pd.DateOffset(days=1), rows["forecast"].astype(float), float(today.mean()))
        made = clock()
        if made.date() == now.date() and made.hour < AUCTION_CLOSES:
            write(path, {"day": day, "made": made.tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%SZ"), "unit": "EUR/MWh", **note})
            print(json.dumps(note))
    misses = explain_misses(hours, price)
    write(MISSES, {**misses, "latest_note": max((p.stem for p in FOLDER.glob("20??-??-??.json")), default=None)})
    print(json.dumps(misses["days"][-1:]))


if __name__ == "__main__":
    main()
