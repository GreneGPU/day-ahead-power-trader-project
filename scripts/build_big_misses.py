"""Why the forecast missed by a lot on some days: the facts about each of them, for the chat to search.

    python scripts/collect_daily.py
    python scripts/collect_outages.py 2024
    python scripts/build_big_misses.py

Every day since January 2026 on which a quarter-hour was BIG or more off on average. A day is worked out once, when its
prices and Energinet's own forecast of wind and sun are out. assistant/documents.py turns the facts into text.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
from urllib.parse import urlencode

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from build_daily_test import HISTORY, START, tables  # noqa: E402
from build_note import FOLDER, FORECASTS, market_forecast  # noqa: E402
from collect_daily import fetch, read  # noqa: E402
from collect_outages import load_messages  # noqa: E402
from intraday_power_quant.daily import NEIGHBOURS, fit_hours  # noqa: E402
from intraday_power_quant.note import LEVEL_DAYS, adjusted, why  # noqa: E402
from intraday_power_quant.outages import message_rows, missing_capacity  # noqa: E402
from intraday_power_quant.stages import DANISH  # noqa: E402
from run_daily import saved, write  # noqa: E402

FILE = FOLDER / "big_misses.json"
BIG, USUAL = 40, 30  # EUR/MWh, and the days before that count as usual


def germany(first: pd.Timestamp, last: pd.Timestamp) -> pd.DataFrame:
    """Germany's wind power, and the power it needed besides wind and sun, in MW. Measured, from energy-charts.info (CC BY 4.0)."""
    data = fetch("https://api.energy-charts.info/public_power?" + urlencode({"country": "de", "start": f"{first:%Y-%m-%d}", "end": f"{last - pd.Timedelta(hours=1):%Y-%m-%d}"}))
    table = pd.DataFrame({kind["name"]: kind["data"] for kind in data["production_types"]}, pd.to_datetime(data["unix_seconds"], unit="s", utc=True)).astype(float)
    return pd.DataFrame({"wind": table["Wind onshore"] + table["Wind offshore"], "rest": table["Residual load"]})


def facts(day: pd.Timestamp, forecast: pd.Series, hours: pd.DataFrame, price: pd.Series, areas: pd.DataFrame, missing: pd.DataFrame | None, market: pd.DataFrame, trained: pd.Timestamp) -> dict | None:
    after, before, earlier = day + pd.DateOffset(days=1), day - pd.DateOffset(days=1), day - pd.DateOffset(days=USUAL)
    market = market[market.index < after]
    if len(market[market.index >= day].dropna()) < 23:
        return None  # not published yet
    within = lambda table, a, b: table[(table.index >= a) & (table.index < b)]
    mean = lambda table, a, b: float(within(table, a, b).mean())
    real, top = price.reindex(forecast.index), price.reindex(forecast.index).idxmax()
    learned = hours["price"][hours.index < trained].dropna()
    abroad = germany(earlier, after)
    return {**why(day, forecast, price, adjusted(hours, fit_hours(hours, trained), day, after, market)),
            "day_before": round(mean(price, before, day), 1), "top": {"time": f"{top.tz_convert(DANISH):%H:%M}", "price": round(float(real.max()), 1), "forecast": round(float(forecast[top]), 1)},
            "abroad": {area: [round(mean(areas[area], before, day), 1), round(mean(areas[area], day, after), 1)] for area in NEIGHBOURS},
            "usual_wind": round(mean(hours["wind"], earlier, day)), "heat": [round(mean(hours["heat"], earlier, day), 1), round(mean(hours["heat"], day, after), 1)],
            "gas": round(float(within(hours["gas"], day, after).iloc[0]), 1),
            "germany_wind": [round(mean(abroad["wind"], earlier, day)), round(mean(abroad["wind"], day, after))],
            "germany_rest": [round(mean(abroad["rest"], earlier, day)), round(mean(abroad["rest"], day, after))],
            "learned": {"hours": len(learned), "above": int((learned >= float(real.mean())).sum()), "highest": round(float(learned.max()), 1)},
            **({} if missing is None else {"missing": {name: [round(mean(missing[name], earlier, day)), round(mean(missing[name], day, after))] for name in ("plants", "cables_in")}})}


def main() -> None:
    (hours, _, price), areas = tables(), read("prices")
    past = pd.read_csv(HISTORY, index_col=0)
    past.index = pd.to_datetime(past.index, utc=True)
    live = saved(FORECASTS)["forecast"].astype(float)
    forecast = pd.concat([past["forecast"][past.index < live.index[0]], live])
    days = forecast.index.tz_convert(DANISH).normalize()
    size = (forecast - price.reindex(forecast.index)).abs().groupby(days).agg(lambda miss: miss.mean(skipna=False))
    kept = {row["day"]: row for row in json.loads(FILE.read_text(encoding="utf-8"))["days"]} if FILE.exists() else {}
    new = [day for day in size[size >= BIG].index if f"{day:%Y-%m-%d}" not in kept]
    messages = load_messages() if new else []
    market = market_forecast(new[0] - pd.Timedelta(days=LEVEL_DAYS + 14), new[-1] + pd.DateOffset(days=1)) if new else None
    for day in new:
        # Before the live forecasts, the model was trained again every 14 days.
        trained = day if day >= live.index[0] else START + pd.DateOffset(days=(day.tz_localize(None) - START.tz_localize(None)).days // 14 * 14)
        quarters = pd.date_range(day - pd.DateOffset(days=USUAL), day + pd.DateOffset(days=1), freq="15min", inclusive="left").tz_convert("UTC")
        missing = missing_capacity(message_rows(messages), quarters) if messages else None
        try:
            found = facts(day, forecast[days == day], hours, price, areas, missing, market, trained)
        except OSError as error:  # the next run tries this day again
            print(f"::warning::{day:%Y-%m-%d}: {error!r}", flush=True)
            continue
        if found:
            kept[found["day"]] = found
            print(json.dumps(found), flush=True)
    write(FILE, {"unit": "EUR/MWh", "at_least": BIG, "scored_days": int(size.notna().sum()), "average_miss": round(float(size.mean()), 1), "days": sorted(kept.values(), key=lambda row: row["day"])})


if __name__ == "__main__":
    main()
