"""Forecast tomorrow's prices before the auction closes, keep the forecast, and score the ones whose prices are out.

    python scripts/collect_daily.py
    python scripts/run_daily.py

Each forecast is a file of its own in public/data/daily, written once and never changed. score.json next to them holds
the prices that came later and the running score. A forecast made after 12:00 Danish time is not published at all.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from build_daily_test import HISTORY, tables  # noqa: E402
from collect_daily import read  # noqa: E402
from intraday_power_quant.daily import forecast  # noqa: E402
from intraday_power_quant.price_range import price_ranges  # noqa: E402
from intraday_power_quant.stages import DANISH  # noqa: E402

FOLDER = ROOT / "public" / "data" / "daily"
AUCTION_CLOSES = 12  # o'clock, Danish time


def missing_inputs(hours: pd.DataFrame, prices: pd.DataFrame, now: pd.Timestamp) -> list[str]:
    """What is too old or absent to make tomorrow's forecast the way it was tested."""
    today = now.normalize()
    tomorrow = hours[(hours.index >= today + pd.Timedelta(days=1)) & (hours.index < today + pd.Timedelta(days=2))]
    problems = []
    if len(tomorrow) < 23 or tomorrow[["wind", "sun", "wind_abroad", "heat"]].isna().any().any():
        problems.append("weather forecasts for tomorrow")
    known = prices[(prices.index >= today) & (prices.index < today + pd.Timedelta(days=1))]
    if len(known) < 92 or known.isna().any().any():
        problems.append("today's prices")
    if len(tomorrow) and tomorrow["gas"].isna().any():
        problems.append("gas price")
    if len(tomorrow) and tomorrow["reservoirs"].isna().any():
        problems.append("reservoir levels")
    return problems


def saved(folder: Path) -> pd.DataFrame:
    """Every published quarter-hour: time, forecast and range."""
    parts = []
    for path in sorted(folder.glob("20??-??-??.json")):
        day = json.loads(path.read_text(encoding="utf-8"))
        times = pd.date_range(pd.Timestamp(day["first_quarter"]), periods=len(day["forecast"]), freq="15min")
        parts.append(pd.DataFrame({"day": day["day"], "forecast": day["forecast"], "low": day["low"], "high": day["high"]}, times))
    return pd.concat(parts) if parts else pd.DataFrame(columns=["day", "forecast", "low", "high"], index=pd.DatetimeIndex([], tz="UTC"))


def score(folder: Path, price: pd.Series) -> dict:
    """The running score over the published forecasts whose prices are out, next to repeating the day before."""
    published = saved(folder)
    actual = price.reindex(published.index)
    guess = price.shift(1, freq="D").reindex(published.index)
    days = []
    for day, rows in published.groupby("day"):
        real = actual[rows.index]
        if real.isna().any():
            continue
        days.append({"day": day, "miss": round(float((rows["forecast"] - real).abs().mean()), 2),
                     "repeat_miss": round(float((guess[rows.index] - real).abs().mean()), 2),
                     "in_range": round(float(((real >= rows["low"]) & (real <= rows["high"])).mean()), 3),
                     "actual": [round(float(v), 2) for v in real]})
    average = {name: round(float(np.mean([d[name] for d in days])), 2) for name in ("miss", "repeat_miss", "in_range")} if days else None
    return {"unit": "EUR/MWh", "published": int(published["day"].nunique()), "scored": len(days), "average": average, "days": days[-30:]}


def make(now: pd.Timestamp, hours: pd.DataFrame, quarters: pd.DataFrame, price: pd.Series) -> dict:
    first, last = now.normalize() + pd.DateOffset(days=1), now.normalize() + pd.DateOffset(days=2)
    found = forecast(hours, quarters, first, last)["forecast"]
    # The range comes from the model's own misses: first those of the test, then those of the published forecasts.
    test = pd.read_csv(HISTORY, index_col=0)
    test.index = pd.to_datetime(test.index, utc=True)
    earlier = saved(FOLDER)["forecast"].astype(float)
    past = pd.concat([test["forecast"][~test.index.isin(earlier.index)], earlier]).sort_index()
    past = past[past.index < first]
    everything = pd.concat([past, found])
    ranges = price_ranges(everything.index.to_series().reset_index(drop=True), everything.reset_index(drop=True), price.reindex(everything.index).where(everything.index < first).reset_index(drop=True))
    ranges = ranges.set_axis(everything.index).loc[found.index]
    return {"day": f"{first:%Y-%m-%d}", "made": now.tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%SZ"), "unit": "EUR/MWh", "area": "DK1",
            "code": os.environ.get("GITHUB_SHA", "local")[:12], "first_quarter": found.index[0].tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%SZ"),
            "forecast": [round(float(v), 2) for v in found], "low": [round(float(v), 2) for v in ranges["P10"]], "high": [round(float(v), 2) for v in ranges["P90"]]}


def write(path: Path, content: dict) -> None:
    text = json.dumps(content, separators=(",", ":"), allow_nan=False)
    path.write_text(text, encoding="utf-8", newline="\n")


def clock() -> pd.Timestamp:
    return pd.Timestamp(datetime.now(timezone.utc)).tz_convert(DANISH)


SOURCES = {"weather": "weather forecasts", "measured": "measured wind and sun", "gas": "gas price", "reservoirs": "reservoir levels"}
LATE = f"it was not ready before the auction closed at {AUCTION_CLOSES}:00"


def main() -> int:
    now = clock()
    FOLDER.mkdir(parents=True, exist_ok=True)
    day = f"{now.date() + timedelta(days=1)}"
    path, board = FOLDER / f"{day}.json", FOLDER / "score.json"
    price, reason = read("prices"), None
    if path.exists():
        print("Tomorrow's forecast is already published.")
    elif now.hour >= AUCTION_CLOSES:
        before = (json.loads(board.read_text(encoding="utf-8")).get("not_made") or {}) if board.exists() else {}
        reason = before["reason"] if before.get("day") == day else LATE  # what went wrong this morning says more
    else:
        problems = [name for file, name in SOURCES.items() if read(file) is None]
        if not problems:
            hours, quarters, dk1 = tables()
            problems = missing_inputs(hours, price, now)
        if problems:
            reason = f"this was missing or too old: {', '.join(problems)}"
        else:
            made = make(now, hours, quarters, dk1)
            done = clock()  # the time that counts is when it was ready, not when the job began
            if done.date() != now.date() or done.hour >= AUCTION_CLOSES:
                reason = LATE
            else:
                made["made"] = done.tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%SZ")
                write(path, made)
                print(f"Forecast for {day}: {min(made['forecast'])} to {max(made['forecast'])} EUR/MWh, average {np.mean(made['forecast']):.1f}")
    result = score(FOLDER, price["DK1"])
    result["latest"] = max((p.stem for p in FOLDER.glob("20??-??-??.json")), default=None)
    result["not_made"] = {"day": day, "reason": reason} if reason else None
    write(board, result)
    if reason:
        print(f"::warning::No forecast for {day}, because {reason}.")
    print(f"{result['published']} published, {result['scored']} scored, average {result['average']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
