"""Rain and temperature at Norway's hydropower lakes for the rest of each week, as forecast that Wednesday or earlier.

    python scripts/collect_norway_weather.py

NVE publishes the reservoir level of a week that ended on Sunday on the Wednesday after. This keeps the weather forecast
for the five days from that Wednesday, as issued before it, for every week since early 2024 (Open-Meteo's archive of
earlier ECMWF forecasts). Weeks already in the file are kept as they are.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
import time
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src")]

from intraday_power_quant.norway_weather import PLACES  # noqa: E402

FILE = ROOT / "data" / "norway_weather_forecasts.csv"
FIRST_WEEK = "2024-02-25"
MODEL = "ecmwf_ifs025"


def ask(url: str) -> list[dict]:
    """The answer, trying again when the connection drops or the limit for one minute is reached."""
    for attempt in range(1, 16):
        try:
            with urlopen(Request(url, headers={"Accept": "application/json"}), timeout=60) as response:  # noqa: S310
                return json.loads(response.read())
        except OSError as error:
            limited = isinstance(error, HTTPError)
            reason = error.read()[:300].decode() if limited else str(error)
            if attempt == 15 or "Daily" in reason or "Hourly" in reason:
                raise RuntimeError(reason) from error
            print("Trying again:", reason, flush=True)
            time.sleep(65 if limited else 10)
    raise AssertionError


def collect(first: pd.Timestamp, last: pd.Timestamp) -> pd.DataFrame:
    """One row per place and forecast day; ``day`` 1 runs from Wednesday 06:00 UTC to Thursday 06:00, and so on."""
    names = [f"{name}_previous_day{day}" for name in ("precipitation", "temperature_2m") for day in range(1, 6)]
    weeks = pd.date_range(first, last, freq="7D")
    rows = []
    answers = ask("https://previous-runs-api.open-meteo.com/v1/forecast?" + urlencode({
        "latitude": ",".join(str(place[1]) for place in PLACES), "longitude": ",".join(str(place[2]) for place in PLACES),
        "elevation": ",".join(str(place[5]) for place in PLACES), "models": MODEL, "hourly": ",".join(names),
        "start_date": (first + pd.Timedelta(days=3)).date(), "end_date": (last + pd.Timedelta(days=8)).date()}, safe=","))
    if len(answers) != len(PLACES):
        raise ValueError("Not every place was answered.")
    for number, answer in enumerate(answers):
        hourly = answer["hourly"]
        table = pd.DataFrame({name: hourly[name] for name in names}, pd.to_datetime(hourly["time"]), dtype=float)
        for week in weeks:
            for day in range(1, 6):
                start = week + pd.Timedelta(days=2 + day, hours=6)
                # An hour is the rain of the hour before it, so the day runs from 07:00 to 06:00.
                part = table.loc[start + pd.Timedelta(hours=1):start + pd.Timedelta(days=1)]
                rain, warmth = part[f"precipitation_previous_day{day}"], part[f"temperature_2m_previous_day{day}"]
                if len(part) == 24 and rain.notna().all() and warmth.notna().all():
                    rows.append((week.date().isoformat(), day, number, round(rain.sum(), 1), round(warmth.mean(), 1)))
    return pd.DataFrame(rows, columns=["week_end", "day", "place", "rain", "warmth"])


def finished(table: pd.DataFrame, today: pd.Timestamp) -> pd.DataFrame:
    """Without recent weeks that lack a day, so they are asked for again. Older gaps are in the archive itself."""
    rows = table.groupby("week_end")["rain"].transform("size")
    return table[(rows == 5 * len(PLACES)) | (pd.to_datetime(table["week_end"]) < today - pd.Timedelta(days=21))]


if __name__ == "__main__":
    today = pd.Timestamp.now("UTC").tz_localize(None).normalize()
    # From the Wednesday after a week ended, every forecast this needs for its five days has been issued.
    last = pd.date_range(end=today - pd.Timedelta(days=3), periods=1, freq="W-SUN")[0]
    old = pd.read_csv(FILE) if FILE.exists() else None
    first = pd.Timestamp(old["week_end"].max()) + pd.Timedelta(days=7) if old is not None else pd.Timestamp(FIRST_WEEK)
    while first <= last:  # half a year at a time, saved as it goes
        end = min(first + pd.Timedelta(weeks=25), last)
        new = collect(first, end)
        old = finished(pd.concat([old, new]) if old is not None else new, today)
        old.sort_values(["week_end", "day", "place"]).to_csv(FILE, index=False)
        print(first.date(), end.date(), len(new), "rows, now until", old["week_end"].max(), flush=True)
        first = end + pd.Timedelta(days=7)
        if first <= last:
            time.sleep(65)  # stay under the limit for one minute
