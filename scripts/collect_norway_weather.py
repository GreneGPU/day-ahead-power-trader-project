"""Rain and temperature at Norway's hydropower lakes for the rest of each week, as forecast that Wednesday or earlier.

    python scripts/collect_norway_weather.py

NVE publishes the reservoir level of a week that ended on Sunday on the Wednesday after. This keeps the weather forecast
for the five days from that Wednesday, as issued before it, for every week since early 2024 (Open-Meteo's archive of
earlier ECMWF forecasts). Weeks already in the file are kept as they are.
"""
from __future__ import annotations

import json
from pathlib import Path
import time
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FILE = ROOT / "data" / "norway_weather_forecasts.csv"
FIRST_WEEK = "2024-02-25"
MODEL = "ecmwf_ifs025"
PLACES = [  # price area, latitude, longitude, the same in NVE's grid (UTM 33), metres above sea
    (1, 60.4, 8.9, 164198, 6711524, 945), (1, 61.3, 8.9, 173526, 6811469, 1032), (1, 61.32, 8.5, 152388, 6815757, 1414),
    (1, 61.25, 11.7, 322974, 6795105, 497), (1, 62.68, 11.5, 320843, 6954800, 690), (1, 60.65, 8.0, 117737, 6744195, 959),
    (1, 62.3, 9.95, 238292, 6917822, 1077), (2, 59.35, 6.9, 40108, 6607063, 1055), (2, 59.9, 8.1, 114438, 6660397, 1340),
    (2, 59.8, 7.5, 79741, 6652962, 1121), (2, 59.1, 6.9, 36720, 6579358, 903), (2, 59.02, 7.15, 49927, 6568776, 922),
    (2, 59.5, 7.35, 67505, 6620663, 1042), (2, 60.15, 8.2, 122878, 6687561, 1201), (2, 59.75, 7.95, 104298, 6644640, 1434),
    (2, 59.65, 6.8, 38576, 6641001, 340), (2, 58.8, 6.75, 24040, 6547171, 288), (3, 62.35, 8.45, 161292, 6930348, 1445),
    (3, 62.9, 11.9, 342485, 6978242, 634), (3, 63.95, 10.4, 274751, 7099572, 334), (3, 61.7, 7.3, 93412, 6864869, 643),
    (3, 62.1, 7.4, 103894, 6908587, 1007), (4, 65.8, 14.0, 454260, 7297982, 384), (4, 66.7, 14.1, 460276, 7398224, 585),
    (4, 66.35, 14.45, 475380, 7359031, 284), (4, 68.55, 19.3, 675365, 7610315, 1040), (4, 64.8, 13.6, 433492, 7186901, 418),
    (4, 65.0, 13.6, 433985, 7209186, 455), (4, 67.3, 15.9, 538757, 7465105, 671), (4, 69.7, 21.5, 751266, 7745804, 1085),
    (5, 60.7, 7.8, 107455, 6750924, 1006), (5, 60.45, 7.45, 85230, 6725353, 1127), (5, 61.3, 8.1, 130815, 6815737, 1491),
    (5, 60.75, 6.6, 42973, 6764250, 918),
]


def ask(url: str) -> list:
    for wait in (65, 65, 0):
        try:
            with urlopen(Request(url, headers={"Accept": "application/json"}), timeout=120) as response:  # noqa: S310
                return json.loads(response.read())
        except HTTPError as error:
            if error.code != 429 or not wait:
                raise RuntimeError(error.read()[:300]) from error
            time.sleep(wait)  # over the limit for one minute
    raise AssertionError


def collect(first: pd.Timestamp, last: pd.Timestamp) -> pd.DataFrame:
    """One row per place and forecast day; ``day`` 1 runs from Wednesday 06:00 UTC to Thursday 06:00, and so on."""
    names = [f"{name}_previous_day{day}" for name in ("precipitation", "temperature_2m") for day in range(1, 6)]
    weeks = pd.date_range(first, last, freq="7D")
    rows = []
    for number, (_, latitude, longitude, _, _, height) in enumerate(PLACES):
        hourly = ask("https://previous-runs-api.open-meteo.com/v1/forecast?" + urlencode({
            "latitude": latitude, "longitude": longitude, "elevation": height, "models": MODEL, "hourly": ",".join(names),
            "start_date": (first + pd.Timedelta(days=3)).date(), "end_date": (last + pd.Timedelta(days=8)).date()}))["hourly"]
        table = pd.DataFrame({name: hourly[name] for name in names}, pd.to_datetime(hourly["time"]), dtype=float)
        for week in weeks:
            for day in range(1, 6):
                start = week + pd.Timedelta(days=2 + day, hours=6)
                # An hour is the rain of the hour before it, so the day runs from 07:00 to 06:00.
                part = table.loc[start + pd.Timedelta(hours=1):start + pd.Timedelta(days=1)]
                rain, warmth = part[f"precipitation_previous_day{day}"], part[f"temperature_2m_previous_day{day}"]
                if len(part) == 24 and rain.notna().all() and warmth.notna().all():
                    rows.append((week.date().isoformat(), day, number, round(rain.sum(), 1), round(warmth.mean(), 1)))
        time.sleep(3)
    return pd.DataFrame(rows, columns=["week_end", "day", "place", "rain", "warmth"])


if __name__ == "__main__":
    today = pd.Timestamp.now("UTC").tz_localize(None).normalize()
    # The newest Sunday at least nine days back, because the last of the five days ends eight days after it.
    last = pd.date_range(end=today - pd.Timedelta(days=9), periods=1, freq="W-SUN")[0]
    old = pd.read_csv(FILE) if FILE.exists() else None
    first = pd.Timestamp(old["week_end"].max()) + pd.Timedelta(days=7) if old is not None else pd.Timestamp(FIRST_WEEK)
    if first <= last:
        parts = []
        while first <= last:  # half a year at a time
            end = min(first + pd.Timedelta(weeks=25), last)
            parts.append(collect(first, end))
            print(first.date(), end.date(), len(parts[-1]), flush=True)
            first = end + pd.Timedelta(days=7)
        table = pd.concat([part for part in (old, *parts) if part is not None])
        table.sort_values(["week_end", "day", "place"]).to_csv(FILE, index=False)
