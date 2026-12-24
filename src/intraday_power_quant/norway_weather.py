"""Snow, rain and temperature at Norway's hydropower lakes, for the forecast of the reservoirs.

NVE's snow model gives one value a day at any point in Norway, without a key. A value belongs to the 24 hours that end at
06:00 UTC on its date, so the one for a Wednesday is there when that day's reservoir figures come out at 13:00.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import time
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd

FIRST_DAY = "1994-12-01"
THEMES = {"snow": "swe", "water": "qtt", "warmth": "tm", "runoff": "gwb_q", "rain": "rr"}  # mm of water, mm, degrees, mm, mm
ROOM = {1: 6.0, 2: 34.0, 3: 8.9, 4: 21.1, 5: 17.4}  # TWh each price area can store, used as its weight
MELT = 3  # mm a day for each degree
LEAST_WEEKS = 25  # before the weather forecasts' usual error is known well enough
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
WEIGHTS = np.array([ROOM[place[0]] / sum(other[0] == place[0] for other in PLACES) for place in PLACES]) / sum(ROOM.values())


def weights_in(area: int) -> np.ndarray:
    """The weights of the places in one price area, zero elsewhere."""
    own = np.where([place[0] == area for place in PLACES], WEIGHTS, 0)
    return own / own.sum()


def series(answer: dict) -> pd.Series:
    first = pd.to_datetime(answer["StartDate"], format="%d.%m.%Y %H:%M:%S").normalize()
    values = pd.Series(answer["Data"], pd.date_range(first, periods=len(answer["Data"])), dtype=float)
    return values.where(values < answer["NoDataValue"])


def _fetch(job: tuple[int, int, str, str]) -> pd.Series:
    east, north, theme, last = job
    url = f"https://gts.nve.no/api/GridTimeSeries/{east}/{north}/{FIRST_DAY}/{last}/{theme}.json"
    for wait in (5, 20, 0):
        try:
            with urlopen(Request(url, headers={"Accept": "application/json"}), timeout=90) as response:  # noqa: S310
                return series(json.loads(response.read()))
        except (OSError, ValueError):
            if not wait:
                raise
            time.sleep(wait)
    raise AssertionError


def measured(last: str) -> dict[str, pd.DataFrame]:
    """For each theme, one row a day until ``last`` and one column a place."""
    jobs = [(place[3], place[4], theme, last) for theme in THEMES.values() for place in PLACES]
    with ThreadPoolExecutor(4) as pool:
        found = list(pool.map(_fetch, jobs))
    size = len(PLACES)
    return {name: pd.concat(found[i * size:(i + 1) * size], axis=1).set_axis(range(size), axis=1) for i, name in enumerate(THEMES)}


def country(places: dict[str, pd.DataFrame], weights: np.ndarray = WEIGHTS) -> pd.DataFrame:
    """One row a day: the average over the lakes, each area weighted by how much energy it can store."""
    return pd.DataFrame({name: table.mul(weights).sum(axis=1, skipna=False) for name, table in places.items()})


def known_on_wednesday(stored: pd.Series, daily: pd.DataFrame) -> pd.DataFrame:
    """What is known when the level of a week that ended on Sunday is published, on the Wednesday after."""
    def between(name: str, first: int, last: int) -> np.ndarray:
        return np.mean([daily[name].reindex(stored.index + pd.Timedelta(days=day)).to_numpy() for day in range(first, last + 1)], axis=0)
    return pd.DataFrame({
        "last_change": stored.diff(), "level": stored, "snow": between("snow", 3, 3), "runoff": between("runoff", 3, 3),
        "water_last_week": between("water", -5, 1), "warmth_last_week": between("warmth", -5, 1),
        "water_since": between("water", 2, 3), "warmth_since": between("warmth", 2, 3)}, stored.index)


def water_in(rain: np.ndarray, warmth: np.ndarray, snow: np.ndarray) -> np.ndarray:
    """Rain where it is above half a degree, plus melting: 3 mm a day for each degree above zero, while there is snow."""
    return np.where(warmth > 0.5, rain, 0) + np.minimum(snow, MELT * np.maximum(warmth, 0))


def rest_of_week(weeks: pd.DatetimeIndex, rain: list[pd.DataFrame], warmth: list[pd.DataFrame], snow: pd.DataFrame, weights: np.ndarray = WEIGHTS) -> pd.DataFrame:
    """Average water and temperature over the five days from that Wednesday morning. One table a day, one row a week."""
    lying = snow.reindex(weeks + pd.Timedelta(days=3)).to_numpy()
    wet = [water_in(wet.to_numpy(), warm.to_numpy(), lying) @ weights for wet, warm in zip(rain, warmth)]
    return pd.DataFrame({"water_ahead": np.mean(wet, axis=0), "warmth_ahead": np.mean([warm.to_numpy() @ weights for warm in warmth], axis=0)}, weeks)


def rest_measured(weeks: pd.DatetimeIndex, places: dict[str, pd.DataFrame], now: pd.Timestamp, weights: np.ndarray = WEIGHTS) -> pd.DataFrame:
    """How it turned out. Empty until all five days are over, because NVE also gives forecasts for the days ahead."""
    days = [weeks + pd.Timedelta(days=day) for day in range(4, 9)]
    found = rest_of_week(weeks, [places["rain"].reindex(day) for day in days], [places["warmth"].reindex(day) for day in days], places["snow"], weights)
    found.loc[days[-1] > now] = np.nan
    return found


def rest_forecast(weeks: pd.DatetimeIndex, issued: pd.DataFrame, snow: pd.DataFrame, turned_out: pd.DataFrame, weights: np.ndarray = WEIGHTS) -> pd.DataFrame:
    """How it was forecast, with the forecasts' usual error corrected from the weeks that were over by then."""
    size = len(PLACES)

    def table(name: str, day: int) -> pd.DataFrame:
        return issued[issued["day"] == day].pivot(index="week_end", columns="place", values=name).reindex(index=weeks, columns=range(size))
    raw = rest_of_week(weeks, [table("rain", day) for day in range(1, 6)], [table("warmth", day) for day in range(1, 6)], snow, weights)
    both = raw.notna().all(axis=1) & turned_out.notna().all(axis=1)
    found = raw * np.nan
    for week in weeks[raw.notna().all(axis=1)]:
        # The five days of an earlier week end eight days after its Sunday, and this forecast is used on a Wednesday.
        used = both & (weeks <= week - pd.Timedelta(days=5))
        if used.sum() >= LEAST_WEEKS:
            for name in raw:
                slope, start = np.polyfit(raw.loc[used, name], turned_out.loc[used, name], 1)
                found.loc[week, name] = start + slope * raw.loc[week, name]
    return found
