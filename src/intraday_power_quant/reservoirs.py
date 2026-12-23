"""How much water Norway's dams hold over the coming weeks, with a range, using only what was known at the time.

The forecast is the usual change for the time of year, corrected for what is unusual right now: the snow in the
mountains, rain and melting, the temperature, the level itself and last week's change. How much each counts is learned
from earlier years at about the same time of year. The range comes from the forecast's own earlier errors.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

WEEKS_AHEAD = 8
FIRST_SCORED_YEAR = 2018
NEARBY = 4  # weeks of the year either side whose earlier errors make the range
USUAL_YEARS = 20
LEARN_NEARBY = 6  # weeks of the year either side to learn from. This and the next were chosen on 2010 to 2017
PULL = 0.1  # how strongly the learned effects are held towards zero


def week_of_year(index: pd.DatetimeIndex) -> np.ndarray:
    return index.isocalendar().week.clip(upper=52).to_numpy(dtype=int)


def against_earlier_years(levels: pd.Series, least: int = 10) -> pd.DataFrame:
    """Lowest, middle and highest level at the same time of year over the years before, 20 at most."""
    past = levels.groupby(week_of_year(levels.index))
    found = {name: past.transform(lambda own, how=how: getattr(own.shift().rolling(USUAL_YEARS, min_periods=least), how)())
             for name, how in (("low", "min"), ("usual", "median"), ("high", "max"))}
    return pd.DataFrame(found)


def same_week(levels: pd.Series) -> pd.DataFrame:
    """The level in the week of the newest one, for that year and each of the years it is compared with."""
    week = week_of_year(levels.index)
    own = levels[week == week[-1]][-(USUAL_YEARS + 1):]
    return pd.DataFrame({"year": own.index.isocalendar().year.to_numpy(dtype=int), "level": own.to_numpy()})


def forecasts(stored: pd.Series, ahead: int, known: pd.DataFrame, turned_out: pd.DataFrame | None = None, weather: pd.DataFrame | None = None) -> pd.DataFrame:
    """The forecast ``ahead`` weeks on from every week, made as if in that week. ``actual`` is empty while unknown.

    ``known`` has the same index as ``stored`` and holds what was known when that week's level came out. ``turned_out``
    is the weather of the days after that and ``weather`` the forecast of it, with the same columns. The model learns
    from the first and is used with the second. Weeks without a weather forecast get the forecast that needs none.
    """
    if not (stored.index.to_series().diff().dropna() == pd.Timedelta(days=7)).all():
        raise ValueError("The weeks must follow each other without gaps.")
    week, year = week_of_year(stored.index), stored.index.year.to_numpy()
    apart = np.abs(week[:, None] - week[None, :])
    apart = np.minimum(apart, 52 - apart)
    done = stored.index + pd.Timedelta(weeks=ahead)

    def usual(values: pd.DataFrame | pd.Series) -> pd.DataFrame | pd.Series:
        # The same week in earlier years, so everything used here was finished long before.
        return values.groupby(week).transform(lambda past: past.shift().expanding(5).mean())

    change = stored.shift(-ahead) - stored
    normal = usual(change)
    target = (change - normal).to_numpy()

    def correction(learn: pd.DataFrame, use: pd.DataFrame) -> np.ndarray:
        own = usual(learn)
        learn, use = (learn - own).to_numpy(), (use - own).to_numpy()
        old = np.isfinite(learn).all(axis=1) & np.isfinite(target)
        found = np.full(len(stored), np.nan)
        for i in np.flatnonzero(np.isfinite(use).all(axis=1)):
            used = old & (done < pd.Timestamp(year[i], 1, 1)) & (apart[i] <= LEARN_NEARBY)
            if used.sum() < 60:
                continue
            size = learn[used].std(axis=0)
            past = learn[used] / size
            effect = np.linalg.solve(past.T @ past + PULL * len(past) * np.eye(past.shape[1]), past.T @ target[used])
            found[i] = use[i] / size @ effect
        return found

    without = stored + normal + correction(known, known)
    middle, has_weather = without.copy(), pd.Series(False, stored.index)
    if weather is not None:
        better = stored + normal + correction(known.join(turned_out), known.join(weather))
        has_weather = better.notna()
        middle = better.where(has_weather, without)
    actual = stored + change
    errors, finished = (actual - without).to_numpy(), (actual - without).notna().to_numpy()
    low, high = np.full(len(stored), np.nan), np.full(len(stored), np.nan)
    near, place = apart <= NEARBY, np.arange(len(stored))
    for i in range(len(stored)):
        over = finished & (place + ahead <= i)
        used = near[i] & over
        if used.sum() < 40 or not np.isfinite(middle.iloc[i]):
            continue
        width = 1.0
        if has_weather.iloc[i]:
            # Too few years of weather forecasts for a range of their own: the other range, made narrower by as much
            # as the weather forecasts have cut the average miss so far.
            both = over & has_weather.to_numpy()
            if both.sum() >= 52:
                width = min(1.0, float((actual - middle)[both].abs().mean() / np.abs(errors[both]).mean()))
        low[i], high[i] = middle.iloc[i] + width * np.quantile(errors[used], [0.1, 0.9])
    return pd.DataFrame({"middle": middle, "low": low, "high": high, "without": without, "usual": stored + normal, "same": stored,
                         "actual": actual, "has_weather": has_weather})


def score(found: pd.DataFrame, only_weather: bool = False) -> dict[str, float]:
    """Average miss of the forecast and simpler guesses, and how often the range held.

    Either on every week since 2018 for the forecast without weather forecasts, or on the weeks that had one.
    """
    tested = found[found.index.year >= FIRST_SCORED_YEAR].dropna()
    if only_weather:
        tested = tested[tested["has_weather"]]
    names = ("middle", "without", "usual", "same") if only_weather else ("without", "usual", "same")
    miss = {name: float((tested[name] - tested["actual"]).abs().mean()) for name in names}
    if only_weather:
        miss["inside"] = float(((tested["actual"] >= tested["low"]) & (tested["actual"] <= tested["high"])).mean())
    return {**miss, "weeks": len(tested)}
