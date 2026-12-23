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


def forecasts(stored: pd.Series, ahead: int, known: pd.DataFrame) -> pd.DataFrame:
    """The forecast ``ahead`` weeks on from every week, made as if in that week. ``actual`` is empty while unknown.

    ``known`` has the same index as ``stored`` and holds what was known when that week's level came out.
    """
    if not (stored.index.to_series().diff().dropna() == pd.Timedelta(days=7)).all():
        raise ValueError("The weeks must follow each other without gaps.")
    week, year = week_of_year(stored.index), stored.index.year.to_numpy()

    def usual(values: pd.DataFrame | pd.Series) -> pd.DataFrame | pd.Series:
        # The same week in earlier years, so everything used here was finished long before.
        return values.groupby(week).transform(lambda past: past.shift().expanding(5).mean())

    change = stored.shift(-ahead) - stored
    normal = usual(change)
    unusual, target = (known - usual(known)).to_numpy(), (change - normal).to_numpy()
    complete = np.isfinite(unusual).all(axis=1)
    apart = np.abs(week[:, None] - week[None, :])
    apart = np.minimum(apart, 52 - apart)
    done = stored.index + pd.Timedelta(weeks=ahead)
    correction = np.full(len(stored), np.nan)
    for this in range(year[0], year[-1] + 1):
        old = complete & np.isfinite(target) & (done < pd.Timestamp(this, 1, 1))
        for i in np.flatnonzero((year == this) & complete):
            used = old & (apart[i] <= LEARN_NEARBY)
            if used.sum() < 60:
                continue
            size = unusual[used].std(axis=0)
            past = unusual[used] / size
            effect = np.linalg.solve(past.T @ past + PULL * len(past) * np.eye(past.shape[1]), past.T @ target[used])
            correction[i] = unusual[i] / size @ effect
    middle = stored + normal + correction
    error = stored + change - middle
    low, high = np.full(len(stored), np.nan), np.full(len(stored), np.nan)
    near = apart <= NEARBY
    errors, finished = error.to_numpy(), error.notna().to_numpy()
    for i in range(len(stored)):
        used = near[i] & finished & (np.arange(len(stored)) + ahead <= i)
        if used.sum() >= 40 and np.isfinite(middle.iloc[i]):
            low[i], high[i] = middle.iloc[i] + np.quantile(errors[used], [0.1, 0.9])
    return pd.DataFrame({"middle": middle, "low": low, "high": high, "usual": stored + normal, "same": stored, "actual": stored + change})


def score(found: pd.DataFrame) -> dict[str, float]:
    """Average miss of the forecast and two simpler guesses, and how often the range held, on the scored years."""
    tested = found[found.index.year >= FIRST_SCORED_YEAR].dropna()
    miss = {name: float((tested[name] - tested["actual"]).abs().mean()) for name in ("middle", "usual", "same")}
    return {**miss, "inside": float(((tested["actual"] >= tested["low"]) & (tested["actual"] <= tested["high"])).mean()), "weeks": len(tested)}
