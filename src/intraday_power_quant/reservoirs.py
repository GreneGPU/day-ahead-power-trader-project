"""How much water Norway's dams hold over the coming weeks, with a range, using only what was known at the time.

The forecast is the usual change for the time of year plus a share of last week's surprise, because a wet or cold
spell tends to last. The range comes from the forecast's own earlier errors at about the same time of year.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

WEEKS_AHEAD = 8
FIRST_SCORED_YEAR = 2010
NEARBY = 4  # weeks of the year either side whose earlier errors make the range
USUAL_YEARS = 20


def week_of_year(index: pd.DatetimeIndex) -> np.ndarray:
    return index.isocalendar().week.clip(upper=52).to_numpy(dtype=int)


def against_earlier_years(levels: pd.Series, least: int = 10) -> pd.DataFrame:
    """Lowest, middle and highest level at the same time of year over the years before, 20 at most."""
    past = levels.groupby(week_of_year(levels.index))
    found = {name: past.transform(lambda own, how=how: getattr(own.shift().rolling(USUAL_YEARS, min_periods=least), how)())
             for name, how in (("low", "min"), ("usual", "median"), ("high", "max"))}
    return pd.DataFrame(found)


def forecasts(stored: pd.Series, ahead: int) -> pd.DataFrame:
    """The forecast ``ahead`` weeks on from every week, made as if in that week. ``actual`` is empty while unknown."""
    if not (stored.index.to_series().diff().dropna() == pd.Timedelta(days=7)).all():
        raise ValueError("The weeks must follow each other without gaps.")
    week, year = week_of_year(stored.index), stored.index.year.to_numpy()
    by_week = pd.Series(week, stored.index)

    def usual(change: pd.Series) -> pd.Series:
        # The same week in earlier years, so every change used here was finished long before.
        return change.groupby(by_week).transform(lambda past: past.shift().expanding(5).mean())

    last_change, change = stored.diff(), stored.shift(-ahead) - stored
    surprise, normal = last_change - usual(last_change), usual(change)
    done = pd.Series(stored.index + pd.Timedelta(weeks=ahead), stored.index)
    middle = pd.Series(np.nan, stored.index)
    for this in range(FIRST_SCORED_YEAR - 8, year[-1] + 1):
        old = (done < pd.Timestamp(this, 1, 1)) & surprise.notna() & normal.notna() & change.notna()
        if old.sum() < 52:
            continue
        share = float((surprise[old] * (change - normal)[old]).sum() / (surprise[old] ** 2).sum())
        now = year == this
        middle[now] = (stored + normal + share * surprise)[now]
    error = stored + change - middle
    low, high = np.full(len(stored), np.nan), np.full(len(stored), np.nan)
    apart = np.abs(week[:, None] - week[None, :])
    near = np.minimum(apart, 52 - apart) <= NEARBY
    errors, known = error.to_numpy(), error.notna().to_numpy()
    for i in range(len(stored)):
        used = near[i] & known & (np.arange(len(stored)) + ahead <= i)
        if used.sum() >= 40 and np.isfinite(middle.iloc[i]):
            low[i], high[i] = middle.iloc[i] + np.quantile(errors[used], [0.1, 0.9])
    return pd.DataFrame({"middle": middle, "low": low, "high": high, "usual": stored + normal, "same": stored, "actual": stored + change})


def score(found: pd.DataFrame) -> dict[str, float]:
    """Average miss of the forecast and two simpler guesses, and how often the range held, on the scored years."""
    tested = found[found.index.year >= FIRST_SCORED_YEAR].dropna()
    miss = {name: float((tested[name] - tested["actual"]).abs().mean()) for name in ("middle", "usual", "same")}
    return {**miss, "inside": float(((tested["actual"] >= tested["low"]) & (tested["actual"] <= tested["high"])).mean()), "weeks": len(tested)}
