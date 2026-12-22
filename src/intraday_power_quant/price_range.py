"""A low, middle and high price around the forecast, learned only from earlier forecast errors.

For each Copenhagen delivery day, the range is the forecast plus the spread of past errors
(actual price minus forecast) at about the same time of day, with recent days counting more.
Day D's auction closes at noon on day D-1, when every price up to and including day D-1 is already
published, so errors from all days before D may be used and none from D itself.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

QUANTILES = {"P05": 0.05, "P10": 0.10, "P25": 0.25, "P50": 0.50, "P75": 0.75, "P90": 0.90, "P95": 0.95}
START_DAYS = 21  # days of errors needed before the first range
HALF_LIFE_DAYS = 21.0  # an error this many days old counts half as much as yesterday's
HOUR_WINDOW = 2  # use errors up to this many hours from the hour being forecast


def _weighted_quantiles(values: np.ndarray, weights: np.ndarray, levels: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="stable")
    values, weights = values[order], weights[order]
    position = (np.cumsum(weights) - 0.5 * weights) / weights.sum()
    return np.interp(levels, position, values)


def _local_days(times: pd.Series, market_timezone: str) -> tuple[np.ndarray, np.ndarray]:
    """Day number (calendar days since the first) and hour of each interval, in local time."""
    local = pd.to_datetime(times, utc=True).dt.tz_convert(market_timezone)
    dates = local.dt.tz_localize(None).dt.normalize()
    return (dates - dates.min()).dt.days.to_numpy(), local.dt.hour.to_numpy()


def price_ranges(
    times: pd.Series,
    forecast: pd.Series,
    actual: pd.Series,
    start_days: int = START_DAYS,
    half_life_days: float = HALF_LIFE_DAYS,
    hour_window: int = HOUR_WINDOW,
    market_timezone: str = "Europe/Copenhagen",
) -> pd.DataFrame:
    """Price quantiles per interval, one column per entry in ``QUANTILES``; empty for the first ``start_days``.

    ``actual`` may be missing for the day being forecast: it is never read for that day or later ones.
    """
    day, hour = _local_days(times, market_timezone)
    centre = forecast.to_numpy(dtype=float)
    error = actual.to_numpy(dtype=float) - centre
    known = np.isfinite(error)
    levels = np.array(list(QUANTILES.values()))
    result = np.full((len(centre), len(levels)), np.nan)
    for today in np.unique(day):
        past = known & (day < today)
        if len(np.unique(day[past])) < start_days:
            continue
        past_error, past_hour = error[past], hour[past]
        weight = 0.5 ** ((today - day[past]) / half_life_days)
        for this_hour in np.unique(hour[day == today]):
            distance = np.abs(past_hour - this_hour)
            near = np.minimum(distance, 24 - distance) <= hour_window
            rows = (day == today) & (hour == this_hour)
            result[rows] = centre[rows, None] + _weighted_quantiles(past_error[near], weight[near], levels)
    return pd.DataFrame(result, columns=list(QUANTILES), index=times.index)


def quantile_loss(actual: np.ndarray, ranges: np.ndarray) -> float:
    """Average pinball loss over ``QUANTILES``, doubled so that a single middle price gives its average miss.

    It rewards ranges that are both narrow and right; lower is better."""
    levels = np.array(list(QUANTILES.values()))
    miss = actual[:, None] - ranges
    return float(2 * np.maximum(levels * miss, (levels - 1) * miss).mean())


def check_ranges(
    times: pd.Series,
    actual: pd.Series,
    ranges: pd.DataFrame,
    wind: pd.Series,
    draws: int = 2000,
    seed: int = 7,
    market_timezone: str = "Europe/Copenhagen",
) -> dict[str, object]:
    """How often prices landed inside the ranges, overall and in groups of intervals.

    The interval around the overall share resamples whole days, because neighbouring quarter-hours
    miss together. Groups are descriptive: they show where the range is too narrow or too wide.
    """
    use = ranges["P50"].notna().to_numpy()
    day, hour = _local_days(times, market_timezone)
    day, hour = day[use], hour[use]
    price = actual.to_numpy(dtype=float)[use]
    table = ranges.loc[use]
    low, high = table["P10"].to_numpy(), table["P90"].to_numpy()
    inside = (price >= low) & (price <= high)

    def share(lower: str, upper: str) -> float:
        return float(((price >= table[lower].to_numpy()) & (price <= table[upper].to_numpy())).mean())

    by_day = pd.DataFrame({"day": day, "inside": inside}).groupby("day")["inside"].agg(["sum", "count"]).to_numpy()
    picks = np.random.default_rng(seed).integers(0, len(by_day), size=(draws, len(by_day)))
    sampled = by_day[picks].sum(axis=1)
    interval = np.quantile(sampled[:, 0] / sampled[:, 1], [0.025, 0.975])

    day_wind = pd.Series(wind.to_numpy(dtype=float)[use]).groupby(day).transform("mean").to_numpy()
    middle_wind = np.median(day_wind)
    middle_price = np.median(table["P50"])
    groups = {
        "Night, 00 to 06": hour < 6,
        "Morning, 06 to 12": (hour >= 6) & (hour < 12),
        "Afternoon, 12 to 18": (hour >= 12) & (hour < 18),
        "Evening, 18 to 24": hour >= 18,
        "Calm days": day_wind <= middle_wind,
        "Windy days": day_wind > middle_wind,
        "Low expected price": table["P50"].to_numpy() <= middle_price,
        "High expected price": table["P50"].to_numpy() > middle_price,
    }

    def describe(mask: np.ndarray) -> dict[str, float]:
        return {
            "inside": float(inside[mask].mean()),
            "below": float((price[mask] < low[mask]).mean()),
            "above": float((price[mask] > high[mask]).mean()),
            "width": float((high[mask] - low[mask]).mean()),
        }

    shown = pd.to_datetime(times, utc=True)[use]
    return {
        "days": int(len(by_day)), "rows": int(use.sum()),
        "start": shown.min().isoformat(), "end": shown.max().isoformat(),
        "all": describe(np.ones(len(price), dtype=bool)),
        "inside_interval": [float(interval[0]), float(interval[1])],
        "levels": [
            {"aim": 0.5, "inside": share("P25", "P75")},
            {"aim": 0.8, "inside": share("P10", "P90")},
            {"aim": 0.9, "inside": share("P05", "P95")},
        ],
        "loss": quantile_loss(price, table.to_numpy()),
        "groups": [{"name": name, **describe(np.asarray(mask))} for name, mask in groups.items()],
    }
