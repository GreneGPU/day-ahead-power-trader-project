"""How much a plan could lose in a day, judged before the day starts.

The rules decide from forecasts, so the plan for a whole day is known before its prices are. Its result
is then a fixed amount per DKK of price in each quarter-hour, and a range of prices becomes a range of results.

Two ways to get that range, both using only earlier days, with recent days counting more:

* **forecast**: what the forecast says today's plan will make, plus how far earlier days of the same rule
  ended from what the forecast said then. Adding ordinary forecast errors to today's plan is not enough: a rule
  that buys the cheapest forecast hours picks exactly the hours where the forecast is most likely too low.
* **past prices**: today's plan at the prices of each earlier day (historical simulation, the usual method).
"""
from __future__ import annotations

from math import comb

import numpy as np
import pandas as pd

from .price_range import HALF_LIFE_DAYS, _weighted_quantiles

MIN_DAYS = 21  # earlier days needed before the first limit
MIN_CHECKED_DAYS = 15  # fewer checked days than this say nothing about how often a limit holds
CHANCES = (0.10, 0.05)
QUARTERS = 96


def _by_day(values: pd.Series, day: np.ndarray, quarter: np.ndarray, days: int) -> np.ndarray:
    table = np.full((days, QUARTERS), np.nan)
    table[day, quarter] = values.to_numpy(dtype=float)
    return table


def _limit(outcomes: np.ndarray, weights: np.ndarray, chance: float) -> tuple[float, float]:
    """The result the plan falls below with this chance, and the average result when it does."""
    limit = float(_weighted_quantiles(outcomes, weights, np.array([chance]))[0])
    worse = outcomes <= limit
    beyond = float(np.average(outcomes[worse], weights=weights[worse])) if worse.any() else limit
    return limit, beyond


def chance_of_count(count: int, days: int, chance: float) -> float:
    """Exact two-sided binomial p-value: how unusual this many days past the limit would be."""
    probability = [comb(days, k) * chance**k * (1 - chance) ** (days - k) for k in range(days + 1)]
    return float(min(1.0, sum(p for p in probability if p <= probability[count] * (1 + 1e-9))))


def daily_risk(
    history: pd.DataFrame,
    intervals: pd.DataFrame,
    trading_setup: str,
    forecast_col: str = "Prediction",
    market_timezone: str = "Europe/Copenhagen",
) -> dict[str, object]:
    """Limits before each day and what happened, for one rule over all of ``history``.

    ``intervals`` is the rule's own result per quarter-hour, without a daily loss limit: such a limit
    reacts to prices during the day, so the plan would no longer be known in advance.
    """
    if len(history) != len(intervals):
        raise ValueError("Risk needs the rule's result for every interval of the history.")
    local = pd.to_datetime(history["HourUTC"], utc=True).dt.tz_convert(market_timezone)
    dates = local.dt.date
    day, unique = pd.factorize(dates)
    quarter = (local.dt.hour * 4 + local.dt.minute // 15).to_numpy()
    days = len(unique)

    def table(values: pd.Series) -> np.ndarray:
        return _by_day(values, day, quarter, days)

    price = table(history["Actual_Price_DKK"])
    forecast = table(history[f"{forecast_col}_DKK"])
    complete = ~np.isnan(price).any(axis=1)  # days with a gap or a clock change are not used
    result = np.nansum(table(intervals["Cashflow"]), axis=1)

    # The plan as DKK of result per DKK of price in each quarter-hour, plus costs known in advance.
    if trading_setup == "battery":
        plan = np.nan_to_num(table(intervals["Dispatch_MW"])) * 0.25
        overnight = np.zeros(days)
    else:
        position = np.nan_to_num(table(intervals["Position_MWh"]))
        plan = np.zeros((days, QUARTERS))
        plan[:, 1:] += position[:, :-1]
        plan[:, :-1] -= position[:, :-1]
        overnight = position[:, -1]  # closed at the imbalance price, after the last quarter-hour
    settlement = np.nan_to_num(table(history["Imbalance_Price_DKK"] - history["Actual_Price_DKK"])[:, -1])
    costs = np.nansum(plan * np.nan_to_num(price), axis=1) + overnight * settlement - result
    expected = np.nansum(plan * np.nan_to_num(forecast), axis=1) - costs
    size = np.abs(plan).sum(axis=1)
    active = complete & (size > 0)

    rows: list[dict[str, object]] = []
    for today in np.flatnonzero(active):
        own = np.flatnonzero(active[:today])
        if len(own) < MIN_DAYS:
            continue
        past = np.flatnonzero(complete[:today])
        outcomes = {
            # Surprises are scaled by plan size, so a busy day is not judged by quiet ones.
            "forecast": (expected[today] + (result[own] - expected[own]) * size[today] / size[own], own),
            "past_prices": (price[past] @ plan[today] + overnight[today] * settlement[past] - costs[today], past),
        }
        row: dict[str, object] = {"date": unique[today].isoformat(), "result": float(result[today]),
                                  "expected": float(expected[today])}
        for method, (values, used) in outcomes.items():
            weights = 0.5 ** ((today - used) / HALF_LIFE_DAYS)
            row[method] = [dict(zip(("limit", "beyond"), _limit(values, weights, chance))) for chance in CHANCES]
        rows.append(row)

    checked = len(rows)
    methods: dict[str, list[dict[str, float | None]]] = {}
    if checked >= MIN_CHECKED_DAYS:
        actual = np.array([row["result"] for row in rows])
        for method in ("forecast", "past_prices"):
            methods[method] = []
            for index, chance in enumerate(CHANCES):
                limit = np.array([row[method][index]["limit"] for row in rows])
                past_limit = actual < limit
                count = int(past_limit.sum())
                miss = actual - limit
                beyond = np.array([row[method][index]["beyond"] for row in rows])
                methods[method].append({
                    "chance": chance, "past_limit": count, "expected": chance * checked,
                    "p_value": chance_of_count(count, checked, chance), "average_limit": float(limit.mean()),
                    # On the days past the limit: the average result, and the average that was predicted for them.
                    "actual_beyond": float(actual[past_limit].mean()) if count else None,
                    "predicted_beyond": float(beyond[past_limit].mean()) if count else None,
                    # Lower is better: rewards limits that hold as often as promised without being needlessly low.
                    "loss": float(np.maximum(chance * miss, (chance - 1) * miss).mean()),
                })
    return {"checked_days": checked, "enough_days": checked >= MIN_CHECKED_DAYS, "methods": methods, "days": rows}
