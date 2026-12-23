"""Trading rules that use the price range, and a battery plan that is careful about uncertain prices.

A quarter-hour's edge is how far its middle price lies from the day's average, and its uncertainty is the
distance from the middle price to the bad end of the 80% range: the high price when buying, the low price
when selling. Everything is known the day before, but the wind and sun forecast in the model comes out at 18:00,
after the auction has closed at 12:00.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .trading import BatteryConfig

CAUTION_LEVELS = (0.0, 0.25, 0.5, 1.0)
SMALLEST_SIZE = 0.05
STATES = 153  # battery levels in the plan


def edge_over_range(times: pd.Series, action: np.ndarray, low: pd.Series, middle: pd.Series, high: pd.Series,
                    market_timezone: str = "Europe/Copenhagen") -> np.ndarray:
    """Edge divided by uncertainty per interval: above 1 when the day's average lies outside the range."""
    day = pd.to_datetime(times, utc=True).dt.tz_convert(market_timezone).dt.date
    average = middle.groupby(day.to_numpy()).transform("mean")
    buying = (average - middle) / (high - middle).clip(lower=1)
    selling = (middle - average) / (middle - low).clip(lower=1)
    return np.select([action == "charge", action == "discharge"], [buying, selling], default=0.0)


def careful_prices(low: pd.Series, middle: pd.Series, high: pd.Series, caution: float) -> tuple[pd.Series, pd.Series]:
    """(price to plan buying with, price to plan selling with): the middle price moved towards the bad end."""
    return middle + caution * (high - middle), middle - caution * (middle - low)


def plan_battery_day(buy: np.ndarray, sell: np.ndarray, battery: BatteryConfig, step_hours: float = 0.25,
                     states: int = STATES) -> tuple[np.ndarray, np.ndarray]:
    """Best plan for one day at the given prices, starting and ending empty: MWh bought and sold per interval."""
    level = np.linspace(0, battery.capacity_mwh, states)
    change = level[None, :] - level[:, None]
    bought = np.where(change > 1e-9, change / battery.charge_efficiency, 0.0)
    sold = np.where(change < -1e-9, -change * battery.discharge_efficiency, 0.0)
    too_fast = np.maximum(bought, sold) > battery.power_mw * step_hours + 1e-6
    value = np.full(states, -np.inf)
    value[0] = 0.0
    came_from = np.zeros((len(buy), states), dtype=int)
    for step, (buy_price, sell_price) in enumerate(zip(buy, sell)):
        options = (value[:, None] - bought * (buy_price + battery.fee_per_mwh + battery.charge_fee_per_mwh)
                   + sold * (sell_price - battery.fee_per_mwh - battery.discharge_fee_per_mwh))
        options[too_fast] = -np.inf
        came_from[step] = options.argmax(axis=0)
        value = options[came_from[step], np.arange(states)]
    charge, discharge, state = np.zeros(len(buy)), np.zeros(len(buy)), 0
    for step in range(len(buy) - 1, -1, -1):
        before = came_from[step, state]
        charge[step], discharge[step] = bought[before, state], sold[before, state]
        state = before
    return charge, discharge


def plan_result(charge: np.ndarray, discharge: np.ndarray, actual: np.ndarray, battery: BatteryConfig) -> float:
    return float((discharge * (actual - battery.fee_per_mwh - battery.discharge_fee_per_mwh)
                  - charge * (actual + battery.fee_per_mwh + battery.charge_fee_per_mwh)).sum())


def describe_days(daily: np.ndarray) -> dict[str, float]:
    total = np.cumsum(daily)
    worst = np.sort(daily)[: max(1, round(len(daily) / 10))]
    return {"profit": float(daily.sum()), "worst_days": float(worst.mean()), "losing_days": float((daily < 0).mean()),
            "largest_drop": float((np.maximum.accumulate(np.maximum(total, 0)) - total).max())}


def likely_difference(daily: np.ndarray, base: np.ndarray, draws: int = 4000, seed: int = 7) -> list[float]:
    """95% interval for the difference in total profit, resampling whole days."""
    difference = daily - base
    picks = np.random.default_rng(seed).integers(0, len(difference), size=(draws, len(difference)))
    return [float(v) for v in np.quantile(difference[picks].sum(axis=1), [0.025, 0.975])]
