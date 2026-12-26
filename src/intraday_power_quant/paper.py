"""Paper trading of the five rules in the lab's book: a battery that trades in the day-ahead auction.

The orders for a day follow from the forecast made that morning and from what is in the battery, so they can be written
down before the auction closes at 12:00. They take any price: the battery buys and sells what it ordered at whatever the
auction sets, and is assumed to be too small to move the price.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd

from .custom_strategy import prepare_custom_signals
from .lab_presets import load_presets, preset_request
from .stages import DANISH
from .trading import BatteryConfig, _simulate_battery_dispatch

BOOK = ["Cheapest 20% / priciest 20%", "Forecast momentum", "Night long, evening short", "Daily z-score reversion", "Power vs gas"]
TOGETHER = "All five"
EFFICIENCY = 0.85  # of a full round trip
FIRST_EFFICIENCY = 0.90  # what live orders were made with before their files said so
BATTERY = BatteryConfig(charge_efficiency=EFFICIENCY**0.5, discharge_efficiency=EFFICIENCY**0.5, capacity_mwh=100, power_mw=25, charge_fee_per_mwh=115.41, discharge_fee_per_mwh=10.71)  # the lab's own settings
DKK = 7.46  # kroner for a euro; the krone is pegged and stays within a fraction of a percent of this
GAS_DAYS = 3  # the newest gas price known in the morning is for the day before yesterday, three days before delivery
EMPTY = {name: 0.0 for name in [*BOOK, TOGETHER]}


def day_times(day: str) -> pd.DatetimeIndex:
    start = pd.Timestamp(day, tz=DANISH)
    return pd.date_range(start, start + pd.DateOffset(days=1), freq="15min", inclusive="left").tz_convert("UTC")


def _run(actions, stored: float, times: pd.DatetimeIndex, power=None, efficiency: float = EFFICIENCY) -> tuple[np.ndarray, float]:
    """What the battery really does with these wishes, in MW (selling is positive), and what is left in it."""
    frame = pd.DataFrame({"HourUTC": times, "Actual_Price": 0.0, "Wish": actions})
    if power is not None:
        frame["Requested_Power_MW"] = power
    done = _simulate_battery_dispatch(frame, replace(BATTERY, initial_soc_mwh=stored, charge_efficiency=efficiency**0.5, discharge_efficiency=efficiency**0.5), "HourUTC", "Actual_Price", "Wish")[0]
    return done["Dispatch_MW"].to_numpy(float), float(done["State_Of_Charge_MWh"].iloc[-1])


def orders(day: str, forecast: pd.Series, gas: float, stored: dict[str, float], efficiency: float = EFFICIENCY) -> tuple[dict[str, np.ndarray], dict[str, float]]:
    """MW for every quarter-hour of the day, for each rule alone and for all five sharing one battery.

    ``forecast`` is in EUR/MWh. It must cover the day; the hour before midnight is used if it is there.
    """
    times = day_times(day)
    before = pd.date_range(times[0] - pd.Timedelta(hours=1), periods=4, freq="15min")
    price = forecast.reindex(before.append(times)).to_numpy(float) * DKK
    if not np.isfinite(price[4:]).all() or not np.isfinite(gas):
        raise ValueError(f"The forecast or the gas price for {day} is not complete.")
    # Nothing here is a real price: the rules may only see the forecast.
    frame = pd.DataFrame({"HourUTC": before.append(times), "Prediction_DKK": price, "Hourly_Baseline_DKK": price, "Actual_Price_DKK": 0.0, "gas_price_lag_96": gas})
    presets, found, left = {p["name"]: p for p in load_presets()}, {}, {}
    for name in BOOK:
        wishes = prepare_custom_signals(frame, preset_request(presets[name], "battery"))["Requested_Action"].to_numpy()[4:]
        found[name], left[name] = _run(wishes, stored[name], times, efficiency=efficiency)
    net = sum(found[name] for name in BOOK) / len(BOOK)
    found[TOGETHER], left[TOGETHER] = _run(np.where(net < 0, "charge", np.where(net > 0, "discharge", "hold")), stored[TOGETHER], times, np.abs(net), efficiency)
    return found, left


def profit(power: np.ndarray, price: np.ndarray) -> float:
    """DKK for a day of orders at the auction's prices in EUR/MWh, after fees. Wear on the battery is not counted."""
    energy = np.asarray(power, float) / 4
    fees = np.where(energy < 0, -energy * BATTERY.charge_fee_per_mwh, energy * BATTERY.discharge_fee_per_mwh)
    return float((energy * np.asarray(price, float) * DKK - fees).sum())


def gas_known(gas: pd.Series) -> pd.Series:
    """The gas price a morning's orders can use, by delivery day."""
    daily = gas.copy()
    daily.index = pd.DatetimeIndex(daily.index).tz_localize(None).normalize() + pd.Timedelta(days=GAS_DAYS)
    daily = daily.asfreq("D").ffill(limit=7)
    return daily.set_axis(daily.index.strftime("%Y-%m-%d"))


def trade(days: list[str], forecast: pd.Series, gas: pd.Series, price: pd.Series, stored: dict[str, float] | None = None) -> tuple[pd.DataFrame, dict[str, float]]:
    """Profit in DKK per day and rule, one day after the other. ``gas`` is by delivery day, see ``gas_known``."""
    left, rows = dict(stored or EMPTY), {}
    for day in days:
        done, left = orders(day, forecast, float(gas[day]), left)
        real = price.reindex(day_times(day)).to_numpy(float)
        rows[day] = {name: profit(power, real) for name, power in done.items()}
    return pd.DataFrame.from_dict(rows, orient="index"), left


def summary(daily: pd.Series) -> dict:
    total = daily.cumsum()
    return {"total": round(float(daily.sum())), "per_day": round(float(daily.mean())), "losing_days": int((daily < 0).sum()), "worst_day": round(float(daily.min())),
            "largest_drop": round(float((total.cummax().clip(lower=0) - total).max()))}
