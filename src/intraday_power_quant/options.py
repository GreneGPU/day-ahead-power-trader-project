"""Options on tomorrow's hourly prices: what they are worth, and a paper trade in each.

An option's value is the average of what it would pay over the outcomes that are likely: the forecast plus each of its
own misses at about the same time of day over the last 60 days. Free market prices for such options do not exist, so the
other side of each trade is a simple one: a seller who values the option the same way, but whose forecast is yesterday's
price. The settings below were chosen before any result was seen.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .paper import DKK
from .stages import DANISH

MISS_DAYS, FEWEST_DAYS = 60, 30
STRIKE_DAYS = 30
MARGIN = 0.05  # lost on every trade, whether buying or selling
POWER_MW = 10
CONTRACTS = {  # which price it follows, and what an hour pays for a price and a strike
    "Cap": ("price", lambda x, k: np.maximum(x - k, 0)),
    "Floor": ("price", lambda x, k: np.maximum(k - x, 0)),
    "Straddle": ("price", lambda x, k: np.abs(x - k)),
    "Cable to Germany": ("gap", lambda x, k: np.maximum(x, 0)),
    "Cable from Germany": ("gap", lambda x, k: np.maximum(-x, 0)),
}


def day_hours(day: str) -> pd.DatetimeIndex:
    start = pd.Timestamp(day, tz=DANISH)
    return pd.date_range(start, start + pd.DateOffset(days=1), freq="h", inclusive="left").tz_convert("UTC")


def outcomes(forecast: pd.Series, real: pd.Series, hours: pd.DatetimeIndex) -> list[np.ndarray]:
    """For each hour of the day, its forecast plus every known miss within an hour of the same time of day."""
    miss = (real - forecast).dropna()
    miss = miss[(miss.index < hours[0]) & (miss.index >= hours[0] - pd.Timedelta(days=MISS_DAYS))]
    if len(miss) < FEWEST_DAYS * 24:
        raise ValueError("Too few earlier forecasts to value an option.")
    clock, values = miss.index.tz_convert(DANISH).hour.to_numpy(), miss.to_numpy(float)
    middle = forecast.reindex(hours).to_numpy(float)
    if not np.isfinite(middle).all():
        raise ValueError("The forecast for the day is not complete.")
    return [middle[i] + values[np.isin((clock - hour + 1) % 24, (0, 1, 2))] for i, hour in enumerate(hours.tz_convert(DANISH).hour)]


def quotes(day: str, forecasts: dict[str, pd.Series], real: dict[str, pd.Series]) -> dict:
    """Strike, values and trades for a day. Series are hourly in EUR/MWh; "gap" is Germany minus western Denmark."""
    hours = day_hours(day)
    known = {name: series[series.index < hours[0]] for name, series in real.items()}  # nothing from the day itself
    recent = known["price"][known["price"].index >= hours[0] - pd.Timedelta(days=STRIKE_DAYS)]
    strike = float(round(recent.mean() / 10) * 10)
    mine = {name: outcomes(forecasts[name], known[name], hours) for name in known}
    # The last hour of a day with 25 hours has no known price 24 hours earlier, so it takes the one from 48 hours before.
    simple = {name: outcomes(series.shift(24, freq="h").combine_first(series.shift(48, freq="h")), series, hours) for name, series in known.items()}
    found = {}
    for name, (follows, pays) in CONTRACTS.items():
        value, price = (float(np.mean([pays(x, strike).mean() for x in side[follows]])) for side in (mine, simple))
        trade = 1 if value > price * (1 + MARGIN) else -1 if value < price * (1 - MARGIN) else 0
        found[name] = {"value": round(value, 2), "price": round(price, 2), "trade": trade}
    return {"strike": strike, "contracts": found}


def settle(day: str, quote: dict, real: dict[str, pd.Series]) -> dict[str, dict[str, float]]:
    """What each option paid, EUR/MWh over the day, and the profit of the trade in DKK."""
    hours, found = day_hours(day), {}
    for name, (follows, pays) in CONTRACTS.items():
        contract = quote["contracts"][name]
        paid = float(pays(real[follows].reindex(hours).to_numpy(float), quote["strike"]).mean())
        gain = contract["trade"] * (paid - contract["price"]) - abs(contract["trade"]) * MARGIN * contract["price"]
        found[name] = {"paid": round(paid, 2), "profit": round(gain * POWER_MW * len(hours) * DKK)}
    return found
