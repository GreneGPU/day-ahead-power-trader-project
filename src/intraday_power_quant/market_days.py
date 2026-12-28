"""What the market was like on each day, and how the paper trading strategies did in each kind of market."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .outages import DANISH, message_rows, missing_capacity

SPIKE = 300  # EUR/MWh in the most expensive quarter-hour
LARGE = 100  # MW that must be lost at once to count as a failure
UNPLANNED = 1
MOMENT = pd.Timedelta(hours=1)  # a failure is announced after it begins, or at most this long before


def price_days(price: pd.Series) -> pd.DataFrame:
    """Average, swing (highest minus lowest), highest price and hours below zero for each Danish day, in EUR/MWh."""
    day = price.groupby(price.index.tz_convert(DANISH).strftime("%Y-%m-%d"))
    return pd.DataFrame({"price": day.mean(), "swing": day.max() - day.min(), "top": day.max(), "negative": (price < 0).groupby(price.index.tz_convert(DANISH).strftime("%Y-%m-%d")).sum() / 4})


def outage_days(messages: list[dict], days: list[str]) -> pd.DataFrame:
    """MW of cables and power plants out of service, as known before each auction, and failures that came without warning.

    A cable is out in one direction or both; the larger one counts. The same unit failing twice in a day counts once.
    """
    first, last = pd.Timestamp(days[0], tz=DANISH), pd.Timestamp(days[-1], tz=DANISH) + pd.DateOffset(days=1)
    times = pd.date_range(first, last, freq="h", inclusive="left").tz_convert("UTC")
    rows = message_rows(messages)
    missing = missing_capacity(rows, times)
    out = (missing[["cables_in", "cables_out"]].max(axis=1) + missing["plants"]).groupby(times.tz_convert(DANISH).strftime("%Y-%m-%d")).mean()
    sudden = {message["messageId"] for message in messages if message.get("unavailabilityType") == UNPLANNED}
    told = rows[rows["group"].isin(["cables_in", "cables_out", "plants"])].sort_values("version").drop_duplicates("id")
    told = told[told["id"].isin(sudden) & ~told["cancelled"] & (told["missing"] >= LARGE)]
    late = told["published"] - told["start"]
    told = told[(late >= -MOMENT) & (late <= pd.Timedelta(days=1))]
    failed = told.assign(day=told["start"].dt.tz_convert(DANISH).dt.strftime("%Y-%m-%d")).drop_duplicates(["day", "unit"]).groupby("day").size()
    return pd.DataFrame({"out": out, "failures": failed}).reindex(days).fillna(0)


def kinds(market: pd.DataFrame) -> dict[str, tuple[str, pd.Series]]:
    """Kinds of days, with how each is defined. A day can be of several kinds. "Fifth" is a fifth of the days."""
    low, high = market.quantile(0.2), market.quantile(0.8)
    return {
        "Every day": ("", pd.Series(True, market.index)),
        "High prices": (f"Average above {high['price']:.0f}", market["price"] > high["price"]),
        "Low prices": (f"Average below {low['price']:.0f}", market["price"] < low["price"]),
        "Large swings": (f"More than {high['swing']:.0f} between lowest and highest", market["swing"] > high["swing"]),
        "Small swings": (f"Less than {low['swing']:.0f} between lowest and highest", market["swing"] < low["swing"]),
        "Price spikes": (f"A quarter-hour above {SPIKE}", market["top"] > SPIKE),
        "Negative prices": ("At least a quarter-hour below zero", market["negative"] > 0),
        "Much out of service": (f"More than {high['out']:,.0f} MW of cables and plants", market["out"] > high["out"]),
        "Sudden failures": (f"A cable or plant lost at least {LARGE} MW without warning", market["failures"] > 0),
    }


def by_kind(daily: pd.DataFrame, market: pd.DataFrame, recent: int = 7) -> list[dict]:
    """Average profit a day for each strategy in each kind of market, and how many of the last days were of that kind."""
    return [{"name": name, "means": meaning, "days": int(rows.sum()), "recent": int(rows.iloc[-recent:].sum()),
             "profit": {strategy: round(float(daily.loc[rows, strategy].mean())) if rows.any() else None for strategy in daily}}
            for name, (meaning, rows) in kinds(market).items()]


def by_month(daily: pd.DataFrame, market: pd.DataFrame) -> list[dict]:
    month = np.array([day[:7] for day in daily.index])
    return [{"month": name, "days": len(rows), **{key: round(float(rows[key].mean())) for key in ("price", "swing", "out")}, "top": round(float(rows["top"].max())), "failures": int(rows["failures"].sum()),
             "profit": {strategy: round(float(daily.loc[rows.index, strategy].sum())) for strategy in daily}}
            for name, rows in market.groupby(month)]
