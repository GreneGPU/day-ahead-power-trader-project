"""What the paper trading has to beat: the battery's price invested in the S&P 500 instead.

    python scripts/build_market.py    # after build_strategy_history.py

Writes public/data/paper/market.json. The page works out each strategy's yearly return on the battery's price from it.
Share prices and dividends are Robert Shiller's monthly figures (github.com/datasets/s-and-p-500), the dollar rate is the
US central bank's (github.com/datasets/exchange-rates).
"""
from __future__ import annotations

import json

import pandas as pd

from build_paper import FOLDER
from build_strategy_history import FIRST
from intraday_power_quant.paper import BATTERY
from run_daily import write

SOURCE = "https://raw.githubusercontent.com/datasets"
# Ember, "How cheap is battery storage", December 2025: a large battery with four hours or more, built and connected to the grid.
USD_PER_KWH, PRICED_IN, LIFE_YEARS, RUNNING, FADE = 125, "2025-10", 20, 0.02, 0.02
AVERAGE_YEARS = 30


def total_return(shares: pd.DataFrame, first: str, last: str) -> float:
    """What one dollar has become from one month to another, with dividends invested again. Late dividends repeat the last known."""
    months = shares.loc[first:last]
    return float(((months["SP500"] + months["Dividend"] / 12) / months["SP500"].shift(1)).iloc[1:].prod())


def yearly(growth: float, months: int) -> float:
    return growth ** (12 / months) - 1


def main() -> None:
    shares = pd.read_csv(f"{SOURCE}/s-and-p-500/main/data/data.csv", index_col="Date")
    shares.index = shares.index.str[:7]
    shares["Dividend"] = shares["Dividend"].ffill()
    rates = pd.read_csv(f"{SOURCE}/exchange-rates/main/data/daily.csv")
    rates = rates[rates["Country"] == "Denmark"].set_index("Date")["Exchange rate"].astype(float)
    dollar = rates.groupby(rates.index.str[:7]).mean()
    start = f"{pd.Period(FIRST[:7], 'M') - 1}"  # the month before the strategies' first day
    last = min(shares.index[-1], dollar.index[-1])
    months = len(shares.loc[start:last]) - 1
    growth = total_return(shares, start, last)
    in_kroner = growth * dollar[last] / dollar[start]
    # Less than a year is given as it is, a longer time as an average year.
    show = (lambda value: yearly(value, months)) if months > 12 else (lambda value: value - 1)
    history = json.loads((FOLDER / "history.json").read_text(encoding="utf-8"))
    write(FOLDER / "market.json", {
        "profit_a_year": {name: round(sum(days) / len(days) * 365) for name, days in history["daily"].items()}, "profit_from": history["first"], "profit_to": history["last"],
        "battery": {"price_dkk": round(USD_PER_KWH * BATTERY.capacity_mwh * 1000 * dollar[PRICED_IN], -5), "life_years": LIFE_YEARS, "running": RUNNING, "fade": FADE},
        "shares": {"average": round(yearly(total_return(shares, f"{pd.Period(start, 'M') - 12 * AVERAGE_YEARS}", start), 12 * AVERAGE_YEARS), 4), "average_years": AVERAGE_YEARS,
                   "since": start, "last": last, "dollars": round(show(growth), 4), "kroner": round(show(in_kroner), 4)}})
    print((FOLDER / "market.json").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
