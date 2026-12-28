"""How each paper trading strategy has done since January 2026, by month and by kind of market.

    python scripts/collect_daily.py
    python scripts/collect_outages.py 2024        # older messages matter: some outages last more than a year
    python scripts/build_strategy_history.py      # after build_paper.py

From FIRST_DAY of the paper trading the results are the same as on the page. The days before are worked out in the same
way, from forecasts made without later prices. The model's design was chosen on January to June, so only the days from
July on were new to it.
"""
from __future__ import annotations

import json

import pandas as pd

from build_daily_test import FINAL
from build_paper import FIRST_DAY, FOLDER, TRADED, accounts, day_range, forecasts, others
from collect_daily import read
from collect_outages import load_messages
from intraday_power_quant.market_days import by_kind, by_month, outage_days, price_days
from intraday_power_quant.paper import NOW, STRATEGIES, gas_known, trade
from run_daily import clock, write

FIRST = "2026-01-01"


def main() -> None:
    price, gas = read("prices")["DK1"], gas_known(read("gas")["gas"])
    before = trade(day_range(FIRST, f"{pd.Timestamp(FIRST_DAY) - pd.Timedelta(days=1):%Y-%m-%d}"), forecasts(), gas, price)[0]
    daily = pd.concat([part.join(others(list(part.index), gas, price)) for part in (before, accounts(price).drop(columns=TRADED))])
    if set(daily) - {NOW} != set(STRATEGIES) or daily.isna().any().any():
        raise SystemExit("Wind, sun or demand is missing, so not every strategy can be followed.")
    daily = daily[[*STRATEGIES, *([NOW] if NOW in daily else [])]]
    daily = daily[daily.index < f"{clock():%Y-%m-%d}"]  # failures are only known when the day is over
    messages = load_messages()
    if not messages:
        raise SystemExit("No outage messages. Run collect_outages.py first.")
    market = price_days(price).reindex(daily.index).join(outage_days(messages, list(daily.index)))
    if market.isna().any().any():
        raise SystemExit("Prices or outages are missing for some days.")
    week = market.iloc[-7:]
    write(FOLDER / "history.json", {"unit": "DKK", "first": daily.index[0], "last": daily.index[-1], "unseen_from": f"{FINAL:%Y-%m-%d}",
                                    "daily": {name: [round(v) for v in daily[name]] for name in daily}, "kinds": by_kind(daily, market), "months": by_month(daily, market),
                                    "week": {"price": round(week["price"].mean()), "swing": round(week["swing"].mean())}, "usual": {"price": round(market["price"].median()), "swing": round(market["swing"].median())}})
    print(json.dumps({"days": len(daily), "totals": {name: round(daily[name].sum()) for name in daily}}))


if __name__ == "__main__":
    main()
