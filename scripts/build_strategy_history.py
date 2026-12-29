"""How each paper trading strategy has done since January 2026, by month and by kind of market.

    python scripts/collect_daily.py
    python scripts/collect_outages.py 2024        # older messages matter: some outages last more than a year
    python scripts/build_strategy_history.py      # after build_paper.py

The results are the same as in the paper trading, up to yesterday. The model's design was chosen on January to June, so only the days from
July on were new to it.
"""
from __future__ import annotations

import json

from build_daily_test import FINAL
from build_paper import FOLDER, TRADED, whole_year, with_pay
from collect_daily import read
from collect_outages import load_messages
from intraday_power_quant.market_days import by_kind, by_month, outage_days, price_days
from intraday_power_quant.paper import NOW, STRATEGIES, gas_known
from run_daily import clock, write


def main() -> None:
    price, gas = read("prices")["DK1"], gas_known(read("gas")["gas"])
    daily, paid, _ = whole_year(gas, price)
    daily = daily.drop(columns=TRADED)
    if set(daily) - {NOW} != set(STRATEGIES) or daily.isna().any().any():
        raise SystemExit("Wind, sun, demand or reserve prices are missing, so not every strategy can be followed.")
    daily = daily[[*STRATEGIES, *([NOW] if NOW in daily else [])]]
    daily = daily[daily.index < f"{clock():%Y-%m-%d}"]  # failures are only known when the day is over
    messages = load_messages()
    if not messages:
        raise SystemExit("No outage messages. Run collect_outages.py first.")
    market = price_days(price).reindex(daily.index).join(outage_days(messages, list(daily.index)))
    if market.isna().any().any():
        raise SystemExit("Prices or outages are missing for some days.")
    week, both = market.iloc[-7:], with_pay(daily, paid.loc[daily.index])
    write(FOLDER / "history.json", {"unit": "DKK", "first": daily.index[0], "last": daily.index[-1], "unseen_from": f"{FINAL:%Y-%m-%d}",
                                    "daily": {name: [round(v) for v in daily[name]] for name in daily}, "kinds": by_kind(daily, market), "months": by_month(daily, market),
                                    "with_reserves": {"daily": {name: [round(v) for v in both[name]] for name in both}, "kinds": by_kind(both, market), "months": by_month(both, market)},
                                    "week": {"price": round(week["price"].mean()), "swing": round(week["swing"].mean())}, "usual": {"price": round(market["price"].median()), "swing": round(market["swing"].median())}})
    print(json.dumps({"days": len(daily), "totals": {name: round(daily[name].sum()) for name in daily}}))


if __name__ == "__main__":
    main()
