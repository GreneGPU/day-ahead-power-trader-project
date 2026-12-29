"""Paper trading with the daily forecast: write tomorrow's orders before the auction, and count what earlier ones earned.

    python scripts/collect_daily.py
    python scripts/build_paper.py replay    # once: the two months before live orders began, from forecasts made without later prices
    python scripts/build_paper.py           # every morning, after run_daily.py

Orders are saved in public/data/paper as one file per day, before 12:00 Danish time, and never changed. The two months
before them were worked out again once, when the battery's efficiency was lowered from 90% to 85%. The live orders made
before that stand as they were, and so does what was in the battery when they began ("live_start" in replay.json). A day
without orders earns nothing.

Which strategy the battery follows is in strategy.json, a log of every change. scripts/change_strategy.py adds to it.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from datetime import timedelta
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from build_daily_test import HISTORY  # noqa: E402
from collect_daily import read  # noqa: E402
from intraday_power_quant.paper import BOOK, DKK, EFFICIENCY, FIRST_EFFICIENCY, NOW, OTHERS, RESERVES, TOGETHER, TRADED, day_times, expected_demand, follow, gas_known, lab_results, orders, profit, offers, reserve_pay, reserve_results, reserves_on, rules_on, spare, strategy_on, summary, trade, with_reserves  # noqa: E402
from intraday_power_quant.reserves import block_pay, still_open  # noqa: E402
from run_daily import AUCTION_CLOSES, FOLDER as FORECASTS, clock, saved, write  # noqa: E402

FOLDER = ROOT / "public" / "data" / "paper"
REPLAY, BOARD, LOG, LAB = (FOLDER / f"{name}.json" for name in ("replay", "summary", "strategy", "lab"))
START, FIRST_DAY, FIRST_LIVE = "2026-01-01", "2026-10-24", "2026-12-25"  # orders have been saved before the auction since FIRST_LIVE


def day_range(first: str, last: str) -> list[str]:
    return [f"{d:%Y-%m-%d}" for d in pd.date_range(first, last)]


def day_before(day: str) -> str:
    return f"{pd.Timestamp(day) - pd.Timedelta(days=1):%Y-%m-%d}"


def forecasts() -> pd.Series:
    test = pd.read_csv(HISTORY, index_col=0)["forecast"]
    test.index = pd.to_datetime(test.index, utc=True)
    live = saved(FORECASTS)["forecast"].astype(float)
    return pd.concat([test[~test.index.isin(live.index)], live]).sort_index()


def inputs() -> pd.DataFrame | None:
    """Wind and sun as forecast by the project, and the demand to expect, for the rules that look at them."""
    own, measured = read("own"), read("measured")
    if own is None or measured is None or "demand" not in measured:
        return None
    return own.assign(demand=expected_demand(measured["demand"], own.index))


def replay(forecast: pd.Series, gas: pd.Series, price: pd.Series) -> dict:
    last = day_before(FIRST_LIVE)
    daily, left = trade(day_range(FIRST_DAY, last), forecast, gas, price)
    return {"unit": "DKK", "first": FIRST_DAY, "last": last, "days": {name: [round(v) for v in daily[name]] for name in daily}, "stored": {k: round(v, 4) for k, v in left.items()}}


def order_files() -> list[dict]:
    return [json.loads(path.read_text(encoding="utf-8")) for path in sorted(FOLDER.glob("20??-??-??.json"))]


def changes() -> list[dict]:
    return json.loads(LOG.read_text(encoding="utf-8"))["changes"]


def place(now: pd.Timestamp, forecast: pd.Series, gas: pd.Series) -> None:
    """Tomorrow's orders, if there is a forecast, they are not written yet and the auction is still open."""
    day = f"{now.date() + timedelta(days=1)}"
    path = FOLDER / f"{day}.json"
    if path.exists() or now.hour >= AUCTION_CLOSES or day < FIRST_LIVE or not (FORECASTS / f"{day}.json").exists():
        return
    files = order_files()
    stored = files[-1]["stored"] if files else json.loads(REPLAY.read_text(encoding="utf-8"))["live_start"]
    battery = files[-1].get("battery", stored[TOGETHER]) if files else stored[TOGETHER]
    strategy = strategy_on(day, changes())
    rules, known = rules_on(day, changes()), inputs()
    done, left = orders(day, forecast, float(gas[day]), stored, rules=rules, inputs=known)
    extra = {}
    if strategy == RESERVES:
        capacity, offered = read("capacity"), still_open(now)
        if capacity is None or not len(capacity.reindex(day_times(f"{now.date()}")).dropna(how="all")):
            offered = ()  # without today's reserve prices there is nothing to choose from
        trades, chosen, battery = with_reserves(day, forecast, pd.DataFrame(columns=["fcr", "mfrr"], dtype=float) if capacity is None else capacity, battery, offered=offered)
        extra = {"reserves": chosen}
    else:
        held = battery
        trades, battery = follow(strategy, battery, day, forecast, float(gas[day]), stored, inputs=known, rules=rules)
        if reserves_on(day, changes()):  # what the trades leave free, for the reserves whose auctions are still open
            capacity, trades = read("capacity"), np.round(trades, 3)
            extra = {"reserves": ["none"] * 6 if capacity is None else spare(day, trades, held, offers([day], capacity), offered=still_open(now))[0]}
    made = clock()
    if made.date() != now.date() or made.hour >= AUCTION_CLOSES:
        return
    write(path, {"day": day, "made": made.tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%SZ"), "unit": "MW, selling is positive", "efficiency": EFFICIENCY, "gas": round(float(gas[day]), 2),
                 "orders": {name: [round(float(v), 3) for v in power] for name, power in done.items()}, "stored": {k: round(v, 4) for k, v in left.items()},
                 "strategy": strategy, "rules": rules, "trades": [round(float(v), 3) for v in trades], "battery": round(battery, 4), **extra})
    print(f"Orders for {day}, {strategy}: {np.abs(trades).sum() / 4:.0f} MWh bought and sold")


def lab(days: list[str], daily: pd.DataFrame, forecast: pd.Series, gas: pd.Series, price: pd.Series, paid: pd.DataFrame | None = None) -> dict:
    """What each ready-made rule in the front page's lab has made up to now, for the note under it."""
    imbalance = read("imbalance")
    found = lab_results(days, forecast, gas, price, inputs(), None if imbalance is None else imbalance["imbalance"])
    result = {"unit": "DKK", "first": days[0]}
    for setup, results in found.items():
        if len(results):
            result[setup] = {"last": results.index[-1], "days": len(results), "rules": {name: {"total": round(float(results[name].sum())), "losing_days": int((results[name] < 0).sum())} for name in results}}
    for name in BOOK:  # these have orders saved before the auction, so those count
        row = summary(daily[name].loc[days])
        result["battery"]["rules"][name] = {key: row[key] for key in ("total", "losing_days")}
    if paid is not None:  # the same with the pay for standing ready
        rules, both = result["battery"]["rules"], with_pay(daily, paid).loc[days]
        rules[RESERVES] = {}  # it cannot be followed without
        for name, rule in rules.items():
            row = summary(both[name])
            rule["with_reserves"] = {**{key: row[key] for key in ("total", "losing_days")}, "reserve": round(float(paid[name].loc[days].sum()))}
    return result


def with_pay(daily: pd.DataFrame, paid: pd.DataFrame) -> pd.DataFrame:
    """The profits with the pay for standing ready. RESERVES plans around that pay, so its profit has it already."""
    return daily + paid[daily.columns].assign(**({RESERVES: 0.0} if RESERVES in daily else {}))


def accounts(price: pd.Series, paid: dict | None = None, ready: dict | None = None) -> pd.DataFrame:
    """DKK for each day whose prices are out, for every strategy and for the battery that trades.

    ``paid`` gets the pay for standing ready on the live days: for the battery that trades only what its orders offered,
    for the others what their orders would have left free. ``ready`` gets what the trading battery offered.
    """
    past = json.loads(REPLAY.read_text(encoding="utf-8"))
    daily = pd.DataFrame(past["days"], day_range(past["first"], past["last"]), dtype=float)
    daily[TRADED] = daily[strategy_on(past["last"], changes())]
    files = {file["day"]: file for file in order_files()}
    last, capacity = max(files, default=past["last"]), read("capacity")
    earlier = {"stored": past["live_start"]}
    for day in day_range(FIRST_LIVE, last) if files else []:
        real = price.reindex(day_times(day))
        if real.isna().any():
            break  # its auction has not been held yet
        file = files.get(day)
        power = {**file["orders"], TRADED: file.get("trades", file["orders"][TOGETHER])} if file else {}
        daily.loc[day] = {name: profit(power[name], real) if file else 0.0 for name in daily}
        pay = {name: 0.0 for name in daily}
        if file and "reserves" in file:
            pay[TRADED] = reserve_pay(day, file["reserves"], capacity)
            if file["strategy"] == RESERVES:
                daily.loc[day, TRADED] += pay[TRADED]
                pay[TRADED] = 0.0
        if file and paid is not None:
            prices = offers([day], capacity)
            pay |= {name: spare(day, power[name], earlier["stored"].get(name, 0.0), prices, file.get("efficiency", FIRST_EFFICIENCY))[1] for name in daily if name != TRADED}
        if paid is not None:
            paid[day] = pay
        if ready is not None:
            ready[day] = file.get("reserves") if file else None
        earlier = file or earlier
    return daily


def others(days: list[str], gas: pd.Series, price: pd.Series) -> tuple[pd.DataFrame, pd.DataFrame | None, dict]:
    """The rules outside the book, and the five in use if one has been swapped. All their days are worked out afterwards.

    With their pay for standing ready, and what the five in use would have been kept ready for.
    """
    forecast, known, five, capacity = forecasts(), inputs(), rules_on("9999", changes()), read("capacity")
    results = lab_results(days, forecast, gas, price, known, capacity=capacity)
    found = results["battery"]
    found = found[[name for name in OTHERS if name in found]]
    paid, ready = ({}, {}) if capacity is not None else (None, None)
    if five != BOOK:
        found[NOW] = trade(days, forecast, gas, price, changes=[{"first_day": days[0], "strategy": TOGETHER, "rules": five}], inputs=known, capacity=capacity, paid=paid, ready=ready)[0][TRADED]
    if capacity is None:
        return found, None, {}
    pay = results["paid"][[name for name in OTHERS if name in found]]
    if paid:
        pay[NOW] = pd.DataFrame.from_dict(paid, orient="index")[TRADED]
    own = {}
    found[RESERVES] = reserve_results(days, forecast, capacity, price, own)
    pay[RESERVES] = pd.DataFrame.from_dict(own, orient="index")[RESERVES]
    return found, pay, ready


def paid_before(days: list[str], forecast: pd.Series, gas: pd.Series, price: pd.Series, capacity: pd.DataFrame | None) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    """Profits of the first five and their pay for standing ready, on days worked out afterwards."""
    paid = None if capacity is None else {}
    daily = trade(days, forecast, gas, price, capacity=capacity, paid=paid)[0]
    return daily, None if paid is None else pd.DataFrame.from_dict(paid, orient="index")


def whole_year(gas: pd.Series, price: pd.Series) -> tuple[pd.DataFrame, pd.DataFrame | None, dict]:
    """DKK for each day since START, for every strategy and for the battery that trades, and the pay for standing ready.

    The days before FIRST_DAY are worked out in the same way as the ones in replay.json, from forecasts made without later
    prices. The third is what the five in use would be kept ready for, by day. Without reserve prices there is no pay.
    """
    capacity, live = read("capacity"), {}
    earlier, since = day_range(START, day_before(FIRST_DAY)), accounts(price, None if capacity is None else live)
    replayed = [day for day in since.index if day < FIRST_LIVE]
    with ProcessPoolExecutor() as pool:
        first, second = (pool.submit(paid_before, days, forecasts(), gas, price, capacity) for days in (earlier, replayed))
        added = [pool.submit(others, days, gas, price) for days in (earlier, list(since.index))]
        before, pay = first.result()
        before[TRADED] = before[strategy_on(START, changes())]
        (old, old_pay, old_ready), (new, new_pay, new_ready) = (part.result() for part in added)
        daily = pd.concat([before.join(old), since.join(new)])
        if capacity is None:
            return daily, None, {}
        known = pd.concat([pay, second.result()[1], pd.DataFrame.from_dict(live, orient="index")])
        known[TRADED] = known[TRADED].fillna(0.0)
        return daily, known.join(pd.concat([old_pay, new_pay])), {**old_ready, **new_ready}


def with_earlier_days(log: list[dict]) -> list[dict]:
    """The log, with the strategy the days before the live ones are shown with: the last change marked "earlier".

    Those days are worked out afterwards anyway. The live days always count as their saved orders say.
    """
    marked = [change for change in log if change.get("earlier")]
    return [{**marked[-1], "first_day": START}, *log] if marked else log


def replays(log: list[dict], earlier: list[str], days: list[str], gas: pd.Series, price: pd.Series) -> list[tuple[pd.Series, pd.Series | None]]:
    """The strategies in use on the days before the live ones, and on every day with a naive forecast and one that is always
    right: profit, and pay for standing ready."""
    capacity = read("capacity")
    jobs = ((earlier, forecasts()), (days, price.shift(1, freq="D")), (days, price))
    with ProcessPoolExecutor() as pool:
        return list(pool.map(_replay, *zip(*[(span, forecast, gas, price, log, inputs(), capacity) for span, forecast in jobs])))


def _replay(days, forecast, gas, price, log, known, capacity) -> tuple[pd.Series, pd.Series | None]:
    paid = None if capacity is None else {}
    daily = trade(days, forecast, gas, price, changes=log, inputs=known, capacity=capacity, paid=paid)[0][TRADED]
    if paid is None:
        return daily, None
    pay = pd.DataFrame.from_dict(paid, orient="index")[TRADED]
    return daily, pay.where([strategy_on(day, log) != RESERVES for day in days], 0.0)


def figures(daily: pd.DataFrame, naive: pd.Series, right: pd.Series, files: set[str], paid: pd.DataFrame | None = None) -> dict:
    """The accounts as the page shows them. With ``paid`` the part that is reserve pay is stated."""
    live = daily[TRADED][daily.index >= FIRST_LIVE]
    results = {name: {**summary(daily[name]), "last_day": round(float(daily[name].iloc[-1])), "last_week": round(float(daily[name].iloc[-7:].sum()))} for name in daily}
    if paid is not None:
        for name, result in results.items():
            result["reserve"] = round(float(paid[name].sum()))
    return {"book": [round(v) for v in daily[TRADED]], "naive": [round(v) for v in naive], "traded": results[TRADED], "together": results[TOGETHER], "now": results.get(NOW),
            "rules": {name: results[name] for name in [*BOOK, *OTHERS, RESERVES] if name in results}, "yesterdays_prices": summary(naive), "perfect_forecast": summary(right),
            "live": {"days": len(live), "without_orders": sum(day not in files for day in live.index), "total": round(float(live.sum())), **({} if paid is None else {"reserve": round(float(paid.loc[live.index, TRADED].sum()))})}}


READY_DAYS = 14


def ready_days(days: list[str], ready: dict) -> list[dict]:
    """The last days block by block: what the battery is kept ready for, and the pay in DKK for each block.

    Days from before its orders offered reserves show what the five in use would have left free.
    """
    capacity, files = read("capacity"), {file["day"]: file for file in order_files()}
    upcoming = [day for day in files if day > days[-1] and "reserves" in files[day]]
    found = []
    for day in [*days[-READY_DAYS:], *upcoming]:
        offered = files.get(day, {}).get("reserves")
        chosen = offered or ready.get(day)
        if chosen:
            pay = block_pay(capacity, day_times(day))
            known = capacity.reindex(day_times(day)[::4]).notna().all().all()
            found.append({"day": day, "live": bool(offered), "blocks": chosen, "pay": [round(float(pay[kind][i] * DKK)) if kind != "none" else 0 for i, kind in enumerate(chosen)] if known else None})
    return found


def board(daily: pd.DataFrame, gas: pd.Series, price: pd.Series, paid: pd.DataFrame | None = None, ready: dict | None = None) -> dict:
    daily, log = daily.copy(), changes()
    files = {file["day"] for file in order_files()}
    days = list(daily.index)
    marked, log = log, with_earlier_days(log)
    earlier = [day for day in days if day < FIRST_LIVE]
    # The same strategies with a naive forecast, and with one that is always right, on the same days.
    (shown, shown_pay), (naive, naive_pay), (right, right_pay) = replays(log, earlier, days, gas, price)
    if log != marked:
        daily.loc[earlier, TRADED] = shown
    result = {"unit": "DKK", "first": days[0], "last": days[-1], "live_from": FIRST_LIVE, **figures(daily, naive, right, files), "latest_orders": max(files, default=None)}
    if paid is not None:
        paid = paid.copy()
        paid.loc[earlier, TRADED] = shown_pay
        both = with_pay(daily, paid)
        result["with_reserves"] = {**figures(both, naive + naive_pay, right + right_pay, files, paid), "ready": ready_days(days, ready or {})}
    return result


def main() -> None:
    FOLDER.mkdir(parents=True, exist_ok=True)
    forecast, gas, price = forecasts(), gas_known(read("gas")["gas"]), read("prices")["DK1"]
    if "replay" in sys.argv:
        if order_files():
            raise SystemExit("Live orders follow from the replay, so it can no longer be changed.")
        write(REPLAY, replay(forecast, gas, price))
    place(clock(), forecast, gas)
    daily, paid, ready = whole_year(gas, price)
    result = board(daily, gas, price, paid, ready)
    write(BOARD, result)
    try:
        write(LAB, lab(day_range(FIRST_DAY, result["last"]), daily, forecast, gas, price, paid))
    except (KeyError, ValueError) as error:  # only a note in the lab, so the orders and accounts go on without it
        print(f"::warning::the lab's results up to now were not updated: {error!r}")
    print(json.dumps({k: v for k, v in result.items() if k not in ("book", "naive", "with_reserves")}))


if __name__ == "__main__":
    main()
