"""Paper trading of the lab's rules: a battery that trades in the day-ahead auction.

The orders for a day follow from the forecast made that morning and from what is in the battery, so they can be written
down before the auction closes at 12:00. They take any price: the battery buys and sells what it ordered at whatever the
auction sets, and is assumed to be too small to move the price.

Every rule is followed on a battery of its own, and so are the first five together. One more battery is the one that
really trades. It does what the strategy in use says, and keeps the energy it holds when the strategy is changed. The
five that trade together can be swapped one by one: ``rules`` below is the five in use, and the log says from which day.
"""
from __future__ import annotations

from dataclasses import replace
from datetime import date, timedelta

import numpy as np
import pandas as pd

from .custom_strategy import prepare_custom_signals, run_custom_strategy, size_multipliers
from .lab_presets import load_presets, preset_request
from .prop_trading import PropConfig
from .reserves import BLOCKS, KINDS, RESERVE_COLUMNS, block_pay, earned, plan, reserve_prices, stand_ready
from .stages import DANISH
from .trading import BatteryConfig, _simulate_battery_dispatch

BOOK = ["Cheapest 20% / priciest 20%", "Forecast momentum", "Night long, evening short", "Daily z-score reversion", "Power vs gas"]
TOGETHER = "All five"
OTHERS = [preset["name"] for preset in load_presets() if preset["name"] not in BOOK]
RESERVES = "Best plan plus reserves"  # paid for keeping power ready as well, so it is not one of the lab's rules and has the battery to itself
STRATEGIES = [TOGETHER, *BOOK, *OTHERS, RESERVES]  # what the trading battery can be told to follow
LAB_DEMAND = 0.914  # the demand forecast the lab's limits were set on, against Energinet's settled consumption at the same hours
TRADED = "Traded"
NOW = "Five now"  # the five in use since the last swap, next to TOGETHER, which stays the first five so that old days compare
EFFICIENCY = 0.85  # of a full round trip
FIRST_EFFICIENCY = 0.90  # what live orders were made with before their files said so
BATTERY = BatteryConfig(charge_efficiency=EFFICIENCY**0.5, discharge_efficiency=EFFICIENCY**0.5, capacity_mwh=100, power_mw=25, charge_fee_per_mwh=115.41, discharge_fee_per_mwh=10.71)  # the lab's own settings
DKK = 7.46  # kroner for a euro; the krone is pegged and stays within a fraction of a percent of this
GAS_DAYS = 3  # the newest gas price known in the morning is for the day before yesterday, three days before delivery
AUCTION_CLOSES = 12  # o'clock, Danish time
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


def expected_demand(settled: pd.Series, hours: pd.DatetimeIndex) -> pd.Series:
    """MW, for the rule that needs demand: the same hour three and four weeks earlier, on the level of the lab's forecast.

    Settled consumption comes 9 to 15 days late, so newer weeks are not known in the morning.
    """
    return pd.concat([settled.shift(168 * weeks, freq="h").reindex(hours) for weeks in (3, 4)], axis=1).mean(axis=1) * LAB_DEMAND


def _frame(times: pd.DatetimeIndex, price: np.ndarray, gas, inputs: pd.DataFrame | None = None) -> pd.DataFrame:
    """What the rules may see: the forecast in DKK, never a real price. ``inputs`` holds wind, sun and demand by the hour.

    The daily model has no separate hourly forecast. Its quarter-hours average to one, so that is the hourly baseline.
    """
    hourly = pd.Series(price).groupby(times.floor("h")).transform("mean").to_numpy()
    frame = pd.DataFrame({"HourUTC": times, "Prediction_DKK": price, "Transfer_Residual_Prediction_DKK": price, "Hourly_Baseline_DKK": hourly, "Actual_Price_DKK": 0.0, "gas_price_lag_96": gas})
    if inputs is not None:
        known = inputs.reindex(times.floor("h"))
        for name, column in {"wind": "Wind_Total_DayAhead_MW", "sun": "Solar_DayAhead_MW", "demand": "load_fc"}.items():
            frame[column] = known[name].to_numpy(float)
    return frame


def _can_follow(preset: dict, frame: pd.DataFrame) -> bool:
    needs = {"wind": "Wind_Total_DayAhead_MW", "solar": "Solar_DayAhead_MW", "demand": "load_fc"}
    return all(column in frame and frame[column].notna().all() for name, column in needs.items() if name in preset.get("formula", ""))


def _wishes(name: str, frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray | None]:
    """Charge, discharge or hold for each quarter-hour, and the MW wanted if the rule has several sizes.

    A battery cannot trade more than its power, so its largest size is full power and the usual size a half or a third.
    """
    preset = next(p for p in load_presets() if p["name"] == name)
    if not _can_follow(preset, frame):
        raise ValueError(f"Wind, sun or demand is missing for {name}.")
    signals = prepare_custom_signals(frame, preset_request(preset, "battery"))
    power = size_multipliers(signals["Custom_Signal"], preset_request(preset, "prop")).to_numpy() * BATTERY.power_mw / preset["maxSize"] if preset.get("sizing") else None
    return signals["Requested_Action"].to_numpy(), power


def _share(powers: list[np.ndarray], stored: float, times: pd.DatetimeIndex, efficiency: float) -> tuple[np.ndarray, float]:
    """One battery that does the average of what the rules do on their own."""
    net = sum(powers) / len(powers)
    return _run(np.where(net < 0, "charge", np.where(net > 0, "discharge", "hold")), stored, times, np.abs(net), efficiency)


def orders(day: str, forecast: pd.Series, gas: float, stored: dict[str, float], efficiency: float = EFFICIENCY, rules: list[str] = BOOK, inputs: pd.DataFrame | None = None) -> tuple[dict[str, np.ndarray], dict[str, float]]:
    """MW for every quarter-hour of the day, for each rule alone and for the first five sharing one battery.

    Rules in use that are not among the first five are added. Their own battery is empty on the day they join.

    ``forecast`` is in EUR/MWh. It must cover the day; the hour before midnight is used if it is there.
    """
    times = day_times(day)
    before = pd.date_range(times[0] - pd.Timedelta(hours=1), periods=4, freq="15min")
    price = forecast.reindex(before.append(times)).to_numpy(float) * DKK
    if not np.isfinite(price[4:]).all() or not np.isfinite(gas):
        raise ValueError(f"The forecast or the gas price for {day} is not complete.")
    frame = _frame(before.append(times), price, gas)
    found, left = {}, {}
    for name in BOOK:
        wishes = _wishes(name, frame)[0][4:]
        found[name], left[name] = _run(wishes, stored[name], times, efficiency=efficiency)
    found[TOGETHER], left[TOGETHER] = _share([found[name] for name in BOOK], stored[TOGETHER], times, efficiency)
    for name in rules:
        if name not in BOOK:
            found[name], left[name] = follow(name, stored.get(name, 0.0), day, forecast, gas, stored, efficiency, inputs)
    return found, left


def follow(strategy: str, battery: float, day: str, forecast: pd.Series, gas: float, stored: dict[str, float], efficiency: float = EFFICIENCY, inputs: pd.DataFrame | None = None, rules: list[str] = BOOK) -> tuple[np.ndarray, float]:
    """MW for the battery that trades, which holds ``battery`` MWh when the day begins, and what is left in it."""
    if strategy in OTHERS:
        times = day_times(day)
        price = forecast.reindex(times).to_numpy(float) * DKK
        if not np.isfinite(price).all() or not np.isfinite(gas):
            raise ValueError(f"The forecast or the gas price for {day} is not complete.")
        wishes, power = _wishes(strategy, _frame(times, price, gas, inputs))
        return _run(wishes, battery, times, power, efficiency)
    if strategy == TOGETHER and rules != BOOK:
        done = orders(day, forecast, gas, stored, efficiency, rules, inputs)[0]
        return _share([done[name] for name in rules], battery, day_times(day), efficiency)
    done, left = orders(day, forecast, gas, {**stored, strategy: battery}, efficiency)
    return done[strategy], left[strategy]


def with_reserves(day: str, forecast: pd.Series, capacity: pd.DataFrame, battery: float, efficiency: float = EFFICIENCY, offered: tuple[str, ...] = ("fcr", "mfrr")) -> tuple[np.ndarray, list[str], float]:
    """MW for the day, what each four-hour block is kept ready for, and what is left in the battery.

    ``capacity`` holds the reserve prices in EUR/MW for each hour. Only those of the day before are used, as they are known in the morning.
    """
    times = day_times(day)
    price = forecast.reindex(times).to_numpy(float) * DKK
    if not np.isfinite(price).all():
        raise ValueError(f"The forecast for {day} is not complete.")
    before = day_times((date.fromisoformat(day) - timedelta(days=1)).isoformat())
    pay = {kind: blocks * DKK for kind, blocks in block_pay(capacity, before).items() if kind in offered}
    return plan(price, times.tz_convert(DANISH).hour.to_numpy() // 4, pay, battery, replace(BATTERY, charge_efficiency=efficiency**0.5, discharge_efficiency=efficiency**0.5))


def offers(days: list[str], capacity: pd.DataFrame) -> pd.DataFrame:
    """The reserve prices in DKK/MW for every quarter-hour of the days, next to those of the day before."""
    times = day_times(days[0]).append([day_times(day) for day in days[1:]])
    return reserve_prices(capacity, times, DKK)[RESERVE_COLUMNS]


def spare(day: str, power: np.ndarray, battery: float, prices: pd.DataFrame, efficiency: float = EFFICIENCY, offered: tuple[str, ...] = KINDS[1:]) -> tuple[list[str], float]:
    """What each four-hour block can be kept ready for next to a day's orders, which stay as they are, and the pay in DKK.

    ``battery`` is the MWh it holds when the day begins, and ``prices`` comes from ``offers``.
    """
    times, power = day_times(day), np.asarray(power, float)
    level = battery + np.cumsum(np.where(power < 0, -power * efficiency**0.5, -power / efficiency**0.5)) / 4
    config = replace(BATTERY, charge_efficiency=efficiency**0.5, discharge_efficiency=efficiency**0.5)
    kind, pay = stand_ready(times, power, level, prices.reindex(times), config, offered, start=battery)
    chosen = ["none"] * BLOCKS
    for block, name in zip(times.tz_convert(DANISH).hour // 4, kind):
        chosen[block] = str(name)
    return chosen, float(pay.sum())


def reserve_pay(day: str, chosen: list[str], capacity: pd.DataFrame) -> float:
    """DKK for the reserves kept ready on a day, at the prices that were set for it."""
    return earned(chosen, block_pay(capacity, day_times(day))) * DKK


def reserve_results(days: list[str], forecast: pd.Series, capacity: pd.DataFrame, price: pd.Series, paid: dict | None = None) -> pd.Series:
    """DKK for each day of following RESERVES on a battery of its own that begins empty. ``paid`` gets the part that is reserve pay."""
    battery, found = 0.0, {}
    for day in days:
        power, chosen, battery = with_reserves(day, forecast, capacity, battery)
        extra = reserve_pay(day, chosen, capacity)
        found[day] = profit(power, price.reindex(day_times(day)).to_numpy(float)) + extra
        if paid is not None:
            paid.setdefault(day, {})[RESERVES] = extra
    return pd.Series(found)


def strategy_on(day: str, changes: list[dict]) -> str:
    """The strategy in use on a day. The last change that has begun by then counts; before the first one it is the first."""
    begun = [change for change in changes if change["first_day"] <= day] or changes[:1]
    strategy = begun[-1]["strategy"]
    if strategy not in STRATEGIES:
        raise ValueError(f"There is no strategy called {strategy}.")
    return strategy


def rules_on(day: str, changes: list[dict]) -> list[str]:
    """The five that trade together on a day: those of the last change by then that names them."""
    return next((change["rules"] for change in reversed(changes) if change["first_day"] <= day and "rules" in change), BOOK)


def reserves_on(day: str, changes: list[dict]) -> bool:
    """Whether the battery offers what its trades leave free as a reserve on a day, whatever strategy it follows."""
    return next((change["reserves"] for change in reversed(changes) if change["first_day"] <= day and "reserves" in change), False)


def change_strategy(changes: list[dict], strategy: str, note: str, now: pd.Timestamp, last_orders: str, out: str = "", into: str = "") -> list[dict]:
    """The log with one more change, which begins on the first day that has no orders yet and can still get them.

    With ``out`` and ``into`` one of the five that trade together is swapped for another rule.
    """
    if strategy not in STRATEGIES:
        raise ValueError(f"There is no strategy called {strategy}. Choose one of: {', '.join(STRATEGIES)}.")
    swap = {}
    if out or into:
        five = rules_on("9999", changes)
        if strategy != TOGETHER:
            raise ValueError(f"Rules can only be swapped with the strategy {TOGETHER}.")
        if out not in five:
            raise ValueError(f"{out or 'No rule'} cannot be taken out. The five are: {', '.join(five)}.")
        if into in five or into not in [*BOOK, *OTHERS]:
            raise ValueError(f"{into or 'No rule'} cannot be put in.")
        swap = {"rules": [into if name == out else name for name in five]}
    elif strategy == changes[-1]["strategy"]:
        raise ValueError(f"{strategy} is already the strategy in use, or the next one.")
    now = now.tz_convert(DANISH)
    first = max(now.date() + timedelta(days=1 if now.hour < AUCTION_CLOSES else 2), date.fromisoformat(last_orders) + timedelta(days=1))
    return [*changes, {"made": now.tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%SZ"), "first_day": first.isoformat(), "strategy": strategy, **swap, "note": " ".join(note.split())[:200]}]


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


def trade(days: list[str], forecast: pd.Series, gas: pd.Series, price: pd.Series, stored: dict[str, float] | None = None, changes: list[dict] | None = None, inputs: pd.DataFrame | None = None, capacity: pd.DataFrame | None = None, paid: dict | None = None, ready: dict | None = None) -> tuple[pd.DataFrame, dict[str, float]]:
    """Profit in DKK per day and rule, one day after the other. ``gas`` is by delivery day, see ``gas_known``.

    With ``changes`` there is one more column, for the battery that trades and follows the strategy in use on each day.
    ``capacity`` is needed on days when that is RESERVES.

    ``paid`` gets what each battery could earn on top by standing ready with what its trades leave free, by day and rule,
    and ``ready`` what the trading battery is kept ready for in each block. For RESERVES that pay is already in the profit.
    """
    prices = offers(days, capacity) if paid is not None else None
    left, rows = dict(stored or EMPTY), {}
    battery = left[TOGETHER]
    for day in days:
        before = left
        rules = rules_on(day, changes or [])
        done, left = orders(day, forecast, float(gas[day]), before, rules=rules, inputs=inputs)
        extra, held = 0.0, battery
        strategy = strategy_on(day, changes) if changes else None
        if changes:
            if strategy == RESERVES:
                if capacity is None:
                    raise ValueError("The reserve prices are missing.")
                done[TRADED], chosen, battery = with_reserves(day, forecast, capacity, battery)
                extra = reserve_pay(day, chosen, capacity)
            elif strategy == TOGETHER and rules != BOOK:
                done[TRADED], battery = _share([done[name] for name in rules], battery, day_times(day), EFFICIENCY)
            elif battery == before.get(strategy):  # it is in the same state as the rule on its own, so it does the same
                done[TRADED], battery = done[strategy], left[strategy]
            else:
                done[TRADED], battery = follow(strategy, battery, day, forecast, float(gas[day]), before, inputs=inputs)
        real = price.reindex(day_times(day)).to_numpy(float)
        rows[day] = {name: profit(power, real) for name, power in done.items() if name in EMPTY or name == TRADED}
        if changes:
            rows[day][TRADED] += extra
        if paid is not None:
            found = {name: spare(day, done[name], held if name == TRADED else before.get(name, 0.0), prices) for name in rows[day] if name != TRADED or strategy != RESERVES}
            if strategy == RESERVES:
                found[TRADED] = chosen, extra
            paid[day] = {name: pay for name, (_, pay) in found.items()}
            if ready is not None and changes:
                ready[day] = found[TRADED][0]
    return pd.DataFrame.from_dict(rows, orient="index"), left


def lab_results(days: list[str], forecast: pd.Series, gas: pd.Series, price: pd.Series, inputs: pd.DataFrame | None = None, imbalance: pd.Series | None = None, capacity: pd.DataFrame | None = None) -> dict[str, pd.DataFrame]:
    """DKK per day for the lab's ready-made rules on the daily model's forecasts, with the lab's own settings.

    ``battery`` owns a battery. ``prop`` is the lab's trader, and needs ``imbalance``, the price that closes what is open
    at the end of a day; it stops at the first day without one. Rules that need wind, sun or demand are
    left out where ``inputs`` lacks them. Days without a forecast earn nothing.

    With ``capacity`` there is also ``paid``: what each battery could earn on top by standing ready with what it leaves free.
    """
    times = day_times(days[0]).append([day_times(day) for day in days[1:]])
    before = pd.date_range(times[0] - pd.Timedelta(hours=1), periods=4, freq="15min")
    every = before.append(times)
    local = every.tz_convert(DANISH).strftime("%Y-%m-%d")
    guess = forecast.reindex(every).to_numpy(float) * DKK
    frame = _frame(every, guess, gas.reindex(local).to_numpy(float), inputs)
    frame["Actual_Price_DKK"] = price.reindex(every).to_numpy(float) * DKK
    complete = pd.Series(np.isfinite(guess)).groupby(local).transform("all").to_numpy()
    use = complete & (every >= times[0])
    covered = {"battery": days, "prop": []}
    if imbalance is not None:
        closing = pd.Series(imbalance.reindex(every).to_numpy(float) * DKK, local)
        frame["Imbalance_Price_DKK"] = closing.to_numpy()
        closing = closing[~closing.index.duplicated(keep="last")]  # the last quarter-hour of each day
        covered["prop"] = [day for day in days if closing[:day].iloc[1:].notna().all()]
    found, paid = {"battery": {}, "prop": {}}, {}
    for setup, results in found.items():
        rows = use & np.isin(local, covered[setup])
        if not rows.any():
            continue
        for preset in load_presets():
            if not _can_follow(preset, frame[rows]):
                continue
            request = preset_request(preset, setup)
            signals = prepare_custom_signals(frame, request)
            if setup == "battery" and preset.get("sizing"):
                signals["Requested_Power_MW"] = size_multipliers(signals["Custom_Signal"], preset_request(preset, "prop")) * BATTERY.power_mw / preset["maxSize"]
            signals = signals[rows].reset_index(drop=True)
            done = run_custom_strategy(signals, request, battery=BATTERY, prop=PropConfig())[0]
            results[preset["name"]] = done["Cashflow"].groupby(local[rows]).sum().reindex(covered[setup], fill_value=0.0)
            if setup == "battery" and capacity is not None:
                pay = stand_ready(every[rows], done["Dispatch_MW"], done["State_Of_Charge_MWh"], reserve_prices(capacity, every[rows], DKK), BATTERY)[1]
                paid[preset["name"]] = pd.Series(pay).groupby(local[rows]).sum().reindex(days, fill_value=0.0)
    if capacity is not None:
        found["paid"] = paid
    return {setup: pd.DataFrame(results) for setup, results in found.items()}


def summary(daily: pd.Series) -> dict:
    total = daily.cumsum()
    return {"total": round(float(daily.sum())), "per_day": round(float(daily.mean())), "losing_days": int((daily < 0).sum()), "worst_day": round(float(daily.min())),
            "largest_drop": round(float((total.cummax().clip(lower=0) - total).max()))}
