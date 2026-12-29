"""A battery that also gets paid for being ready to help Energinet keep the grid in balance.

Each day has six blocks of four hours. In a block the battery either only trades, or keeps some of its power free for one
of two reserves and trades with the rest:

* **fcr**, frequency reserve: it follows the frequency up and down, so it needs room both ways, and a quarter of extra
  power to get back to the middle.
* **mfrr**, manual reserve: it must be able to deliver for two hours when it is called.

There are two ways to do it. ``stand_ready`` takes any strategy's trades as they are and offers what they leave over.
``plan`` makes the choice together with the trades for the day ("Best plan plus reserves"). Both only use the forecast and
yesterday's reserve prices. It is assumed that every bid is accepted at the price that was set, and that the reserve is
never called.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .stages import DANISH
from .trading import BatteryConfig

RESERVE_MW = 10  # about a third of the frequency reserve western Denmark buys, so not more
FCR_EXTRA, FCR_HOURS, MFRR_HOURS = 1.25, 0.5, 2.0
KINDS = ("none", "fcr", "mfrr")
CLOSES = {"mfrr": 7.5, "fcr": 8.0}  # o'clock, Danish time, the day before delivery
BLOCKS = 6
STEP = 0.8  # MWh between the battery levels in the plan, finer for a battery with little power
NEVER = -1e18


def reserve_mw(battery: BatteryConfig) -> float:
    """How much is offered: RESERVE_MW, or two fifths of a battery smaller than the site's own."""
    return min(RESERVE_MW, 0.4 * battery.power_mw)


def blocks(times: pd.DatetimeIndex) -> np.ndarray:
    return times.tz_convert(DANISH).hour.to_numpy() // 4


def block_pay(prices: pd.DataFrame, times: pd.DatetimeIndex) -> dict[str, np.ndarray]:
    """EUR for keeping RESERVE_MW ready in each block of a day. Hours without a price pay nothing."""
    block, known = blocks(times), prices.reindex(times.floor("h"))
    return {kind: np.bincount(block, known[kind].fillna(0).to_numpy(float), BLOCKS) * RESERVE_MW / 4 for kind in KINDS[1:]}


def still_open(now: pd.Timestamp) -> tuple[str, ...]:
    """The reserves that can still be offered for tomorrow."""
    clock = now.tz_convert(DANISH)
    return tuple(kind for kind, closes in CLOSES.items() if clock.hour + clock.minute / 60 < closes)


def _limits(battery: BatteryConfig) -> dict[str, tuple[float, float, float, float]]:
    """The most it may buy and sell with, in MW, and the lowest and highest level it may have, in MWh."""
    ready = reserve_mw(battery)
    room, held = ready * FCR_HOURS, ready * FCR_EXTRA
    return {"none": (battery.power_mw, battery.power_mw, 0.0, battery.capacity_mwh),
            "fcr": (battery.power_mw - held, battery.power_mw - held, room / battery.discharge_efficiency, battery.capacity_mwh - room * battery.charge_efficiency),
            "mfrr": (battery.power_mw, battery.power_mw - ready, ready * MFRR_HOURS / battery.discharge_efficiency, battery.capacity_mwh)}


def reserve_prices(prices: pd.DataFrame, times: pd.DatetimeIndex, currency: float | np.ndarray = 1.0) -> pd.DataFrame:
    """For each quarter-hour what each reserve pays for a MW and hour, and what the same block paid the day before.

    ``prices`` is in EUR/MW for each hour, and ``currency`` what a euro is worth. Only the second is known when the offer
    is made. Hours without a price are empty.
    """
    times = pd.DatetimeIndex(times)
    before, now = prices.index.tz_convert(DANISH), times.tz_convert(DANISH)
    keys = pd.MultiIndex.from_arrays([(now.tz_localize(None).normalize() - pd.Timedelta(days=1)), now.hour // 4])
    found = {}
    for kind in KINDS[1:]:
        average = prices[kind].astype(float).groupby([before.tz_localize(None).normalize(), before.hour // 4]).mean()
        found[f"{kind}_pay"] = prices[kind].reindex(times.floor("h")).to_numpy(float) * currency
        found[f"{kind}_before"] = average.reindex(keys).to_numpy(float) * currency
    return pd.DataFrame(found, index=times)


RESERVE_COLUMNS = [f"{kind}_{which}" for kind in KINDS[1:] for which in ("pay", "before")]


def block_numbers(times: pd.DatetimeIndex) -> np.ndarray:
    """A number for each block of four hours, the same in all of its quarter-hours, and -1 where only a part of it is here."""
    local = pd.DatetimeIndex(times).tz_convert(DANISH)
    clock = local.hour.to_numpy() * 4 + local.minute.to_numpy() // 15
    number = np.cumsum(np.diff(local.normalize().asi8 // 10**6 + clock // 16, prepend=-1) != 0) - 1
    starts = np.flatnonzero(np.diff(number, prepend=-1))
    whole = (clock[starts] % 16 == 0) & (clock[np.append(starts[1:], len(clock)) - 1] % 16 == 15)
    return np.where(whole[number], number, -1)


def stand_ready(times: pd.DatetimeIndex, power: np.ndarray, level: np.ndarray, prices: pd.DataFrame, battery: BatteryConfig,
                offered: tuple[str, ...] = KINDS[1:], start: float | None = None) -> tuple[np.ndarray, np.ndarray]:
    """What each quarter-hour is kept ready for and what that pays, next to trades that stay exactly as they are.

    ``power`` is in MW (selling is positive), ``level`` the MWh left after each quarter-hour, ``start`` the MWh before the
    first, and ``prices`` a row of ``reserve_prices`` for each. A block of four hours is offered only if the trades leave
    enough power and energy free in all of it. If both reserves fit, the one that paid most the day before is chosen.
    """
    power, level = np.asarray(power, float), np.asarray(level, float)
    before = np.concatenate([[battery.initial_soc_mwh if start is None else start], level[:-1]])
    kind, pay, number = np.full(len(power), "none", object), np.zeros(len(power)), block_numbers(times)
    starts = np.flatnonzero(np.diff(number, prepend=-2))
    limits, ready = _limits(battery), reserve_mw(battery)
    known, paid = ({name: prices[f"{name}_{which}"].to_numpy(float) for name in offered} for which in ("before", "pay"))
    for first, last in zip(starts, np.append(starts[1:], len(power))):
        if number[first] < 0:
            continue
        inside = slice(first, last)
        lowest, highest = min(before[first], level[inside].min()), max(before[first], level[inside].max())
        most_bought, most_sold, best, promised = -power[inside].min(), power[inside].max(), "none", 0.0
        for name in offered:
            buy, sell, low, high = limits[name]
            fits = most_bought <= buy + 1e-6 and most_sold <= sell + 1e-6 and lowest >= low - 1e-6 and highest <= high + 1e-6
            if fits and known[name][first] > promised:  # never for an unknown price
                best, promised = name, known[name][first]
        if best != "none":
            kind[inside], pay[inside] = best, np.nan_to_num(paid[best][inside]) * ready / 4
    return kind, pay


def plan(price: np.ndarray, block: np.ndarray, pay: dict[str, np.ndarray], stored: float, battery: BatteryConfig) -> tuple[np.ndarray, list[str], float]:
    """The best day at these prices: MW for each quarter-hour (selling is positive), what each block is kept ready for,
    and MWh left. ``price`` is per MWh and ``pay`` per block, in the same money.

    The day ends with just enough energy to offer either reserve the next morning.
    """
    step = min(STEP, battery.power_mw / 4 * battery.charge_efficiency / 7)
    level = np.arange(stored % step, battery.capacity_mwh + 1e-9, step)
    limits, kinds = _limits(battery), [kind for kind in KINDS if kind == "none" or kind in pay]
    allowed = np.array([(level >= limits[kind][2] - 1e-9) & (level <= limits[kind][3] + 1e-9) for kind in kinds])
    start, end = round((stored - level[0]) / step), int(np.argmax(level >= limits["mfrr"][2] - 1e-9))
    moves = []  # levels up or down, what a quarter-hour of it earns apart from the price, MWh traded, and who may do it
    for size in range(1, len(level)):
        bought, sold = size * step / battery.charge_efficiency, size * step * battery.discharge_efficiency
        if min(bought, sold) > battery.power_mw / 4 + 1e-9:
            break
        for steps, energy, side in ((size, -bought, 0), (-size, sold, 1)):
            may = np.array([abs(energy) * 4 <= limits[kind][side] + 1e-9 for kind in kinds])
            if may.any():
                moves.append((steps, energy, abs(energy) * (battery.charge_fee_per_mwh, battery.discharge_fee_per_mwh)[side], may))
    value = np.full(len(level), NEVER)
    value[start] = 0.0
    path, picked = np.zeros((len(price), len(kinds), len(level)), int), {}
    for this in np.unique(block):
        inside = np.flatnonzero(block == this)
        best = np.where(allowed, value, NEVER)
        for quarter in inside:
            before, best, taken = best, best.copy(), path[quarter]
            for steps, energy, fee, may in moves:
                to, since = (slice(steps, None), slice(None, -steps)) if steps > 0 else (slice(None, steps), slice(-steps, None))
                offer = np.where(may[:, None], before[:, since] + energy * price[quarter] - fee, NEVER)
                better = offer > best[:, to]
                best[:, to][better] = offer[better]
                taken[:, to][better] = steps
            best[~allowed] = NEVER
        best = best + np.array([pay[kind][this] if kind in pay else 0.0 for kind in kinds])[:, None]
        picked[this] = best.argmax(axis=0)
        value = best.max(axis=0)
    while value[end] < NEVER / 2:  # only a few hours of the day are here, so it gets as far as it can
        end -= 1
        if end < 0:
            raise ValueError("The battery cannot end the day at the level it needs.")
    power, chosen, at = np.zeros(len(price)), ["none"] * BLOCKS, end
    traded = {steps: energy for steps, energy, _, _ in moves} | {0: 0.0}
    for this in np.unique(block)[::-1]:
        kind = picked[this][at]
        chosen[this] = kinds[kind]
        for quarter in np.flatnonzero(block == this)[::-1]:
            steps = path[quarter, kind, at]
            power[quarter] = traded[steps] * 4
            at -= steps
    return power, chosen, float(level[end])


def earned(chosen: list[str], pay: dict[str, np.ndarray]) -> float:
    """What the chosen blocks paid, in the same money as ``pay``."""
    return float(sum(pay[kind][block] for block, kind in enumerate(chosen) if kind != "none"))
