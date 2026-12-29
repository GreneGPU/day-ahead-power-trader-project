"""Best plan plus reserves: a battery that also gets paid for being ready to help Energinet keep the grid in balance.

Each day has six blocks of four hours. In a block the battery either only trades, or keeps some of its power free for one
of two reserves and trades with the rest:

* **fcr**, frequency reserve: it follows the frequency up and down, so it needs room both ways, and a quarter of extra
  power to get back to the middle.
* **mfrr**, manual reserve: it must be able to deliver for two hours when it is called.

The choice is made together with the plan for the day, from the forecast and yesterday's reserve prices. It is assumed
that every bid is accepted at the price that was set, and that the reserve is never called.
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
STEP = 0.8  # MWh between the battery levels in the plan
NEVER = -1e18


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
    room, held = RESERVE_MW * FCR_HOURS, RESERVE_MW * FCR_EXTRA
    return {"none": (battery.power_mw, battery.power_mw, 0.0, battery.capacity_mwh),
            "fcr": (battery.power_mw - held, battery.power_mw - held, room / battery.discharge_efficiency, battery.capacity_mwh - room * battery.charge_efficiency),
            "mfrr": (battery.power_mw, battery.power_mw - RESERVE_MW, RESERVE_MW * MFRR_HOURS / battery.discharge_efficiency, battery.capacity_mwh)}


def plan(price: np.ndarray, block: np.ndarray, pay: dict[str, np.ndarray], stored: float, battery: BatteryConfig) -> tuple[np.ndarray, list[str], float]:
    """The best day at these prices: MW for each quarter-hour (selling is positive), what each block is kept ready for,
    and MWh left. ``price`` is per MWh and ``pay`` per block, in the same money.

    The day ends with just enough energy to offer either reserve the next morning.
    """
    level = np.arange(stored % STEP, battery.capacity_mwh + 1e-9, STEP)
    limits, kinds = _limits(battery), [kind for kind in KINDS if kind == "none" or kind in pay]
    allowed = np.array([(level >= limits[kind][2] - 1e-9) & (level <= limits[kind][3] + 1e-9) for kind in kinds])
    start, end = round((stored - level[0]) / STEP), int(np.argmax(level >= limits["mfrr"][2] - 1e-9))
    moves = []  # levels up or down, what a quarter-hour of it earns apart from the price, MWh traded, and who may do it
    for size in range(1, len(level)):
        bought, sold = size * STEP / battery.charge_efficiency, size * STEP * battery.discharge_efficiency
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
    if value[end] < NEVER / 2:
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
