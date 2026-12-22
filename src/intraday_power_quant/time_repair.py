"""Put an hourly series back in time after repeated hours were lost from it.

ENTSO-E leaves out an hour whose value repeats the one before. Read as a plain list, everything after such a
gap lands one hour too early, and the error grows with every gap. A correctly timed series with a similar
daily shape shows where the gaps were: the lag between the two can only grow, and rarely does.
"""
from __future__ import annotations

import numpy as np


def _daily_shape(values: np.ndarray) -> np.ndarray:
    """Values against the average of the 25 hours around them, on a common scale."""
    known = np.isfinite(values)
    kernel = np.ones(25)
    total = np.convolve(np.where(known, values, 0.0), kernel, mode="same")
    count = np.convolve(known.astype(float), kernel, mode="same")
    shape = np.where(known, values - total / np.maximum(count, 1), np.nan)
    return shape / np.nanstd(shape)


def find_lags(series: np.ndarray, reference: np.ndarray, most: int = 24, gap_cost: float = 12.0) -> np.ndarray:
    """Hours each value of ``series`` must move later, never decreasing, with a cost for every added hour."""
    hours = len(series)
    target = _daily_shape(reference)
    source = _daily_shape(series)
    miss = np.zeros((hours, most + 1))
    for lag in range(most + 1):
        moved = np.full(hours, np.nan)
        moved[lag:] = source[: hours - lag]
        miss[:, lag] = np.where(np.isfinite(moved) & np.isfinite(target), np.minimum((moved - target) ** 2, 4.0), 1.0)
    total = miss[0] + gap_cost * np.arange(most + 1)
    stepped = np.zeros((hours, most + 1), dtype=bool)
    for hour in range(1, hours):
        from_below = np.r_[np.inf, total[:-1] + gap_cost]
        stepped[hour] = from_below < total
        total = np.minimum(total, from_below) + miss[hour]
    lags = np.zeros(hours, dtype=int)
    lags[-1] = int(total.argmin())
    for hour in range(hours - 1, 0, -1):
        lags[hour - 1] = lags[hour] - stepped[hour, lags[hour]]
    return lags


def move_later(series: np.ndarray, lags: np.ndarray) -> np.ndarray:
    """The series at its right hours; a lost hour gets the value before it, which is why it was left out."""
    return series[np.maximum(np.arange(len(series)) - lags, 0)]
