"""Demand that lost its repeated hours is put back at the right time."""
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from intraday_power_quant.time_repair import find_lags, move_later  # noqa: E402

HOURS = 24 * 90


def demand(seed: int = 3) -> tuple[np.ndarray, np.ndarray]:
    """Demand with a daily and weekly shape, and a reference that follows it on another scale, with noise."""
    rng = np.random.default_rng(seed)
    hour = np.arange(HOURS)
    shape = np.sin((hour % 24 - 7) / 24 * 2 * np.pi) + 0.4 * np.sin((hour % 24) / 12 * 2 * np.pi)
    series = 2500 + 400 * shape * np.where(hour // 24 % 7 < 5, 1, 0.6) + rng.normal(0, 30, HOURS)
    return series, 1.8 * series + 700 + rng.normal(0, 120, HOURS)


def lose(series: np.ndarray, hours: list[int]) -> tuple[np.ndarray, np.ndarray]:
    """The series as read when those hours repeat the one before and are left out, and the true lag."""
    whole = series.copy()
    for hour in hours:
        whole[hour] = whole[hour - 1]
    rest = np.delete(whole, hours)
    return whole, np.r_[rest, np.full(len(hours), series.mean())]


def test_lost_hours_are_found_and_put_back():
    series, reference = demand()
    lost = [300, 620, 1000, 1010, 1700]
    whole, broken = lose(series, lost)
    lags = find_lags(broken, reference)
    assert lags[0] == 0 and lags[-1] == len(lost)
    assert set(np.unique(np.diff(lags))) <= {0, 1}
    fixed = move_later(broken, lags)
    assert np.abs(fixed - whole).mean() < 0.1 * np.abs(broken - whole).mean()


def test_a_correctly_timed_series_is_left_alone():
    series, reference = demand(seed=8)
    lags = find_lags(series, reference)
    assert not lags.any()
    assert np.array_equal(move_later(series, lags), series)


def test_missing_reference_hours_do_not_move_anything():
    series, reference = demand(seed=5)
    reference[500:560] = np.nan
    assert not find_lags(series, reference).any()
