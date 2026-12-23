import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from intraday_power_quant.reservoirs import against_earlier_years, forecasts, score

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def stored():
    """Thirty years of weeks with a season, and surprises that last from one week to the next."""
    weeks = pd.date_range("1995-01-08", periods=52 * 30, freq="7D")
    random, surprise, total = np.random.default_rng(1), 0.0, 0.0
    drift = []
    for noise in random.normal(0, 1, len(weeks)):
        surprise = 0.6 * surprise + noise
        total = 0.97 * total + surprise
        drift.append(total)
    return pd.Series(55 + 25 * np.sin(2 * np.pi * weeks.day_of_year / 365.25) + np.array(drift), weeks)


@pytest.mark.parametrize("ahead", [1, 6])
def test_a_forecast_does_not_change_when_later_weeks_arrive(stored, ahead):
    whole, cut = forecasts(stored, ahead), forecasts(stored[:-80], ahead)
    pd.testing.assert_frame_equal(whole[["middle", "low", "high", "usual"]].loc[cut.index], cut[["middle", "low", "high", "usual"]], check_freq=False)
    assert cut["actual"].isna().sum() == ahead and cut["middle"].iloc[-1] == cut["middle"].iloc[-1]


def test_it_learns_that_surprises_last_and_the_range_holds(stored):
    found = score(forecasts(stored, 1))
    assert found["middle"] < found["usual"] < found["same"] and 0.72 < found["inside"] < 0.88


def test_earlier_years_leave_out_the_week_itself(stored):
    changed = stored.copy()
    changed.iloc[-1] = 1000.0
    pd.testing.assert_frame_equal(against_earlier_years(stored), against_earlier_years(changed))


def test_a_missing_week_is_refused(stored):
    with pytest.raises(ValueError, match="gaps"):
        forecasts(stored.drop(stored.index[700]), 1)


def test_published_data_is_complete():
    data = json.loads((ROOT / "public" / "data" / "reservoirs.json").read_text(encoding="utf-8"))
    water = data["water"]
    assert len(water["level"]) == 104 and None not in water["level"] and 0 < water["level"][-1] < water["capacity"]
    assert [row["weeks_ahead"] for row in data["scores"]] == list(range(1, 9)) and len(water["coming"]["usual"]) == len(data["ahead"]) == 8
    assert all(row["low"] <= row["middle"] <= row["high"] for row in data["ahead"])
    assert sum(area["capacity"] for area in data["areas"]) == pytest.approx(water["capacity"], abs=0.5)
    assert sum(area["capacity"] * area["full"] for area in data["areas"]) == pytest.approx(water["level"][-1], abs=0.5)
