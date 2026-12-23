import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from intraday_power_quant.norway_weather import known_on_wednesday, series
from intraday_power_quant.reservoirs import against_earlier_years, forecasts, score

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def daily():
    """Daily weather in which wet and dry spells last."""
    days = pd.date_range("1994-12-01", periods=365 * 31, freq="D")
    random = np.random.default_rng(2)
    wet = pd.Series(random.normal(0, 1, len(days)), days).ewm(span=10).mean()
    return pd.DataFrame({"snow": 100 + random.normal(0, 5, len(days)), "water": 3 + wet, "warmth": random.normal(0, 3, len(days)), "runoff": 3 + wet.shift(1).fillna(0)}, days)


@pytest.fixture(scope="module")
def known(stored, daily):
    return known_on_wednesday(stored, daily)


@pytest.fixture(scope="module")
def stored(daily):
    """Thirty years of weeks with a season, and water that follows the weather of the week."""
    weeks = pd.date_range("1995-01-08", periods=52 * 30, freq="7D")
    random, total = np.random.default_rng(1), 0.0
    drift = []
    for noise, wet in zip(random.normal(0, 0.3, len(weeks)), (daily["water"].rolling(7).mean() - 3).reindex(weeks + pd.Timedelta(days=1))):
        total = 0.97 * total + 4 * wet + noise
        drift.append(total)
    return pd.Series(55 + 25 * np.sin(2 * np.pi * weeks.day_of_year / 365.25) + np.array(drift), weeks)


@pytest.mark.parametrize("ahead", [1, 6])
def test_a_forecast_does_not_change_when_later_weeks_arrive(stored, daily, known, ahead):
    early = stored[:-80]
    # Everything after the Wednesday when the last week came out is unknown.
    until = daily.loc[:early.index[-1] + pd.Timedelta(days=3)]
    whole, cut = forecasts(stored, ahead, known), forecasts(early, ahead, known_on_wednesday(early, until))
    pd.testing.assert_frame_equal(whole[["middle", "low", "high", "usual"]].loc[cut.index], cut[["middle", "low", "high", "usual"]], check_freq=False)
    assert cut["actual"].isna().sum() == ahead and cut["middle"].iloc[-1] == cut["middle"].iloc[-1]


def test_it_learns_from_the_weather_and_the_range_holds(stored, known):
    found = score(forecasts(stored, 1, known))
    assert found["middle"] < 0.9 * found["usual"] < found["same"] and 0.72 < found["inside"] < 0.88


def test_earlier_years_leave_out_the_week_itself(stored):
    changed = stored.copy()
    changed.iloc[-1] = 1000.0
    pd.testing.assert_frame_equal(against_earlier_years(stored), against_earlier_years(changed))


def test_snow_answers_are_dated_and_gaps_are_empty():
    found = series({"StartDate": "10.12.2026 06:00:00", "Data": [64.1, 65535], "NoDataValue": 65535})
    assert found.index[0] == pd.Timestamp("2026-12-10") and found.iloc[0] == 64.1 and np.isnan(found.iloc[1])


def test_a_missing_week_is_refused(stored, known):
    with pytest.raises(ValueError, match="gaps"):
        forecasts(stored.drop(stored.index[700]), 1, known.drop(stored.index[700]))


def test_published_data_is_complete():
    data = json.loads((ROOT / "public" / "data" / "reservoirs.json").read_text(encoding="utf-8"))
    water = data["water"]
    assert len(water["level"]) == 104 and None not in water["level"] and 0 < water["level"][-1] < water["capacity"]
    assert [row["weeks_ahead"] for row in data["scores"]] == list(range(1, 9)) and len(water["coming"]["usual"]) == len(data["ahead"]) == 8
    assert len(data["snow"]["level"]) == 104 and None not in data["snow"]["level"]
    assert all(row["middle"] < row["usual"] < row["same"] for row in data["scores"])
    assert all(row["low"] <= row["middle"] <= row["high"] for row in data["ahead"])
    assert sum(area["capacity"] for area in data["areas"]) == pytest.approx(water["capacity"], abs=0.5)
    assert sum(area["capacity"] * area["full"] for area in data["areas"]) == pytest.approx(water["level"][-1], abs=0.5)
