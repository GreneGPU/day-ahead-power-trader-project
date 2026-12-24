import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from intraday_power_quant.norway_weather import LEAST_WEEKS, PLACES, known_on_wednesday, rest_forecast, rest_measured, series, water_in, weights_in
from intraday_power_quant.reservoirs import against_earlier_years, forecasts, same_week, score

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
    assert found["without"] < 0.9 * found["usual"] < found["same"]
    whole = forecasts(stored, 1, known)
    scored = whole[whole.index.year >= 2018].dropna()
    assert 0.72 < ((scored["actual"] >= scored["low"]) & (scored["actual"] <= scored["high"])).mean() < 0.88
    assert not whole["has_weather"].any()


@pytest.fixture(scope="module")
def coming(stored, daily):
    """The weather of the days ahead, and forecasts of it for the last three years only."""
    turned_out = pd.DataFrame({"water_ahead": np.mean([daily["water"].reindex(stored.index + pd.Timedelta(days=day)).to_numpy() for day in range(4, 9)], axis=0)}, stored.index)
    turned_out["warmth_ahead"] = 0.0 + np.random.default_rng(3).normal(0, 1, len(stored))
    weather = turned_out + np.random.default_rng(4).normal(0, 0.05, turned_out.shape)
    weather[:-150] = np.nan
    return turned_out, weather


def test_weather_forecasts_help_and_weeks_without_one_are_unchanged(stored, known, coming):
    turned_out, weather = coming
    plain, better = forecasts(stored, 1, known), forecasts(stored, 1, known, turned_out, weather)
    assert better["has_weather"].sum() == 150
    pd.testing.assert_frame_equal(plain[:-150], better[:-150], check_freq=False)
    found = score(better, only_weather=True)
    assert found["middle"] < 0.9 * found["without"]


def test_a_weather_forecast_does_not_use_how_it_turned_out(stored, known, coming):
    turned_out, weather = coming
    changed = turned_out.copy()
    changed.iloc[-1] = np.nan
    last = forecasts(stored, 1, known, changed, weather).iloc[-1]
    assert last["middle"] == forecasts(stored, 1, known, turned_out, weather)["middle"].iloc[-1] and last["has_weather"]


def test_rain_counts_when_it_is_not_snow_and_melting_stops_with_the_snow():
    assert water_in(np.array([5.0, 5.0, 0.0]), np.array([-2.0, 2.0, 10.0]), np.array([100.0, 100.0, 8.0])).tolist() == [0.0, 11.0, 8.0]


def test_the_usual_error_of_weather_forecasts_is_corrected_from_finished_weeks_only():
    weeks, days = pd.date_range("2024-02-25", periods=40, freq="7D"), pd.date_range("2024-02-01", "2025-01-01")
    random = np.random.default_rng(5)
    size = range(len(PLACES))
    warmth = pd.DataFrame(np.repeat(random.uniform(2, 9, (len(days), 1)), len(PLACES), axis=1), days, size)
    places = {"rain": warmth * 0 + random.uniform(0, 9, (len(days), 1)), "warmth": warmth, "snow": warmth * 0}
    rows = [(week, day, place, places["rain"].loc[at, place] / 2, warmth.loc[at, place] - 3) for week in weeks for day in range(1, 6)
            for at in [week + pd.Timedelta(days=3 + day)] for place in size]
    issued = pd.DataFrame(rows, columns=["week_end", "day", "place", "rain", "warmth"])
    now = weeks[-1] + pd.Timedelta(days=3)
    turned_out = rest_measured(weeks, places, now)
    assert turned_out.iloc[-1].isna().all() and turned_out.iloc[:-1].notna().all(axis=None)
    found = rest_forecast(weeks, issued, places["snow"], turned_out)
    assert found["warmth_ahead"].first_valid_index() == weeks[LEAST_WEEKS]
    assert found["warmth_ahead"].iloc[-1] == pytest.approx(warmth.loc[weeks[-1] + pd.Timedelta(days=4):weeks[-1] + pd.Timedelta(days=8), 0].mean())


def test_earlier_years_leave_out_the_week_itself(stored):
    changed = stored.copy()
    changed.iloc[-1] = 1000.0
    pd.testing.assert_frame_equal(against_earlier_years(stored), against_earlier_years(changed))


def test_snow_answers_are_dated_and_gaps_are_empty():
    found = series({"StartDate": "10.12.2026 06:00:00", "Data": [64.1, 65535], "NoDataValue": 65535})
    assert found.index[0] == pd.Timestamp("2026-12-10") and found.iloc[0] == 64.1 and np.isnan(found.iloc[1])


def test_the_same_week_of_every_year_agrees_with_the_range(stored):
    years, earlier = same_week(stored), against_earlier_years(stored).iloc[-1]
    assert len(years) == 21 and years["year"].is_unique and years["level"].iloc[-1] == stored.iloc[-1]
    assert years["level"][:-1].min() == earlier["low"] and years["level"][:-1].max() == earlier["high"]


def test_a_missing_week_is_refused(stored, known):
    with pytest.raises(ValueError, match="gaps"):
        forecasts(stored.drop(stored.index[700]), 1, known.drop(stored.index[700]))


def test_published_data_is_complete():
    data = json.loads((ROOT / "public" / "data" / "reservoirs.json").read_text(encoding="utf-8"))
    water = data["water"]
    assert len(water["level"]) == 104 and None not in water["level"] and 0 < water["level"][-1] < water["capacity"]
    assert [row["weeks_ahead"] for row in data["scores"]] == list(range(1, 9)) and len(water["coming"]["usual"]) == len(data["ahead"]) == 8
    for name in ("water", "snow", "gas"):
        part = data[name]
        assert part["years"]["level"][-1] == part["level"][-1] and min(part["years"]["level"][:-1]) == part["low"][-1]
    assert len(data["snow"]["level"]) == 104 and None not in data["snow"]["level"]
    assert all(row["middle"] < row["usual"] < row["same"] for row in data["scores"])
    assert all(row["without"] < row["usual"] for row in data["longer"])
    assert all(row["low"] <= row["middle"] <= row["high"] for row in data["ahead"])
    assert sum(area["capacity"] for area in data["areas"]) == pytest.approx(water["capacity"], abs=0.5)
    assert sum(area["capacity"] * area["full"] for area in data["areas"]) == pytest.approx(water["level"][-1], abs=0.5)


def test_the_rain_of_each_area_is_published_and_weights_stay_in_the_area():
    for area in range(1, 6):
        weights = weights_in(area)
        assert weights.sum() == pytest.approx(1) and {place[0] for place, weight in zip(PLACES, weights) if weight} == {area}
    data = json.loads((ROOT / "public" / "data" / "reservoirs.json").read_text(encoding="utf-8"))
    assert data["rain_until"] == data["ahead"][1]["week_end"]
    for area in data["areas"]:
        if rain := area["rain"]:
            assert 0 <= rain["as_rain"] <= rain["rain"] and rain["low"] <= rain["middle"] <= rain["high"] <= area["capacity"]
            assert rain["miss"] < rain["miss_usual"] and rain["dry"] <= rain["middle"] + 0.02
