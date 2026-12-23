"""The stage models may only use what was public before the auction."""
import numpy as np
import pandas as pd
import pytest

from intraday_power_quant import stages

INDEX = pd.date_range("2024-01-01", periods=24 * 60, freq="h", tz="UTC")


def _hourly() -> pd.DataFrame:
    """Every column holds the number of the hour it was measured in, so a later hour is easy to spot."""
    clock = np.arange(len(INDEX), dtype=float)
    frame = pd.DataFrame({"HourUTC": INDEX.astype(str), "price_DK1": clock}, INDEX)
    for name in stages.LATE:
        frame[name] = clock
    for name in [*stages.MEASURED, "gas_price"]:
        for back in (24, 48):
            frame[f"{name}_lag_{back}"] = clock - back
    for name in [*stages.MEASURED_ONCE, *stages.GAS]:
        frame[name] = clock - 24
    return frame


def test_no_measured_value_is_newer_than_the_auction():
    known = stages.known_before_auction(_hourly()).iloc[24 * 3:]
    assert not set(stages.LATE) & set(known) and "price_DK1" not in known
    local = known.index.tz_convert(stages.DANISH)
    # Hours from the start of the day before to 11:00 on that day, counted on the same clock as the values.
    cutoff = np.arange(24 * 3, len(INDEX)) - local.hour - 24 + stages.LAST_KNOWN_HOUR
    newest = known[[c for c in known if not c.startswith("gas")]].max(axis=1)
    assert (newest < cutoff).all()
    assert (known["wind_total_MWh_lag_24"][local.hour == 5] == np.flatnonzero(INDEX.tz_convert(stages.DANISH).hour == 5)[3:] - 24).all()


def test_past_values_are_at_least_two_days_old():
    actual = pd.Series(np.arange(len(INDEX), dtype=float), INDEX)
    past = stages.past_values(actual, INDEX)
    assert past["back_2"].iloc[100] == 52 and past["back_7"].iloc[200] == 32
    assert past.max(axis=1).iloc[-1] == len(INDEX) - 1 - 48


def test_walk_forward_never_learns_from_the_period_it_forecasts():
    seen = []

    class Spy:
        def fit(self, inputs, target):
            seen.append(inputs.index.max())
            return self

        def predict(self, inputs):
            return np.full(len(inputs), float(len(seen)))

    frame, target = pd.DataFrame({"x": 1.0}, INDEX), pd.Series(1.0, INDEX)
    starts = [INDEX[24 * 20], INDEX[24 * 40]]
    found = stages.walk_forward(frame, target, starts, Spy)
    assert all(newest < start - pd.Timedelta(days=2) for newest, start in zip(seen, starts))
    assert found[: 24 * 20].isna().all() and found.iloc[24 * 30] == 1 and found.iloc[-1] == 2


@pytest.fixture
def levels():
    weeks = pd.date_range("1995-01-01", "2024-12-29", freq="W")
    share = 0.6 + 0.2 * np.sin(2 * np.pi * weeks.dayofyear / 365.25) + np.random.default_rng(0).normal(0, 0.01, len(weeks))
    return pd.DataFrame({"stored_twh": share * 87, "share_full": share}, weeks)


def test_a_reservoir_level_is_used_only_after_it_is_published(levels):
    index = pd.date_range("2024-06-01", "2024-06-30", freq="h", tz="UTC")
    known = stages.reservoir_known(levels, index)
    sunday = pd.Timestamp("2024-06-09")
    new = levels.loc[sunday, "share_full"]
    first = known.index[known["reservoir_full"] == new][0].tz_convert(stages.DANISH)
    assert first == pd.Timestamp("2024-06-14", tz=stages.DANISH)  # the Friday after, whose auction is on Thursday


def test_the_reservoir_forecast_does_not_look_ahead(levels):
    whole = stages.reservoir_forecast(levels)
    shorter = stages.reservoir_forecast(levels[:"2015-06-28"])
    pd.testing.assert_series_equal(whole["model"][: "2015-06-28"], shorter["model"])


def test_gas_in_store_is_two_days_old_and_compared_with_earlier_years():
    days = pd.date_range("2016-01-01", "2024-12-31")
    gas = pd.Series(days.year.to_numpy(float), days)
    index = pd.date_range("2024-06-10", periods=48, freq="h", tz="UTC")
    gas["2024-06-09"] = 9999.0
    known = stages.gas_known(gas, index)
    first = known["gas_stored"][known["gas_stored"] == 9999].index[0].tz_convert(stages.DANISH)
    assert first == pd.Timestamp("2024-06-11", tz=stages.DANISH)
    assert known["gas_against_usual"].iloc[0] == 2024 - 2019.5  # the middle of 2016 to 2023


@pytest.mark.parametrize("per_hour", [1, 4])
def test_the_modeling_data_holds_nothing_from_after_the_auction(per_hour):
    index = pd.date_range("2024-01-01", periods=24 * 20 * per_hour, freq=f"{60 // per_hour}min", tz="UTC")
    clock, day = np.arange(len(index), dtype=float), 24 * per_hour
    frame = pd.DataFrame({"HourUTC": index.astype(str), "price_DK1": clock}, index)
    for name in stages.LATE:
        frame[name] = 1e9
    for name in [*stages.MEASURED, "gas_price"]:
        for back in (day, 2 * day):
            frame[f"{name}_lag_{back}"] = clock - back
    for name in [*stages.MEASURED_ONCE, *stages.GAS]:
        frame[name.replace("lag24", f"lag{day}")] = clock - day
    hours = pd.date_range("2023-12-31", "2024-01-22", freq="h", tz="UTC")
    own = pd.DataFrame({"wind": -1.0, "sun": -2.0}, hours)
    found = stages.only_known_in_time(frame, own, per_hour).iloc[3 * day:]
    assert (found["wind_total_fc"] == -1).all() and (found["renewable_total_fc"] == -3).all() and "gen_fc" not in found
    local = found.index.tz_convert(stages.DANISH)
    since_midnight = (local.hour * 60 + local.minute) // (60 // per_hour)
    cutoff = clock[3 * day:] - since_midnight - day + stages.LAST_KNOWN_HOUR * per_hour
    assert (found.drop(columns=["HourUTC", "price_DK1"]).max(axis=1) < cutoff).all()
