"""The daily forecast: nothing from the future, made in time, kept as it was, scored fairly."""
from datetime import date
import json
from pathlib import Path
import sys
from urllib.error import HTTPError, URLError

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]

import collect_daily  # noqa: E402
import run_daily  # noqa: E402
from intraday_power_quant.daily import free_days, hourly_table, own_wind_and_sun, quarter_table  # noqa: E402
from intraday_power_quant.stages import DANISH  # noqa: E402

PUBLISHED = sorted((ROOT / "public" / "data" / "daily").glob("20??-??-??.json"))


@pytest.mark.parametrize("path", PUBLISHED, ids=lambda p: p.stem)
def test_published_forecasts_are_whole_and_were_made_before_the_auction(path):
    day = json.loads(path.read_text(encoding="utf-8"))
    start = pd.Timestamp(day["day"], tz=DANISH)
    made = pd.Timestamp(day["made"]).tz_convert(DANISH)
    assert day["day"] == path.stem and pd.Timestamp(day["first_quarter"]) == start
    assert made.date() == (start - pd.DateOffset(days=1)).date() and made.hour < 12
    assert len(day["forecast"]) == len(day["low"]) == len(day["high"]) == (start + pd.DateOffset(days=1) - start) / pd.Timedelta(minutes=15)
    assert np.isfinite(day["forecast"]).all() and (np.array(day["low"]) <= np.array(day["high"])).all()


def inputs():
    quarters = pd.date_range("2025-11-01", "2025-12-31 23:45", freq="15min", tz="UTC")
    rng = np.random.default_rng(1)
    prices = pd.DataFrame(rng.normal(80, 20, (len(quarters), 4)), quarters, ["DK1", "DE", "NO2", "SE3"])
    hours = quarters[::4]
    weather = pd.DataFrame({f"{p}_{k}_{m}": rng.random(len(hours)) for p in ("hamburg", "aarhus") for k in ("wind", "sun", "heat") for m in ("ico", "gfs")}, hours)
    own = pd.DataFrame({"wind": rng.random(len(hours)), "sun": rng.random(len(hours))}, hours)
    days = pd.date_range("2025-10-01", "2025-12-31", tz="UTC")
    return prices, weather, own, pd.Series(rng.random(len(days)), days), pd.DataFrame({"filling": rng.random(300)}, pd.date_range("2020-04-05", periods=300, freq="7D", tz="UTC"))


def test_inputs_for_a_day_ignore_its_own_prices_and_late_gas(monkeypatch):
    monkeypatch.setattr("intraday_power_quant.daily.reservoir_known", lambda levels, index: pd.DataFrame({"reservoir_against_usual": 0.0}, index))
    prices, weather, own, gas, levels = inputs()
    day = pd.Timestamp("2025-12-20", tz=DANISH)
    changed, late = prices.copy(), gas.copy()
    changed.loc[changed.index >= day] += 500
    late[late.index >= pd.Timestamp("2025-12-18", tz="UTC")] += 500  # the morning of the 19th, gas is known to the 17th
    rows = slice(day, day + pd.Timedelta(hours=23))
    a, b = (hourly_table(p, weather, own, g, levels).loc[rows].drop(columns="price") for p, g in ((prices, gas), (changed, late)))
    pd.testing.assert_frame_equal(a, b)
    index = prices.index
    a, b = (quarter_table(p["DK1"], own, index).loc[rows].drop(columns="away") for p in (prices, changed))
    pd.testing.assert_frame_equal(a, b)


def test_wind_and_sun_are_left_empty_without_a_weather_forecast(monkeypatch):
    hours = pd.date_range("2024-03-01", "2024-05-31 23:00", freq="h", tz="UTC")
    rng = np.random.default_rng(1)
    weather = pd.DataFrame(rng.random((len(hours), 4)), hours, ["a_wind_ico", "a_wind_gfs", "a_sun_ico", "a_sun_gfs"])
    weather.iloc[-24:] = np.nan
    own = own_wind_and_sun(weather, pd.DataFrame({"wind": weather["a_wind_ico"], "sun": weather["a_sun_ico"]}))
    assert own.iloc[-24:].isna().all().all() and own.loc["2024-05-02":"2024-05-30"].notna().all().all()


def test_danish_days_off():
    off = free_days([2026])
    assert {date(2026, 4, 2), date(2026, 4, 3), date(2026, 4, 6), date(2026, 5, 14), date(2026, 5, 25), date(2026, 12, 24)} <= off
    assert date(2026, 5, 1) not in off


def saved_day(folder: Path, day: str, value: float) -> pd.DatetimeIndex:
    start = pd.Timestamp(day, tz=DANISH)
    times = pd.date_range(start, start + pd.DateOffset(days=1), freq="15min", inclusive="left").tz_convert("UTC")
    run_daily.write(folder / f"{day}.json", {"day": day, "first_quarter": times[0].strftime("%Y-%m-%dT%H:%M:%SZ"), "forecast": [value] * len(times),
                                              "low": [value - 5] * len(times), "high": [value + 5] * len(times)})
    return times


def test_score_counts_only_days_whose_prices_are_out(tmp_path):
    first, second = saved_day(tmp_path, "2026-12-24", 50), saved_day(tmp_path, "2026-12-25", 50)
    price = pd.Series(60.0, pd.date_range(first[0] - pd.Timedelta(days=1), second[-1], freq="15min"))
    price[price.index >= first[0]] = 53.0
    half = price.copy()
    half[second[50]:] = np.nan
    result = run_daily.score(tmp_path, half)
    assert (result["published"], result["scored"]) == (2, 1)
    assert result["average"] == {"miss": 3.0, "repeat_miss": 7.0, "in_range": 1.0}
    assert run_daily.score(tmp_path, price)["average"] == {"miss": 3.0, "repeat_miss": 3.5, "in_range": 1.0}


@pytest.fixture
def job(tmp_path, monkeypatch):
    times = pd.date_range("2026-12-20", "2026-12-23 22:45", freq="15min", tz="UTC")
    monkeypatch.setattr(run_daily, "FOLDER", tmp_path)
    monkeypatch.setattr(run_daily, "read", lambda name: pd.DataFrame({"DK1": 1.0}, times))
    monkeypatch.setattr(run_daily, "tables", lambda: (None, None, None))
    monkeypatch.setattr(run_daily, "missing_inputs", lambda *a: [])
    monkeypatch.setattr(run_daily, "make", lambda *a: {"day": "2026-12-24", "first_quarter": "2026-12-23T23:00:00Z", "forecast": [1.0] * 96, "low": [0.0] * 96, "high": [2.0] * 96})

    def run(*clock: str) -> dict:
        ticks = [pd.Timestamp(t, tz=DANISH) for t in clock]
        monkeypatch.setattr(run_daily, "clock", lambda: ticks.pop(0) if len(ticks) > 1 else ticks[0])
        run_daily.main()
        return json.loads((tmp_path / "score.json").read_text(encoding="utf-8"))
    return run


def test_a_forecast_is_written_once(job, tmp_path):
    assert job("2026-12-23 08:30", "2026-12-23 08:32")["latest"] == "2026-12-24"
    text = (tmp_path / "2026-12-24.json").read_text(encoding="utf-8")
    assert json.loads(text)["made"] == "2026-12-23T07:32:00Z"
    job("2026-12-23 10:00")
    job("2026-12-23 14:00")
    assert (tmp_path / "2026-12-24.json").read_text(encoding="utf-8") == text


@pytest.mark.parametrize("clock", [("2026-12-23 12:00",), ("2026-12-23 11:58", "2026-12-23 12:01")])
def test_a_late_forecast_is_not_published(job, tmp_path, clock):
    result = job(*clock)
    assert result["not_made"] == {"day": "2026-12-24", "reason": run_daily.LATE} and result["latest"] is None


def test_missing_inputs_are_named_and_still_named_after_the_auction(job, monkeypatch):
    monkeypatch.setattr(run_daily, "missing_inputs", lambda *a: ["gas price"])
    assert "gas price" in job("2026-12-23 08:30")["not_made"]["reason"]
    assert "gas price" in job("2026-12-23 14:00")["not_made"]["reason"]


def test_a_source_that_was_never_fetched_is_named(job, monkeypatch):
    prices = run_daily.read("prices")
    monkeypatch.setattr(run_daily, "read", lambda name: None if name == "weather" else prices)
    assert "weather forecasts" in job("2026-12-23 08:30")["not_made"]["reason"]


def test_one_dropped_connection_is_tried_again_but_a_refusal_is_not(monkeypatch):
    calls, waits = [], []

    def ask(url, timeout):
        calls.append(url)
        if "refused" in url:
            raise HTTPError(url, 403, "no", {}, None)
        if len(calls) < 3:
            raise URLError(TimeoutError("handshake"))
        return {"ok": True}

    monkeypatch.setattr(collect_daily, "ask", ask)
    monkeypatch.setattr(collect_daily.time, "sleep", waits.append)
    assert collect_daily.fetch("https://example.test/a") == {"ok": True} and waits == [10, 20]
    with pytest.raises(HTTPError):
        collect_daily.fetch("https://example.test/refused")
    assert len(calls) == 4
