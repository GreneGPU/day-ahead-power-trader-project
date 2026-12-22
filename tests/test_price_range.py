import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from api.index import app
from intraday_power_quant.price_range import QUANTILES, check_ranges, price_ranges

DATA = Path(__file__).resolve().parents[1] / "deployment_data"
client = TestClient(app)


def _series(days=60, seed=1):
    times = pd.Series(pd.date_range("2025-01-01", periods=days * 96, freq="15min", tz="Europe/Copenhagen").tz_convert("UTC"))
    rng = np.random.default_rng(seed)
    forecast = pd.Series(80 + 20 * np.sin(np.arange(len(times)) * 2 * np.pi / 96))
    return times, forecast, forecast + rng.normal(0, 10, len(times))


def test_ranges_hold_the_promised_share_on_unseen_days_and_are_ordered():
    times, forecast, actual = _series()
    ranges = price_ranges(times, forecast, actual)
    assert ranges.iloc[:21 * 96].isna().all().all() and ranges.iloc[21 * 96:].notna().all().all()
    ready = ranges.dropna().to_numpy()
    assert (np.diff(ready, axis=1) >= 0).all()
    check = check_ranges(times, actual, ranges, forecast)
    assert check["days"] == 39
    assert [row["inside"] for row in check["levels"]] == pytest.approx([0.5, 0.8, 0.9], abs=0.03)
    assert check["all"]["inside"] + check["all"]["below"] + check["all"]["above"] == pytest.approx(1)


def test_a_day_never_sees_its_own_or_later_prices():
    times, forecast, actual = _series(days=40)
    before = price_ranges(times, forecast, actual)
    changed = actual.copy()
    changed.iloc[30 * 96:] += 500
    after = price_ranges(times, forecast, changed)
    pd.testing.assert_frame_equal(before.iloc[:31 * 96], after.iloc[:31 * 96])  # day 31 itself is unchanged
    assert not np.allclose(before.iloc[31 * 96:], after.iloc[31 * 96:])
    unknown = actual.copy()
    unknown.iloc[30 * 96:] = np.nan  # as on a real morning: tomorrow's prices do not exist yet
    pd.testing.assert_frame_equal(before.iloc[:31 * 96], price_ranges(times, forecast, unknown).iloc[:31 * 96])


def test_saved_ranges_match_the_saved_forecasts():
    frame = pd.read_csv(DATA / "predictions.csv.gz")
    saved = pd.read_csv(DATA / "price_ranges.csv.gz")
    assert saved["HourUTC"].equals(frame["HourUTC"])
    fresh = price_ranges(pd.to_datetime(frame["HourUTC"], utc=True), frame["Prediction"], frame["Actual_Price"])
    np.testing.assert_allclose(saved[list(QUANTILES)], fresh, atol=6e-4)
    check = json.loads((DATA / "price_range_check.json").read_text(encoding="utf-8"))
    ready = saved["P10"].notna()
    inside = frame["Actual_Price"].between(saved["P10"], saved["P90"])[ready].mean()
    assert check["all"]["inside"] == pytest.approx(inside, abs=1e-3)


def test_the_api_serves_the_range_for_the_main_forecast_only():
    data = client.get("/api/price-range?days=5").json()
    assert len(data["times"]) == len(data["low"]) == len(data["high"])
    assert all(low <= middle <= high for low, middle, high in zip(data["low"], data["middle"], data["high"]))
    assert data["check"]["days"] == 91
    request = {"signal": "formula", "formula": "signal = forecast_rank", "lower": 20, "upper": 80, "trading_setup": "prop"}
    main = client.post("/api/custom-strategy", json=request).json()
    assert len(main["factors"]["low"]) == len(main["intervals"]) and "low" in main["factors"]
    other = client.post("/api/custom-strategy", json={**request, "forecast_col": "Hourly_Baseline"}).json()
    assert "low" not in other["factors"]
    everything = client.get("/api/price-range?days=120").json()
    assert everything["low"][0] is None  # no range before there are 21 days of earlier errors
