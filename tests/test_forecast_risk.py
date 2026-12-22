import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from api.index import _load_deployment_results, app
from intraday_power_quant.custom_strategy import prepare_custom_signals, run_custom_strategy
from intraday_power_quant.forecast_risk import chance_of_count, daily_risk
from intraday_power_quant.lab_presets import preset_request, presets_for_setup

client = TestClient(app)


def _run(name, setup, history=None):
    history = _load_deployment_results()[0] if history is None else history
    preset = next(p for p in presets_for_setup(setup) if p["name"] == name)
    request = preset_request(preset, setup)
    frame = prepare_custom_signals(history, request)
    return frame, run_custom_strategy(frame, request)[0]


def test_chance_of_count_matches_known_binomial_values():
    assert chance_of_count(9, 90, 0.1) == pytest.approx(1.0)
    assert chance_of_count(0, 10, 0.5) == pytest.approx(2 / 1024)
    assert chance_of_count(25, 90, 0.1) < 0.001


@pytest.mark.parametrize("setup", ["prop", "battery"])
def test_limits_only_use_earlier_days(setup):
    history = _load_deployment_results()[0]
    frame, intervals = _run("Cheapest 20% / priciest 20%", setup)
    before = daily_risk(frame, intervals, setup)["days"]
    local = history["HourUTC"].dt.tz_convert("Europe/Copenhagen").dt.date.astype(str)
    cut = before[40]["date"]
    changed = history.copy()
    changed.loc[local >= cut, ["Actual_Price_DKK", "Imbalance_Price_DKK"]] *= 3  # different prices from this day on
    after = daily_risk(*_run("Cheapest 20% / priciest 20%", setup, changed), setup)["days"]
    for old, new in zip(before[:41], after[:41]):
        for key in ("expected", "forecast"):
            assert new[key] == pytest.approx(old[key]) if key == "expected" else \
                [m["limit"] for m in new[key]] == pytest.approx([m["limit"] for m in old[key]])
    assert after[40]["result"] != pytest.approx(before[40]["result"])
    # Later limits do learn from the changed days, though a quantile need not move at once.
    assert any(new["forecast"][0]["limit"] != pytest.approx(old["forecast"][0]["limit"]) for old, new in zip(before[41:], after[41:]))


@pytest.mark.parametrize("setup", ["prop", "battery"])
def test_limits_hold_about_as_often_as_promised_across_the_rules(setup):
    past, expected = 0, 0.0
    for preset in presets_for_setup(setup):
        risk = daily_risk(*_run(preset["name"], setup), setup)
        if not risk["enough_days"]:
            assert risk["methods"] == {}
            continue
        first = risk["methods"]["forecast"][0]
        past, expected = past + first["past_limit"], expected + first["expected"]
        for day in risk["days"]:
            (ten, twenty) = day["forecast"]
            assert twenty["limit"] <= ten["limit"] and ten["beyond"] <= ten["limit"]
    assert past / expected == pytest.approx(1, abs=0.25)


def test_risk_endpoint_reports_daily_results_and_ignores_a_loss_limit():
    preset = next(p for p in presets_for_setup("prop") if p["name"] == "Forecast momentum")
    request = preset_request(preset, "prop").model_dump(mode="json")
    data = client.post("/api/custom-strategy/risk", json=request)
    assert data.status_code == 200, data.text
    data = data.json()
    assert data["enough_days"] and data["checked_days"] == len(data["days"]) == data["methods"]["forecast"][0]["expected"] * 10
    ten = data["methods"]["forecast"][0]
    beyond = [day["result"] for day in data["days"] if day["result"] < day["forecast"][0]["limit"]]
    assert ten["past_limit"] == len(beyond) and ten["actual_beyond"] == pytest.approx(np.mean(beyond))
    _, intervals = _run("Forecast momentum", "prop")
    dates = pd.to_datetime(intervals["HourUTC"], utc=True).dt.tz_convert("Europe/Copenhagen").dt.date.astype(str)
    daily = intervals.groupby(dates)["Cashflow"].sum()
    np.testing.assert_allclose([day["result"] for day in data["days"]], daily[[day["date"] for day in data["days"]]], atol=1e-6)
    request["prop"]["max_daily_loss_dkk"] = 100
    assert client.post("/api/custom-strategy/risk", json=request).json() == data


def test_front_page_and_benchmark_agree_once_days_and_loss_limit_match():
    saved = client.get("/api/saved-comparison/prop").json()
    start = saved["evaluation"]["test_start"]
    preset = next(p for p in presets_for_setup("prop") if p["name"] == "Cheapest 20% / priciest 20%")
    request = preset_request(preset, "prop").model_dump(mode="json")
    request |= {"evaluation": "last_30_days"}
    request["prop"]["max_daily_loss_dkk"] = saved["prop"]["max_daily_loss_dkk"]
    rows = client.post("/api/custom-strategy", json=request).json()["intervals"]
    total = sum(row["Cashflow"] for row in rows if pd.Timestamp(row["HourUTC"]) >= pd.Timestamp(start))
    bench = next(row["Cashflow"] for row in saved["strategies"] if row["Strategy"] == preset["name"])
    assert total == pytest.approx(bench, abs=0.01)
