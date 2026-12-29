import re
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from api.index import _load_deployment_results, app
from intraday_power_quant.custom_strategy import prepare_custom_signals, run_custom_strategy
from intraday_power_quant.lab_presets import load_presets, preset_request, presets_for_setup, reserve_presets, run_preset
from intraday_power_quant.prop_trading import PropConfig
from intraday_power_quant.trading import BatteryConfig

client = TestClient(app)
ROOT = Path(__file__).resolve().parents[1]


def test_presets_are_valid_lab_requests_and_the_lab_loads_the_same_file():
    presets = load_presets()
    assert len(presets) == 18 and len({p["name"] for p in presets}) == 18
    for preset in presets:
        for setup in ("prop", "battery"):
            preset_request(preset, setup)  # validates against the lab's request schema
    script = (ROOT / "public" / "strategy-lab.js").read_text(encoding="utf-8")
    assert "fetch('/strategy-presets.json')" in script and not re.search(r"const presets\s*=\s*\[\s*\{", script)
    assert len(presets_for_setup("battery")) == len(presets_for_setup("imbalance")) == 16  # no sizing presets


def test_prop_preset_matches_the_lab_backtest_with_the_same_costs():
    history, _, _ = _load_deployment_results()
    window = history.tail(96 * 12).reset_index(drop=True)
    preset = next(p for p in load_presets() if p["name"] == "Forecast momentum")
    request = preset_request(preset, "prop")
    lab = run_custom_strategy(prepare_custom_signals(window, request), request)[0]
    prop = PropConfig(**request.prop.model_dump())
    benchmark = run_preset(window, preset, "prop", BatteryConfig(), prop)
    assert benchmark["Cashflow"].sum() == pytest.approx(lab["Cashflow"].sum())


@pytest.mark.parametrize("setup", ["prop", "battery", "imbalance"])
def test_compare_includes_lab_presets_as_fixed_rules(setup):
    response = client.post("/api/compare", json={"trading_setup": setup, "days": 6})
    assert response.status_code == 200, response.text
    data = response.json()
    lab = [row for row in data["strategies"] if row["Source"] == "Strategy Lab"]
    assert {row["Strategy"] for row in lab} == {p["name"] for p in presets_for_setup(setup)}
    assert all(row["Train_Cashflow"] is None and row["Evaluations"] == 1 for row in lab)
    assert all(row["Strategy"] in data["strategy_series"] for row in lab)
    assert sum(row["Source"] == "Benchmark" for row in data["strategies"]) > 0


def test_a_lab_preset_can_be_selected_and_sizing_presets_are_prop_only():
    response = client.post("/api/compare", json={"trading_setup": "prop", "days": 6, "strategy": "Forecast momentum"})
    assert response.status_code == 200, response.text
    assert response.json()["selected_strategy"] == "Forecast momentum"
    sized = next(p["name"] for p in load_presets() if p.get("sizing"))
    assert client.post("/api/compare", json={"trading_setup": "battery", "days": 6, "strategy": sized}).status_code == 422


def test_battery_benchmark_trades_in_the_currency_of_its_fees():
    """Fees are in DKK, so prices must be too: the front page's battery test and the benchmark then agree."""
    battery = {"capacity_mwh": 100, "power_mw": 25, "charge_fee_per_mwh": 115.41, "discharge_fee_per_mwh": 10.71}
    data = client.post("/api/compare", json={"trading_setup": "battery", "days": 6, "battery": battery}).json()
    assert data["dataset"]["trading_price_currency"] == "DKK/MWh"
    history, _, _ = _load_deployment_results()
    window = history[history["HourUTC"] >= history["HourUTC"].max() - pd.Timedelta(days=6)].reset_index(drop=True)
    series = data["strategy_series"]["Night long, evening short"]
    assert [row["Actual_Price"] for row in series] == pytest.approx(window["Actual_Price_DKK"].tolist())
    preset = next(p for p in load_presets() if p["name"] == "Night long, evening short")
    request = preset_request(preset, "battery")
    lab = run_custom_strategy(prepare_custom_signals(window, request), request)[1]["total_cashflow"]
    row = next(row for row in data["strategies"] if row["Strategy"] == "Night long, evening short")
    assert row["Cashflow"] == pytest.approx(lab)
    assert all(row["Cashflow"] <= data["perfect_foresight_benchmark"]["Cashflow"] + 1e-6 for row in data["strategies"])


def test_page_scripts_do_not_define_a_function_twice():
    """A later function silently replaces an earlier one with the same name, which once emptied "All the numbers"."""
    for path in (ROOT / "public").glob("*.js"):
        names = re.findall(r"^  (?:async )?function (\w+)", path.read_text(encoding="utf-8"), re.M)
        assert len(names) == len(set(names)), f"{path.name}: {sorted({n for n in names if names.count(n) > 1})}"


def test_reserves_add_pay_and_leave_the_trades_as_they_are():
    preset = next(p for p in load_presets() if p["name"].startswith("Cheapest 20%"))
    request = preset_request(preset, "battery").model_dump() | {"evaluation": "last_10_days"}
    alone, both = (client.post("/api/custom-strategy", json=request | {"reserves": on}).json() for on in (False, True))
    assert [row["Dispatch_MW"] for row in alone["intervals"]] == [row["Dispatch_MW"] for row in both["intervals"]]
    paid = both["summary"]["reserve_pay"]
    assert paid > 0 and sum(row["Reserve_Pay"] for row in both["intervals"]) == pytest.approx(paid, rel=1e-3)
    assert both["intervals"][-1]["Cumulative_Cashflow"] == pytest.approx(alone["intervals"][-1]["Cumulative_Cashflow"] + paid, rel=1e-3)
    assert {row["Reserve"] for row in both["intervals"]} > {"none"}


def test_only_a_battery_can_stand_in_as_a_reserve():
    preset = load_presets()[0]
    request = preset_request(preset, "prop").model_dump() | {"reserves": True}
    refused = client.post("/api/custom-strategy", json=request)
    assert refused.status_code == 422 and "reserve" in refused.text
    assert client.post("/api/compare", json={"trading_setup": "prop", "days": 6, "reserves": True}).status_code == 422
    names = [row["Strategy"] for row in client.post("/api/compare", json={"trading_setup": "battery", "days": 6, "reserves": True}).json()["strategies"]]
    assert {p["name"] for p in reserve_presets()} == {"Best plan plus reserves"} <= set(names)
