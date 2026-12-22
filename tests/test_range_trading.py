import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from api.index import app
from intraday_power_quant.range_trading import (
    careful_prices, edge_over_range, plan_battery_day, plan_result,
)
from intraday_power_quant.trading import BatteryConfig, _simulate_battery_dispatch

ROOT = Path(__file__).resolve().parents[1]
BATTERY = BatteryConfig(capacity_mwh=20, power_mw=20, initial_soc_mwh=0, charge_efficiency=0.95,
                        discharge_efficiency=0.95, charge_fee_per_mwh=100, discharge_fee_per_mwh=10)


def test_edge_is_measured_towards_the_bad_end_of_the_range():
    times = pd.Series(pd.date_range("2026-01-10", periods=4, freq="6h", tz="UTC"))
    middle = pd.Series([100.0, 200.0, 300.0, 400.0])  # average 250
    ratio = edge_over_range(times, np.array(["charge", "hold", "hold", "discharge"]), middle - 300, middle, middle + 100)
    assert ratio == pytest.approx([1.5, 0, 0, 0.5])


def test_battery_plan_respects_the_battery_and_matches_the_simulator():
    prices = 500 + 400 * np.sin(np.arange(96) / 9)
    charge, discharge = plan_battery_day(prices, prices, BATTERY, states=81)
    level = np.cumsum(charge * 0.95 - discharge / 0.95)
    assert charge.sum() > 0 and level.min() > -1e-6 and level.max() < 20 + 1e-6 and level[-1] == pytest.approx(0, abs=1e-6)
    assert max(charge.max(), discharge.max()) <= 5 + 1e-6 and not ((charge > 0) & (discharge > 0)).any()
    # With whole-power actions the project's own simulator must settle to the same money.
    full = np.where(charge > 0, 5.0, 0), np.where(discharge > 0, 5.0, 0)
    frame = pd.DataFrame({"HourUTC": pd.date_range("2026-01-10", periods=8, freq="15min", tz="UTC"), "Actual_Price": prices[:8]})
    frame["Requested_Action"] = ["charge", "charge", "hold", "hold", "discharge", "hold", "hold", "hold"]
    settled, _ = _simulate_battery_dispatch(frame, BATTERY, "HourUTC", "Actual_Price", "Requested_Action")
    c, d = (np.where(frame["Requested_Action"] == kind, 5.0, 0.0) for kind in ("charge", "discharge"))
    assert settled["Cashflow"].sum() == pytest.approx(plan_result(c, d, prices[:8], BATTERY))
    assert full[0].shape == (96,)


def test_more_caution_never_trades_more():
    middle = pd.Series(500 + 300 * np.sin(np.arange(96) / 9))
    traded = []
    for caution in (0, 0.25, 0.5, 1):
        buy, sell = careful_prices(middle - 200, middle, middle + 200, caution)
        traded.append(plan_battery_day(buy.to_numpy(), sell.to_numpy(), BATTERY, states=81)[0].sum())
    assert traded == sorted(traded, reverse=True) and traded[-1] < traded[0]


def test_saved_results_and_download_match_the_history():
    saved = json.loads((ROOT / "public" / "data" / "range-trading.json").read_text(encoding="utf-8"))
    response = TestClient(app).get("/api/forecast.csv")
    assert response.status_code == 200 and "attachment" in response.headers["content-disposition"]
    table = pd.read_csv(io.StringIO(response.text), parse_dates=["time_utc"])
    ranged = table[table["p50_eur_mwh"].notna()]
    assert ranged["time_utc"].dt.tz_convert("Europe/Copenhagen").dt.date.nunique() == saved["days"]
    assert (ranged["p10_eur_mwh"] <= ranged["p90_eur_mwh"]).all() and not table["forecast_eur_mwh"].isna().any()
    assert all(plan["profit"] < saved["perfect"]["profit"] for plan in saved["battery_plans"])
