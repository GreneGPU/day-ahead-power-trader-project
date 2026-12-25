import io
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from api.index import app
from intraday_power_quant import power_now as module
from scripts.collect_stages import PLACES

ROOT = Path(__file__).resolve().parents[1]
READING = {"Minutes5UTC": "2026-12-22T21:40:00", "PriceArea": "DK1", "ProductionLt100MW": 400, "ProductionGe100MW": 600,
           "OffshoreWindPower": 700, "OnshoreWindPower": 300, "SolarPower": 20, "ExchangeGreatBelt": 0, "ExchangeGermany": -1300,
           "ExchangeNetherlands": -100, "ExchangeGreatBritain": 1100, "ExchangeNorway": 800, "ExchangeSweden": 0}


@pytest.fixture(autouse=True)
def no_cache(monkeypatch):
    monkeypatch.setattr(module, "_cache", None)
    monkeypatch.setattr(module, "_expires", 0.0)


def test_demand_balances_production_and_cables(monkeypatch):
    calls = []
    monkeypatch.setattr(module, "urlopen", lambda url, timeout: calls.append(url) or io.BytesIO(json.dumps({"records": [READING]}).encode()))
    client = TestClient(app)
    data = client.get("/api/power-now").json()
    assert data["production"] == {"wind": 1000, "sun": 20, "plants": 1000}
    assert data["net_import"] == 500 and data["demand"] == 2520 and data["measured_at"] == "2026-12-22T21:40:00+00:00"
    assert client.get("/api/power-now").json() == data and len(calls) == 1  # the second answer is kept


def test_eastern_denmark_has_its_own_reading(monkeypatch):
    calls = []
    east = {**READING, "PriceArea": "DK2", "ExchangeGreatBelt": 200, "ExchangeGermany": -300, "ExchangeSweden": 700,
            "ExchangeNorway": None, "ExchangeNetherlands": None, "ExchangeGreatBritain": None}
    monkeypatch.setattr(module, "urlopen", lambda url, timeout: calls.append(url) or io.BytesIO(json.dumps({"records": [READING, east]}).encode()))
    client = TestClient(app)
    assert client.get("/api/power-now").json()["demand"] == 2520
    assert client.get("/api/power-now?area=DK2").json()["cables"] == {"SE": 700, "DE": -300, "DK1": 200}
    both = client.get("/api/power-now?area=both").json()
    assert both["DK1"]["demand"] == 2520 and both["DK2"]["cables"]["SE"] == 700 and len(calls) == 1  # one request covers it all
    assert client.get("/api/power-now?area=DE").status_code == 422


@pytest.mark.parametrize("answer", [{"records": []}, {"records": [{**READING, "SolarPower": None}]}, {"records": [{**READING, "PriceArea": "DK2"}]}])
def test_unusable_readings_are_an_error_not_a_number(monkeypatch, answer):
    monkeypatch.setattr(module, "urlopen", lambda url, timeout: io.BytesIO(json.dumps(answer).encode()))
    assert TestClient(app).get("/api/power-now").status_code == 502


def test_story_data_is_complete():
    story = json.loads((ROOT / "public" / "data" / "story.json").read_text(encoding="utf-8"))
    day = story["day"]
    assert all(len(day[name]) == 96 for name in ("wind", "solar", "habit", "forecast", "low", "high", "actual"))
    assert all(low <= high for low, high in zip(day["low"], day["high"])) and abs(day["miss"] - day["usual_miss"]) < 0.5
    assert story["map"]["weather"] == [[lon, lat] for lat, lon in PLACES.values()]  # the map shows the points the models really use
    assert len(story["map"]["dots"]) > 1000 and 0 < story["map"]["at_sea"] < story["map"]["turbines"]
