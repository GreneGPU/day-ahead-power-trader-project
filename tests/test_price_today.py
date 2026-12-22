"""The daily text names wind only when the figures support it."""
from datetime import date, timedelta
import io
import json
from urllib.error import HTTPError

import pytest
from fastapi.testclient import TestClient

from api.index import app
from intraday_power_quant import latest_prices as latest
from intraday_power_quant import price_today as module

TODAY = date(2026, 12, 23)


def data(price=500.0, wind=2000.0, german=500.0, usual_price=1000.0, usual_wind=1000.0, days=30):
    prices, forecasts = [], []
    for back in range(days + 1):
        day = (TODAY - timedelta(days=back)).isoformat()
        for hour in range(24):
            for quarter in range(4):
                value = (price if back == 0 else usual_price) + (100 if hour == 17 else -100 if hour == 3 else 0)
                prices.append({"TimeDK": f"{day}T{hour:02d}:{quarter * 15:02d}:00", "PriceArea": "DK1", "DayAheadPriceDKK": value})
                prices.append({"TimeDK": f"{day}T{hour:02d}:{quarter * 15:02d}:00", "PriceArea": "DE", "DayAheadPriceDKK": german})
            for kind, share in (("Offshore Wind", 0.5), ("Onshore Wind", 0.5), ("Solar", 0.1)):
                forecasts.append({"HourDK": f"{day}T{hour:02d}:00:00", "ForecastType": kind,
                                  "ForecastDayAhead": share * (wind if back == 0 else usual_wind)})
    return prices, forecasts


def text(**figures):
    return module.explain(*data(**figures), TODAY)["text"]


def test_much_wind_and_a_low_price():
    found = module.explain(*data(), TODAY)
    assert found["price"] == 500 and found["usual_price"] == 1000 and found["wind_mw"] == 2000 and found["compared_days"] == 30
    assert "50% less than over the past 30 days" in found["text"] and "likely reason is wind: the forecast had 100% more wind" in found["text"]
    assert "Germany paid almost the same." in found["text"]
    assert "starts at 17:00 (600), the cheapest at 03:00 (400)" in found["text"]


def test_wind_is_not_named_when_it_does_not_fit():
    assert "Wind does not explain it" in text(price=1500)
    assert "so the reason lies elsewhere" in text(price=1500, wind=1050)
    assert "20% more wind than usual, which is probably only part of the reason" in text(wind=1200)
    assert "Wind does not explain it" in text(price=1500, wind=1200)
    assert "but the price hardly moved" in text(price=1050) and "close to the past 30 days" in text(price=1050)
    assert "Germany paid 300 DKK more." in text(german=800)


def test_holes_in_the_data_are_an_error():
    prices, forecasts = data()
    with pytest.raises(ValueError, match="not complete"):
        module.explain(prices, [row for row in forecasts if row["ForecastType"] != "Solar"], TODAY)
    with pytest.raises(ValueError, match="Too few"):
        module.explain(*data(days=10), TODAY)


@pytest.fixture
def energinet(monkeypatch):
    """Answers for both datasets, and a list of what was asked for."""
    prices, forecasts = data()
    today = module.datetime.now(module.ZoneInfo("Europe/Copenhagen")).date()
    moved = {(TODAY - timedelta(days=back)).isoformat(): (today - timedelta(days=back)).isoformat() for back in range(31)}
    for row in prices:
        row["TimeDK"] = row["TimeUTC"] = moved[row["TimeDK"][:10]] + row["TimeDK"][10:]
    for row in forecasts:
        row["HourDK"] = moved[row["HourDK"][:10]] + row["HourDK"][10:]
    calls, refusals = [], []

    def answer(url, timeout):
        calls.append(url)
        if refusals:
            raise HTTPError(url, refusals.pop(), "", {}, None)
        return io.BytesIO(json.dumps({"records": prices if "DayAheadPrices" in url else forecasts}).encode())

    monkeypatch.setattr(latest, "urlopen", answer)
    monkeypatch.setattr(latest, "_records", None)
    monkeypatch.setattr(module, "_cache", None)
    monkeypatch.setattr(module, "_retry_at", 0.0)
    return calls, refusals


def test_the_page_downloads_the_prices_once(energinet):
    client = TestClient(app)
    now = client.get("/api/latest-dk1-prices").json()
    assert len(now["rows"]) == 96 and now["area"] == "DK1"
    assert client.get("/api/price-today").json()["price"] == 500 and client.get("/api/price-today").status_code == 200
    assert sum("DayAheadPrices" in url for url in energinet[0]) == 1 and len(energinet[0]) == 2


def test_todays_prices_are_kept_when_energinet_is_busy(energinet, monkeypatch):
    client = TestClient(app)
    first = client.get("/api/latest-dk1-prices").json()
    monkeypatch.setattr(latest, "_expires", 0.0)
    energinet[1].append(429)
    assert client.get("/api/latest-dk1-prices").json() == first and len(energinet[0]) == 2


def test_a_failure_waits_before_asking_again(energinet):
    calls, refusals = energinet
    refusals.append(500)
    client = TestClient(app)
    assert client.get("/api/price-today").status_code == 502 and client.get("/api/price-today").status_code == 502
    assert len(calls) == 1
