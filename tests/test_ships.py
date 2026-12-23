from datetime import date, timedelta
import json
from pathlib import Path

from intraday_power_quant import ships_now as module
from scripts.build_ships import FIRST_WEEK, STRAITS, summarise

ROOT = Path(__file__).resolve().parents[1]
NOW = 1_800_000_000.0


def _ship(mmsi, kind=80, lon=25.0, lat=59.7, age=60, **changes):
    vessel = {"mmsi": mmsi, "shipType": kind, "name": f"SHIP {mmsi}", "draught": 100, "destination": "FIPRV"}
    signal = {"sog": 10.0, "cog": 90.0, "timestampExternal": (NOW - age) * 1000}
    signal |= {k: v for k, v in changes.items() if k in signal}
    vessel |= {k: v for k, v in changes.items() if k in vessel}
    return vessel, {"mmsi": mmsi, "geometry": {"coordinates": [lon, lat]}, "properties": signal}


def _summary(*ships):
    return module.summarise([vessel for vessel, _ in ships], {"dataUpdatedTime": "2026-12-23T02:00:00Z", "features": [spot for _, spot in ships]}, NOW)


def test_only_tankers_heard_in_the_last_hour_on_the_map():
    found = _summary(_ship(1), _ship(2, kind=70), _ship(3, age=3700), _ship(4, lat=65.0), _ship(5, kind=89, draught=150))
    assert [ship["name"] for ship in found["ships"]] == ["SHIP 5", "SHIP 1"]  # deepest first
    assert found["ships"][0]["draught"] == 15.0 and found["moving"] == 2


def test_codes_for_unknown_are_not_shown_as_numbers():
    ship = _summary(_ship(1, sog=102.3, cog=360.0, draught=0, name="", destination=None))["ships"][0]
    assert ship["speed"] is None and ship["course"] is None and ship["draught"] is None
    assert ship["name"] == "No name sent" and ship["destination"] == ""


def test_an_unavailable_source_is_an_error_not_an_empty_sea(monkeypatch):
    from fastapi.testclient import TestClient
    import api.index as index

    def fail():
        raise OSError

    monkeypatch.setattr(index, "ships_now", fail)
    assert TestClient(index.app).get("/api/ships").status_code == 502


def test_weeks_and_the_comparison_with_a_year_earlier():
    last = FIRST_WEEK + timedelta(days=7 * 60 + 2)  # two days into a week that must not be counted yet
    counts = {FIRST_WEEK + timedelta(days=i): 10 if i < 200 else 4 for i in range((last - FIRST_WEEK).days + 1)}
    found = summarise(counts)
    assert len(found["weeks"]) == 60 and found["now"] == 4 and found["year_ago"] == 10 and found["last_day"] == last.isoformat()
    # A shorter fetch gives the same weeks, the earliest from the file saved before.
    recent = {day: count for day, count in counts.items() if day >= date(2019, 2, 6)}
    assert summarise(recent, found["weeks"])["weeks"] == found["weeks"]
    # A missing day leaves its week empty instead of too low.
    del counts[last - timedelta(days=10)]
    assert summarise(counts)["weeks"].count(None) == 1


def test_published_data_is_complete():
    data = json.loads((ROOT / "public" / "data" / "straits.json").read_text(encoding="utf-8"))
    assert [row["name"] for row in data["straits"]] == [name for name, _, _ in STRAITS.values()]
    assert len({len(row["weeks"]) for row in data["straits"]}) == 1 and len(data["straits"][0]["weeks"]) >= 415
    assert all(value is None or 0 <= value < 200 for row in data["straits"] for value in row["weeks"])
    maps = json.loads((ROOT / "public" / "data" / "ship-maps.json").read_text(encoding="utf-8"))
    assert tuple(maps["box"]) == module.BOX and len(maps["baltic"]) > 1000 and len(maps["world"]) > 1000
