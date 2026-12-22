"""Outages count only from the moment they were published, and only once per unit."""
from pathlib import Path
import sys

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from intraday_power_quant.outages import message_rows, missing_capacity  # noqa: E402

DAY = pd.date_range("2026-01-10", periods=24, freq="h", tz="Europe/Copenhagen").tz_convert("UTC")


def cable(identity="a", version=1, published="2026-01-08T08:00:00Z", missing=700, status=1, name="NO2 → DK1",
          start="2026-01-10T05:00:00Z", stop="2026-01-10T11:00:00Z"):
    return {"messageId": identity, "version": version, "publicationDate": published, "eventStatus": status,
            "transmissionUnits": [{"name": name, "timePeriods": [{"unavailableCapacity": missing, "eventStart": start, "eventStop": stop}]}]}


def total(messages, group="cables_in"):
    return missing_capacity(message_rows(messages), DAY)[group]


def test_a_known_outage_counts_in_its_own_hours_only():
    found = total([cable()])
    assert found.sum() == 6 * 700 and found.iloc[6] == 700 and found.iloc[5] == 0 and found.iloc[12] == 0
    assert total([cable()], "cables_out").sum() == 0


def test_an_outage_published_after_the_auction_is_not_known():
    assert total([cable(published="2026-01-09T10:29:00Z")]).sum() > 0  # 11:29 Danish time the day before
    assert total([cable(published="2026-01-09T10:31:00Z")]).sum() == 0


def test_the_latest_version_known_at_the_auction_counts():
    first, second = cable(), cable(version=2, published="2026-01-09T06:00:00Z", missing=300)
    late = cable(version=3, published="2026-01-09T18:00:00Z", missing=0)
    assert total([first, second, late]).max() == 300
    assert total([first, cable(version=2, published="2026-01-09T06:00:00Z", status=3)]).sum() == 0


def test_two_messages_about_one_cable_count_once_and_two_cables_add_up():
    assert total([cable(), cable("b", missing=500)]).max() == 700
    assert total([cable(), cable("b", missing=500, name="DE-LU → DK1")]).max() == 1200
    assert total([cable(name="DE-LU → DK1"), cable("b", name="DE-TenneT → DK1")]).max() == 700
    assert total([cable(name="SE3 → SE4")]).max() == 0


def test_a_generating_unit_is_not_also_counted_as_its_plant():
    period = [{"unavailableCapacity": 400, "eventStart": "2026-01-10T00:00:00Z", "eventStop": "2026-01-12T00:00:00Z"}]
    message = {"messageId": "p", "version": 1, "publicationDate": "2026-01-02T08:00:00Z", "eventStatus": 1,
               "generationUnits": [{"name": "B3", "fuelType": 5, "timePeriods": period}],
               "productionUnits": [{"name": "Plant", "fuelType": 5, "timePeriods": period}]}
    assert total([message], "plants").max() == 400


def test_the_live_list_has_one_line_per_unit_with_its_largest_loss(monkeypatch):
    import io
    import json

    from fastapi.testclient import TestClient

    from api.index import app
    from intraday_power_quant import outages_now as module

    always = {"start": "2020-01-01T00:00:00Z", "stop": "2099-01-01T00:00:00Z"}
    messages = [{**cable(**always), "messageType": 3, "unavailabilityType": 2},
                {**cable("b", missing=830, name="DK1 → NO2", **always), "messageType": 3, "unavailabilityType": 1},
                {**cable("c", status=3, name="DK1 → NL", **always), "messageType": 3},
                {**cable("d", name="DK1 → SE3"), "messageType": 3}]
    monkeypatch.setattr(module, "_cache", None)
    monkeypatch.setattr(module, "urlopen", lambda request, timeout: io.BytesIO(json.dumps({"items": messages}).encode()))
    found = TestClient(app).get("/api/outages").json()["outages"]
    assert [(item["name"], item["missing_mw"], item["planned"]) for item in found] == [("NO", 830, False)]
    monkeypatch.setattr(module, "_cache", None)
    monkeypatch.setattr(module, "urlopen", lambda request, timeout: io.BytesIO(b"{}"))
    assert TestClient(app).get("/api/outages").status_code == 502


def test_the_saved_outage_test_is_complete():
    import json

    test = json.loads((Path(__file__).resolve().parents[1] / "public" / "data" / "outage-test.json").read_text(encoding="utf-8"))
    assert [row["year"] for row in test["years"]] == [2021, 2022, 2023, 2024, 2025]
    assert sum(row["days"] for row in test["years"]) == test["days"]
    for change in test["changes"].values():
        assert change["range"][0] <= change["change"] <= change["range"][1]
    assert {row["group"] for row in test["effects"]} == {"cables_in", "cables_out", "plants"}
