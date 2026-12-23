import pytest
from fastapi.testclient import TestClient

import api.index as index
from intraday_power_quant.mcp_server import MODERN, RateLimit

client = TestClient(index.app)


@pytest.fixture(autouse=True)
def fresh_limit(monkeypatch):
    monkeypatch.setattr(index, "_public_limit", RateLimit())


def modern(method, params=None, **headers):
    params = {**(params or {}), "_meta": {"io.modelcontextprotocol/protocolVersion": MODERN,
                                         "io.modelcontextprotocol/clientCapabilities": {}}}
    sent = {"MCP-Protocol-Version": MODERN, "Mcp-Method": method} | ({"Mcp-Name": params["name"]} if "name" in params else {})
    return client.post("/api/assistant", json={"jsonrpc": "2.0", "id": 1, "method": method, "params": params}, headers=sent | headers)


def test_forecast_for_a_day_has_version_range_and_actual():
    answer = client.get("/api/forecast", params={"day": "2026-03-03"}).json()
    assert len(answer["prices"]) == 24 and answer["prices"][0]["time"] == "2026-03-02T23:00:00Z"
    assert all(row["low"] <= row["middle"] <= row["high"] for row in answer["prices"])
    assert len(answer["forecast"]["version"]) == 12 and answer["answered_at"].endswith("+00:00")
    assert len(client.get("/api/forecast", params={"day": "2026-03-03", "resolution": "quarter"}).json()["prices"]) == 96
    # The first days have no range yet: empty, not an error.
    assert client.get("/api/forecast", params={"day": "2025-11-15"}).json()["prices"][0]["low"] is None
    for day in ("2030-01-01", "nonsense"):
        assert client.get("/api/forecast", params={"day": day}).status_code == 422


def test_risk_and_accuracy():
    risk = client.get("/api/risk", params={"trade_as": "battery"}).json()
    assert [row["chance"] for row in risk["limits"]] == [0.1, 0.05] and risk["limits"][1]["limit"] <= risk["limits"][0]["limit"]
    assert "Choose one of" in client.get("/api/risk", params={"rule": "nope"}).json()["detail"]
    assert client.get("/api/accuracy").json()["average_miss"] == pytest.approx(19.84)


def test_no_risk_limits_for_a_rule_with_too_few_days(monkeypatch):
    import api.index
    from intraday_power_quant import forecast_risk

    monkeypatch.setattr(forecast_risk, "MIN_CHECKED_DAYS", 10_000)
    api.index._rule_risk.cache_clear()
    answer = client.get("/api/risk", params={"rule": "Residual demand", "trade_as": "battery"}).json()
    api.index._rule_risk.cache_clear()  # the patched answer must not reach other tests
    assert answer["limits"] is None and "too few days" in answer["note"]


def test_current_protocol():
    found = modern("server/discover").json()["result"]
    assert found["resultType"] == "complete" and MODERN in found["supportedVersions"] and found["capabilities"] == {"tools": {}}
    names = [tool["name"] for tool in modern("tools/list").json()["result"]["tools"]]
    assert names == ["get_price_forecast", "get_rule_risk", "get_accuracy"]
    called = modern("tools/call", {"name": "get_price_forecast", "arguments": {"day": "2026-03-03"}}).json()["result"]
    assert called["isError"] is False and len(called["structuredContent"]["prices"]) == 24
    wrong = modern("tools/call", {"name": "get_price_forecast", "arguments": {"day": "2031-01-01"}}).json()["result"]
    assert wrong["isError"] is True and "Days covered" in wrong["content"][0]["text"]
    assert modern("tools/call", {"name": "get_accuracy", "arguments": {"extra": 1}}).json()["result"]["isError"] is True


def test_current_protocol_refusals():
    missing = modern("resources/list")
    assert missing.status_code == 404 and missing.json()["error"]["code"] == -32601
    for bad in ({"Mcp-Method": "tools/call"}, {"MCP-Protocol-Version": "2025-11-25"}):
        response = modern("tools/list", **bad)
        assert response.status_code == 400 and response.json()["error"]["code"] == -32020
    assert modern("tools/call", {"name": "get_accuracy"}, **{"Mcp-Name": "other"}).json()["error"]["code"] == -32020
    old = client.post("/api/assistant", json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"}, headers={"MCP-Protocol-Version": "1999-01-01"})
    assert old.status_code == 400 and old.json()["error"]["code"] == -32022
    assert client.post("/api/assistant", content="not json", headers={"Content-Type": "application/json"}).status_code == 422
    assert client.post("/api/assistant", json=[]).status_code == 400
    assert modern("tools/list", Origin="https://elsewhere.example").status_code == 403
    assert client.get("/api/assistant").status_code == 405


def test_earlier_protocol_with_a_handshake():
    def send(method, headers=None, **rest):
        return client.post("/api/assistant", json={"jsonrpc": "2.0", "method": method, **rest}, headers=headers)

    hello = send("initialize", id=1, params={"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "t", "version": "1"}})
    assert hello.json()["result"]["protocolVersion"] == "2025-06-18"
    ready = send("notifications/initialized")
    assert ready.status_code == 202 and ready.content == b""
    version = {"MCP-Protocol-Version": "2025-06-18"}
    assert len(send("tools/list", version, id=2).json()["result"]["tools"]) == 3
    result = send("tools/call", version, id=3, params={"name": "get_accuracy"}).json()["result"]
    assert result["isError"] is False and "resultType" not in result


def test_rate_limit():
    now = [0.0]
    limit = RateLimit(2, clock=lambda: now[0])
    assert [limit.allow("a"), limit.allow("a"), limit.allow("a"), limit.allow("b")] == [True, True, False, True]
    now[0] = 60
    assert limit.allow("a")
    index._public_limit.limit = 1
    assert client.get("/api/accuracy").status_code == 200
    blocked = client.get("/api/accuracy")
    assert blocked.status_code == 429 and blocked.headers["retry-after"] == "60"
