"""A small read-only MCP server (Model Context Protocol) without sessions or streaming.

It speaks the current revision, where every request carries its own version, and the earlier ones that
start with an ``initialize`` handshake. See https://modelcontextprotocol.io/specification/2026-07-28.
"""
from __future__ import annotations

import base64
import binascii
from collections import defaultdict, deque
import json
import time
from typing import Any, Callable, Mapping

MODERN = "2026-07-28"
LEGACY = ("2025-11-25", "2025-06-18", "2025-03-26")
META = "io.modelcontextprotocol/"
SERVER = {"name": "dk1-power-forecast", "version": "1.0.0"}
INSTRUCTIONS = (
    "Day-ahead electricity prices for western Denmark (DK1): a forecast with a likely range, the risk of simple "
    "trading rules, and how accurate it all was. Historical research, not live prices and not financial advice. "
    "Every answer says which days are covered."
)
CACHE = {"ttlMs": 3_600_000, "cacheScope": "public"}


class RateLimit:
    """At most ``limit`` requests a minute per caller, counted within one running instance."""

    def __init__(self, limit: int = 60, seconds: float = 60.0, clock: Callable[[], float] = time.monotonic):
        self.limit, self.seconds, self.clock = limit, seconds, clock
        self.calls: dict[str, deque[float]] = defaultdict(deque)

    def allow(self, caller: str) -> bool:
        now = self.clock()
        if len(self.calls) > 5000:  # forget callers that have gone quiet
            self.calls = defaultdict(deque, {k: v for k, v in self.calls.items() if v and now - v[-1] < self.seconds})
        calls = self.calls[caller]
        while calls and now - calls[0] >= self.seconds:
            calls.popleft()
        if len(calls) >= self.limit:
            return False
        calls.append(now)
        return True


def _plain(value: str) -> str | None:
    """Header value, decoded when the client had to wrap it as =?base64?...?=."""
    if value.startswith("=?base64?") and value.endswith("?="):
        try:
            return base64.b64decode(value[9:-2], validate=True).decode("utf-8")
        except (binascii.Error, UnicodeDecodeError):
            return None
    return value


def handle(body: Any, headers: Mapping[str, str], tools: dict[str, dict[str, Any]]) -> tuple[int, dict[str, Any] | None]:
    """(HTTP status, JSON answer or None) for one message. ``tools`` maps a name to description, inputSchema and run."""
    if not isinstance(body, dict) or body.get("jsonrpc") != "2.0" or not isinstance(body.get("method"), str):
        return 400, {"jsonrpc": "2.0", "id": None, "error": {"code": -32600, "message": "Send one JSON-RPC 2.0 request."}}
    method, params, request_id = body["method"], body.get("params") or {}, body.get("id")
    if "id" not in body:
        return 202, None  # a notification needs no answer

    def fail(status: int, code: int, message: str, data: dict | None = None):
        error = {"code": code, "message": message} | ({"data": data} if data else {})
        return status, {"jsonrpc": "2.0", "id": request_id, "error": error}

    if not isinstance(params, dict) or not isinstance(params.get("_meta") or {}, dict):
        return fail(400, -32602, "params must be an object.")
    header_version = headers.get("mcp-protocol-version")
    body_version = (params.get("_meta") or {}).get(f"{META}protocolVersion")
    supported = [MODERN, *LEGACY]
    modern = body_version is not None or header_version == MODERN
    if modern:
        if header_version != body_version:
            return fail(400, -32020, "Header mismatch: MCP-Protocol-Version must equal the version in _meta.")
        if body_version != MODERN:
            return fail(400, -32022, "Unsupported protocol version", {"supported": supported, "requested": body_version})
        if headers.get("mcp-method") != method:
            return fail(400, -32020, "Header mismatch: Mcp-Method must equal the method in the body.")
        if method == "tools/call" and _plain(headers.get("mcp-name", "")) != params.get("name"):
            return fail(400, -32020, "Header mismatch: Mcp-Name must equal the tool name in the body.")
    elif header_version is not None and header_version not in LEGACY and method != "initialize":
        return fail(400, -32022, "Unsupported protocol version", {"supported": supported, "requested": header_version})

    def done(result: dict[str, Any]):
        if modern:
            result = {"resultType": "complete", **result, "_meta": {f"{META}serverInfo": SERVER}}
        return 200, {"jsonrpc": "2.0", "id": request_id, "result": result}

    if method == "server/discover" and modern:
        return done({"supportedVersions": supported, "capabilities": {"tools": {}}, "instructions": INSTRUCTIONS, **CACHE})
    if method == "initialize" and not modern:
        asked = params.get("protocolVersion")
        return done({"protocolVersion": asked if asked in LEGACY else LEGACY[0], "capabilities": {"tools": {}},
                     "serverInfo": SERVER, "instructions": INSTRUCTIONS})
    if method == "ping" and not modern:
        return done({})
    if method == "tools/list":
        listed = [{"name": name, "title": tool["title"], "description": tool["description"], "inputSchema": tool["inputSchema"],
                   "annotations": {"readOnlyHint": True, "openWorldHint": False}} for name, tool in tools.items()]
        return done({"tools": listed, **(CACHE if modern else {})})
    if method == "tools/call":
        tool, arguments = tools.get(params.get("name")), params.get("arguments") or {}
        if tool is None:
            return fail(200, -32602, f"Unknown tool: {params.get('name')}")
        try:
            known = tool["inputSchema"]["properties"]
            if not isinstance(arguments, dict) or not set(arguments) <= set(known):
                raise ValueError(f"Known arguments: {', '.join(known) or 'none'}.")
            answer = tool["run"](**arguments)
        except (ValueError, TypeError) as exc:  # shown to the assistant, so it can correct its question
            return done({"content": [{"type": "text", "text": str(exc)}], "isError": True})
        return done({"content": [{"type": "text", "text": json.dumps(answer, separators=(",", ":"))}],
                     "structuredContent": answer, "isError": False})
    return fail(404 if modern else 200, -32601, f"Method not found: {method}")
