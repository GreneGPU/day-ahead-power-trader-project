"""The web address of the chat. POST /ask answers with one JSON object per line: the steps first, then the answer."""
from __future__ import annotations

from contextlib import asynccontextmanager
from ipaddress import ip_address, ip_network
import json
import logging
import os
import threading
import time
from typing import Iterator, Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from . import agent, database, search, spending

log = logging.getLogger("uvicorn.error")
SITE = os.environ.get("ASK_SITE", "https://greneportfolio.vercel.app")
A_DAY, EACH = int(os.environ.get("ASK_QUESTIONS_A_DAY", 20)), int(os.environ.get("ASK_QUESTIONS_EACH", 5))
FRESH = 1800  # seconds between looking for a new note
loading, state = threading.Lock(), {"loaded": 0.0, "ready": False}


def refresh() -> None:
    """Load what is new since last time. If that fails, the chat goes on with what it has."""
    if not loading.acquire(blocking=False):
        return
    try:
        if not state["ready"]:
            state["ready"] = database.prepare()
        database.load()
        log.info("Loaded. New text for the search: %s", search.update_index())
        state.update(loaded=time.monotonic(), ready=True)
    except Exception:
        log.exception("Could not load the newest data")
        state["loaded"] = time.monotonic() - FRESH + 60  # try again in a minute
    finally:
        loading.release()


def refresh_if_old() -> None:
    if not state["loaded"] or time.monotonic() - state["loaded"] > FRESH:
        threading.Thread(target=refresh, daemon=True).start()


def warm_up() -> None:
    """Sign in to the model and the search now, so the first question does not have to wait for it."""
    try:
        if os.environ.get("ASK_SEARCH_URL"):
            search.search("morning note", 1)
    except Exception:
        log.exception("Could not warm up")


@asynccontextmanager
async def start(_: FastAPI):
    refresh_if_old()
    threading.Thread(target=warm_up, daemon=True).start()
    yield


app = FastAPI(title="Ask the morning note", docs_url=None, redoc_url=None, openapi_url=None, lifespan=start)
app.add_middleware(CORSMiddleware, allow_origins=[SITE], allow_methods=["GET", "POST"], allow_headers=["Content-Type"])


class Message(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=2000)


class Question(BaseModel):
    question: str = Field(min_length=2, max_length=500)
    earlier: list[Message] = Field(default_factory=list, max_length=6)


@app.get("/health")
def health(request: Request) -> dict:
    refresh_if_old()
    return {"ready": state["ready"], "you": visitor(request)}  # who the limit counts this caller as


def visitor(request: Request) -> str:
    # Azure adds the caller's address last. Anything before it was sent by the caller and can be made up.
    last = ",".join(request.headers.getlist("x-forwarded-for")).split(",")[-1].strip() or (request.client.host if request.client else "")
    host = last[1:].split("]")[0] if last.startswith("[") else last.split(":")[0] if last.count(":") == 1 else last  # without a port
    try:
        address = ip_address(host)
    except ValueError:
        return host
    # A home has 2^64 IPv6 addresses to change between, so those count as one.
    return str(ip_network(f"{address}/64", strict=False)) if address.version == 6 else str(address)


@app.post("/ask")
def ask(body: Question, request: Request) -> StreamingResponse:
    if request.headers.get("origin", SITE) != SITE:
        raise HTTPException(403, "Ask from the site.")
    if not state["ready"]:
        raise HTTPException(503, "Still starting. Try again in a moment.")
    who = visitor(request)
    reached = database.count_question(who, EACH, A_DAY, agent.SECONDS + 30)
    if reached == "busy":
        raise HTTPException(429, "One question at a time, please. Wait for the first answer.")
    if reached == "visitor":
        raise HTTPException(429, f"That was {EACH} questions, which is the most for one day. Come back tomorrow.")
    if reached:
        raise HTTPException(429, "The chat has answered as many questions as it can today. Come back tomorrow.")
    bill = spending.open_bill()
    if not bill:
        database.answered(who)
        raise HTTPException(429, "The chat has used up its money for this month. It is back on the first of the next.")
    refresh_if_old()

    def lines() -> Iterator[str]:
        try:
            for event in agent.answer(body.question, [message.model_dump() for message in body.earlier], bill):
                yield json.dumps(event, ensure_ascii=False) + "\n"
        except Exception:
            log.exception("No answer")
            yield json.dumps({"type": "error", "text": "Something went wrong, so there is no answer this time. Try again in a moment."}) + "\n"
        finally:
            bill.settle()
            database.answered(who)

    return StreamingResponse(lines(), media_type="application/x-ndjson", headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"})
