"""The SQL database: made from the files the site already publishes, and read by the chat through a user that can only read.

    python -m assistant.database     # create the tables and load everything
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import date, datetime, timedelta
from functools import lru_cache
import gzip
import hashlib
import hmac
import io
import json
import os
from pathlib import Path
import urllib.error
import urllib.request
from zoneinfo import ZoneInfo

import pandas as pd
import psycopg
from psycopg import sql
from psycopg_pool import ConnectionPool

from .documents import miss_documents, note_documents, page_documents, strategy_documents

ROOT = Path(__file__).resolve().parents[1]
FIRST_LIVE, DANISH = date(2026, 12, 24), "Europe/Copenhagen"
READER, ROWS, LONGEST_ROW = "ask_reader", 60, 2000
TOGETHER = {"All five": "The first five rules, sharing one battery.", "Five now": "The five rules in use now, sharing one battery."}
EFFECTS = {"wind_denmark": "Wind in Denmark", "wind_abroad": "Wind abroad", "sun": "Sun", "temperature": "Temperature",
           "gas": "Gas", "weekday": "Day of the week", "other": "Other"}


def read(name: str) -> bytes | None:
    """A file from the repository: a folder, or an address such as https://raw.githubusercontent.com/<owner>/<repo>/main."""
    source = os.environ.get("ASK_SOURCE") or str(ROOT)
    if source.startswith("https://"):
        try:
            with urllib.request.urlopen(f"{source}/{name}", timeout=20) as answer:
                return answer.read()
        except urllib.error.HTTPError as error:
            if error.code == 404:
                return None
            raise
    path = Path(source) / name
    return path.read_bytes() if path.exists() else None


def read_json(name: str):
    content = read(f"public/data/{name}.json")
    return None if content is None else json.loads(content)


@lru_cache(maxsize=2)
def pool(reader: bool) -> ConnectionPool:
    """Connections that stay open. A new one takes several trips to the database, and every question needs a few."""
    options = {"connect_timeout": 15}
    if reader:
        options |= {"user": READER, "password": os.environ["ASK_READER_PASSWORD"],
                    "options": "-c default_transaction_read_only=on -c statement_timeout=5000 -c timezone=Europe/Copenhagen"}
    return ConnectionPool(os.environ["ASK_DATABASE_URL"], kwargs=options, min_size=1, max_size=5, timeout=20, open=True,
                          check=ConnectionPool.check_connection, reset=forget if reader else None)


def forget(db: psycopg.Connection) -> None:
    """A query can change the settings of its connection, so they are put back before the next one."""
    db.execute("reset all")
    db.execute("select pg_advisory_unlock_all()")
    db.commit()


@contextmanager
def connect(reader: bool = False):
    with pool(reader).connection() as db:
        yield db


def create(db: psycopg.Connection) -> None:
    db.execute((Path(__file__).with_name("schema.sql")).read_text(encoding="utf-8"))
    password = sql.Literal(os.environ["ASK_READER_PASSWORD"])
    known = db.execute("select 1 from pg_roles where rolname = %s", [READER]).fetchone()
    role, base = sql.Identifier(READER), sql.Identifier(db.info.dbname)
    db.execute(sql.SQL("alter role {} password {}" if known else "create role {} login password {}").format(role, password))
    db.execute(sql.SQL("revoke all on database {} from public").format(base))
    db.execute(sql.SQL("revoke create on schema public from public"))
    db.execute(sql.SQL("grant connect on database {} to {}").format(base, role))
    db.execute(sql.SQL("grant select on all tables in schema public to {}").format(role))


def upsert(db: psycopg.Connection, table: str, columns: list[str], rows: list[tuple], key: list[str]) -> None:
    names = lambda values: sql.SQL(", ").join(map(sql.Identifier, values))
    changed = sql.SQL(", ").join(sql.SQL("{0} = excluded.{0}").format(sql.Identifier(c)) for c in columns if c not in key)
    query = sql.SQL("insert into {} ({}) values ({}) on conflict ({}) do update set {}").format(
        sql.Identifier(table), names(columns), sql.SQL(", ").join([sql.Placeholder()] * len(columns)), names(key), changed)
    with db.cursor() as cursor:
        cursor.executemany(query, rows)


def load_past(db: psycopg.Connection) -> None:
    """The forecasts worked out afterwards, 1 January to 23 December 2026. They never change, so they are loaded once."""
    if db.execute("select 1 from prices where not live limit 1").fetchone():
        return
    table = pd.read_csv(io.BytesIO(gzip.decompress(read("deployment_data/daily_test.csv.gz"))), parse_dates=["time_utc"])
    day = table["time_utc"].dt.tz_convert(DANISH).dt.date
    keep = day < FIRST_LIVE
    with db.cursor().copy("copy prices (time, day, forecast, price, live) from stdin") as copy:
        for row in zip(table["time_utc"][keep], day[keep], table["forecast"][keep], table["actual"][keep]):
            copy.write_row((*row, False))


def load_days(db: psycopg.Connection) -> None:
    score = read_json("daily/score")
    actual = {row["day"]: row["actual"] for row in score["days"]}
    has_price = {str(day) for day, in db.execute("select day from prices where live group by day having bool_and(price is not null)")}
    has_orders = {str(day) for day, in db.execute("select distinct day from orders")}
    has_note = {str(day) for day, in db.execute("select day from notes")}
    day, last = FIRST_LIVE, date.fromisoformat(score["latest"])
    while day <= last:
        name, day = str(day), day + timedelta(days=1)
        if name not in has_price and (saved := read_json(f"daily/{name}")):
            times = pd.date_range(saved["first_quarter"], periods=len(saved["forecast"]), freq="15min")
            price = actual.get(name) or [None] * len(times)
            upsert(db, "prices", ["time", "day", "forecast", "low", "high", "price", "live"],
                   [(*row, True) for row in zip(times, [name] * len(times), saved["forecast"], saved["low"], saved["high"], price)], ["time"])
        if name not in has_orders and (saved := read_json(f"paper/{name}")):
            first = pd.Timestamp(name, tz=DANISH)
            orders = {**saved["orders"], **({"In use": saved["trades"]} if saved.get("trades") else {})}
            rows = [(first + pd.Timedelta(minutes=15 * i), name, strategy, mw) for strategy, all_mw in orders.items() for i, mw in enumerate(all_mw)]
            upsert(db, "orders", ["time", "day", "strategy", "mw"], rows, ["time", "strategy"])
        if name not in has_note and (saved := read_json(f"notes/{name}")):
            row = (name, saved["average"], saved["today"], *(saved["effects"].get(label) for label in EFFECTS.values()), saved["weaker_wind"], saved["stronger_wind"])
            upsert(db, "notes", ["day", "forecast", "day_before", *EFFECTS, "if_weaker_wind", "if_stronger_wind"], [row], ["day"])


def load_strategies(db: psycopg.Connection) -> None:
    history, summary, changes = read_json("paper/history"), read_json("paper/summary"), read_json("paper/strategy")["changes"]
    presets = {row["name"]: row["desc"] for row in json.loads(read("public/strategy-presets.json"))}
    day_after = lambda first, i: date.fromisoformat(first) + timedelta(days=i)
    now = next(change["rules"] for change in reversed(changes) if change.get("rules")) if changes[-1]["strategy"] in TOGETHER else [changes[-1]["strategy"]]
    names = list(dict.fromkeys([*history["daily"], *presets]))
    about = {**TOGETHER, "Best plan plus reserves": "Best plan for the forecast, and also paid for keeping power ready to balance the grid.", **presets}
    upsert(db, "strategies", ["name", "description", "in_use"], [(name, about.get(name, ""), name in now) for name in names], ["name"])
    rows = [(day_after(history["first"], i), name, value) for name, values in history["daily"].items() for i, value in enumerate(values) if value is not None]
    with db.cursor() as cursor:  # worked out again every day, so all of it is replaced
        cursor.execute("delete from results")
        with cursor.copy("copy results (day, strategy, profit_dkk) from stdin") as copy:
            for row in rows:
                copy.write_row(row)
    db.execute("delete from paper_trading")
    days = [(day_after(summary["first"], i), value) for i, value in enumerate(summary["book"]) if value is not None]
    upsert(db, "paper_trading", ["day", "profit_dkk", "live"], [(day, value, str(day) >= summary["live_from"]) for day, value in days], ["day"])


def load_documents(db: psycopg.Connection) -> None:
    rows = page_documents(read)
    latest = db.execute("select max(day) from notes").fetchone()[0]
    with ThreadPoolExecutor(8) as several:
        notes = list(several.map(lambda row: read_json(f"notes/{row[0]}"), db.execute("select day from notes order by day").fetchall()))
    rows += note_documents([note for note in notes if note], read_json("notes/misses")["days"], str(latest))
    rows += miss_documents(read_json("notes/big_misses"))
    rows += strategy_documents(json.loads(read("public/strategy-presets.json")), read_json("paper/strategy")["changes"], read_json("paper/summary"))
    upsert(db, "documents", ["id", "title", "url", "day", "body"], rows, ["id"])
    db.execute("delete from documents where not id = any(%s)", [[row[0] for row in rows]])


LOCK = "select pg_advisory_xact_lock(20261229)"  # two copies starting together must not load at once


def prepare() -> bool:
    """Make the tables. True when they were filled a short while ago, so questions can be answered before the next load."""
    with connect() as db:
        db.execute(LOCK)
        create(db)
        return bool(db.execute("select 1 from app.loaded where at > now() - interval '6 hours'").fetchone())


def load() -> None:
    prepare()
    with connect() as db:
        db.execute(LOCK)
        load_past(db)
        load_days(db)
        load_strategies(db)
        load_documents(db)
        db.execute("insert into app.loaded values (true, now()) on conflict (once) do update set at = excluded.at")


@lru_cache(maxsize=1)  # the tables only change with a new version of the app
def describe() -> str:
    """The tables in words, for the model."""
    with connect() as db:
        tables = db.execute("select c.oid, c.relname, obj_description(c.oid) from pg_class c where c.relnamespace = 'public'::regnamespace "
                            "and c.relkind in ('r', 'v') and c.relname <> 'documents' order by c.relname").fetchall()
        lines = []
        for oid, name, text in tables:
            columns = db.execute("select attname, format_type(atttypid, null) from pg_attribute where attrelid = %s and attnum > 0 and not attisdropped order by attnum", [oid])
            lines.append(f"{name}({', '.join(f'{column} {kind}' for column, kind in columns)}): {text}")
    return "\n".join(lines)


def newest_note() -> list[dict]:
    """The text that most questions are about, so the model has it from the start. Empty if there is none."""
    with connect() as db:
        found = db.execute("select id, title, url, body from documents where title like 'Morning note for %' order by day desc limit 1")
        return [dict(zip(("id", "title", "url", "body"), row)) for row in found]


def query(text: str) -> dict:
    """Run one SELECT that a visitor's question led to.

    What keeps it safe is the database user, which owns nothing and can only read the public tables. Each query gets its
    own transaction, five seconds, and a limited number of rows of limited length.
    """
    text = text.strip().rstrip(";")
    try:
        with connect(reader=True) as db:
            # A prepared statement can only hold one statement.
            rows = db.execute(f"select left(row_to_json(q)::text, {LONGEST_ROW}) from (\n{text}\n) q limit {ROWS + 1}", prepare=True).fetchall()
    except psycopg.Error as error:
        raise ValueError(str(error).split("\n")[0]) from error
    return {"rows": [row for row, in rows[:ROWS]], "more_rows_left_out": len(rows) > ROWS}


def visitor_code(address: str) -> tuple[date, str]:
    today = datetime.now(ZoneInfo(DANISH)).date()
    return today, hmac.new(os.environ["ASK_READER_PASSWORD"].encode(), f"{today} {address}".encode(), hashlib.sha256).hexdigest()


def count_question(address: str, each: int, everyone: int, seconds: int) -> str | None:
    """Count one question today, and hold the visitor's turn until it is answered or the seconds have passed.

    Returns what is in the way, "busy", "visitor" or "everyone", and then counts nothing.

    Kept in the database, because the app forgets everything each time it goes to sleep.
    """
    today, code = visitor_code(address)
    with connect() as db:
        db.execute("delete from app.visitors where day < %s", [today])
        if not db.execute("insert into app.visitors as v values (%s, %s, 1, now() + make_interval(secs => %s)) on conflict (day, visitor) "
                          "do update set questions = v.questions + 1, busy_until = excluded.busy_until "
                          "where v.questions < %s and (v.busy_until is null or v.busy_until < now()) returning 1", [today, code, seconds, each]).fetchone():
            asked = db.execute("select questions from app.visitors where day = %s and visitor = %s", [today, code]).fetchone()
            return "visitor" if asked and asked[0] >= each else "busy"
        if not db.execute("insert into app.usage as u values (%s, 1) on conflict (day) do update set questions = u.questions + 1 "
                          "where u.questions < %s returning 1", [today, everyone]).fetchone():
            db.rollback()
            return "everyone"
    return None


def answered(address: str) -> None:
    """Give the visitor's turn back."""
    with connect() as db:
        db.execute("update app.visitors set busy_until = null where visitor = %s", [visitor_code(address)[1]])


if __name__ == "__main__":
    load()
    with connect() as found:
        for name in ("prices", "notes", "strategies", "results", "paper_trading", "orders", "documents"):
            print(name, found.execute(sql.SQL("select count(*) from {}").format(sql.Identifier(name))).fetchone()[0])
