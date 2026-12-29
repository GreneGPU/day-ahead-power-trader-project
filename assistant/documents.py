"""The text the chat can search: the site's own pages, every morning note, and what each strategy does."""
from __future__ import annotations

from datetime import date
import hashlib
from html.parser import HTMLParser
import re
from typing import Callable

PAGES = {"index": "Front page", "morning": "Morning note", "benchmarks": "Benchmarks", "oil": "Oil from space",
         "ships": "Energy ships", "reservoirs": "Reservoirs", "blackouts": "Blackouts"}
LONGEST, SHORTEST = 1800, 100
Row = tuple[str, str, str, "str | None", str]


def row(title: str, url: str, day: str | None, body: str) -> Row:
    return hashlib.sha256(f"{title}\n{url}\n{body}".encode()).hexdigest()[:24], title, url, day, body


class Sections(HTMLParser):
    """Splits a page at its headings. Each part keeps the id of the nearest section, so the answer can link to it."""

    SKIP = {"script", "style", "nav", "header", "footer", "svg", "select", "button", "table", "form"}
    HEADINGS = {"h1", "h2", "h3", "b"}  # b is the title of an expandable part, inside its summary
    BLOCKS = {"p", "li", "div", "section", "h1", "h2", "h3", "summary"}
    EMPTY = {"meta", "link", "input", "br", "img", "hr", "source", "path"}

    def __init__(self):
        super().__init__()
        self.parts: list[dict] = [{"title": "", "id": "", "text": ""}]
        self.open: list[tuple[str, str, bool]] = []
        self.heading = False

    def handle_starttag(self, tag, attrs):
        if tag in self.EMPTY:
            return
        attrs = dict(attrs)
        skip = tag in self.SKIP or (self.open[-1][2] if self.open else False)
        self.open.append((tag, attrs.get("id", "") if tag in ("section", "details") else "", skip))
        if skip:
            return
        if tag in ("h1", "h2", "h3") or tag == "b" and any(name == "summary" for name, *_ in self.open):
            self.heading = True
            self.parts.append({"title": "", "id": next((found for _, found, _ in reversed(self.open) if found), ""), "text": ""})
        elif tag in self.BLOCKS:
            self.parts[-1]["text"] += "\n"

    def handle_endtag(self, tag):
        while self.open:
            name, *_ = self.open.pop()
            if name == tag:
                break
        if tag in self.HEADINGS:
            self.heading = False

    def handle_data(self, data):
        if not self.open or self.open[-1][2] or not any(name == "body" for name, *_ in self.open):
            return
        self.parts[-1]["title" if self.heading else "text"] += data


def pieces(text: str) -> list[str]:
    """Paragraphs joined up to a length that fits a search result."""
    found = [""]
    for paragraph in filter(None, (re.sub(r"\s+", " ", line).strip() for line in text.split("\n"))):
        if found[-1] and len(found[-1]) + len(paragraph) > LONGEST:
            found.append("")
        found[-1] = f"{found[-1]}\n{paragraph}".strip()
    return found


def page_documents(read: Callable[[str], bytes | None]) -> list[Row]:
    rows = {}
    for page, name in PAGES.items():
        parser = Sections()
        parser.feed((read(f"public/{page}.html") or b"").decode("utf-8"))
        address = "/" if page == "index" else f"/{page}.html"
        for part in parser.parts:
            title = re.sub(r"\s+", " ", part["title"]).strip(" …")
            for body in pieces(part["text"]):
                if len(body) >= SHORTEST:
                    found = row(f"{name}: {title}" if title else name, address + (f"#{part['id']}" if part["id"] else ""), None, body)
                    rows[found[0]] = found
    return list(rows.values())


def written(day: str) -> str:
    value = date.fromisoformat(day)
    return f"{value:%A} {value.day} {value:%B %Y}"


def note_documents(notes: list[dict], misses: list[dict], latest: str) -> list[Row]:
    missed, rows = {miss["day"]: miss for miss in misses}, []
    for day in sorted({note["day"] for note in notes} | set(missed)):
        text, note, miss = [], next((note for note in notes if note["day"] == day), None), missed.get(day)
        if note:
            effects = sorted(((name, value) for name, value in note["effects"].items() if value), key=lambda item: -abs(item[1]))
            text += [f"Forecast for {written(day)}: {note['average']} EUR/MWh on average. The day before was {note['today']}.",
                     "What moves it from the day before, EUR/MWh (plus raises the price, so for wind and sun plus means less of it): " + ", ".join(f"{name} {value:+}" for name, value in effects) + ".",
                     f"Wind forecast for Denmark: {note['wind']['tomorrow']} MW, against {note['wind']['today']} the day before and {note['wind']['usual']} on average in the past month.",
                     f"Temperature: {note['heat']['tomorrow']} °C, against {note['heat']['today']} the day before. Gas price: {note['gas']['now']}, against {note['gas']['week_before']} a week before.",
                     f"With a quarter less wind the forecast would be {note['weaker_wind']}, with a quarter more {note['stronger_wind']}."]
        if miss:
            parts = ", ".join(f"{part} {value:+}" for part, value in miss["parts"].items())
            text += [f"How it went: the forecast was {miss['forecast']} on average and the price {miss['price']}. A single quarter-hour was {miss['miss']} EUR/MWh off on average, counting too high and too low alike.",
                     f"Forecast minus price by part of the day: {parts}.",
                     f"With Energinet's own forecast of wind the miss would have been {miss['miss_with_market_wind']}, and with its forecast of wind and sun {miss['miss_with_both']}. "
                     "If that is not much smaller, wind and sun were not the reason."]
        rows.append(row(f"Morning note for {written(day)}{' (the newest)' if day == latest else ''}", "/morning.html", day, "\n".join(text)))
    return rows


def strategy_documents(presets: list[dict], changes: list[dict], summary: dict) -> list[Row]:
    rows = []
    for preset in presets:
        result = summary["rules"].get(preset["name"])
        text = [preset["desc"], f"Rule: {preset.get('formula') or 'forecast change over an hour'}. Lower limit {preset['lower']}, upper limit {preset['upper']}, {preset['direction'].replace('_', ' ')}."]
        if result:
            text.append(f"Paper trading alone from {summary['first']} to {summary['last']}: {result['total']:,.0f} DKK, {result['losing_days']} losing days, largest drop {result['largest_drop']:,.0f} DKK.")
        rows.append(row(f"Strategy: {preset['name']}", "/morning.html#compare", None, "\n".join(text)))
    current = next((change["rules"] for change in reversed(changes) if change.get("rules")), [])
    rows.append(row("Paper trading: the strategies in use now", "/morning.html#paper", None,
                    f"Strategy: {changes[-1]['strategy']}. The rules that trade together: {'; '.join(current)}. "
                    f"Paper trading from {summary['first']} to {summary['last']} made {summary['traded']['total']:,.0f} DKK. The part since {summary['live_from']}, "
                    f"with orders saved before each auction, made {summary['live']['total']:,.0f} DKK in {summary['live']['days']} days."))
    return rows
