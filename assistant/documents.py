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


# What the news said about a day. Everything else in the explanations is worked out from data.
REPORTED = {
    "2026-12-03": "Reported by Watt-Logic (6 December 2026): high pressure left Europe with almost no wind, cloud and fog held back solar power, and colder weather raised the use of power and gas. "
                  "German gas power plants ran at their highest level in ten months. In 11 countries the average price for the day was above 500 EUR/MWh.",
    "2026-12-04": "This was the second day of the same windless spell. See the explanation for 3 December 2026."}
UNSEEN = ("The model knows the weather forecasts, gas prices, reservoirs and the prices of the days before. It does not see how much power people use, the coming day's prices abroad, or outages at power plants and cables.")


def miss_documents(found: dict | None) -> list[Row]:
    """Why the forecast missed by a lot on some days, from public/data/notes/big_misses.json."""
    if not found or not found["days"]:
        return []
    by_size = sorted(found["days"], key=lambda day: -day["miss"])
    rows = [row(f"Why the forecast missed by a lot on {written(day['day'])}", "/morning.html", day["day"], miss_text(day, place, found)) for place, day in enumerate(by_size, 1)]
    low, calm = [day for day in by_size if day["forecast"] < day["price"]], [day for day in by_size if day["own_wind"] < 0.75 * day["usual_wind"]]
    blame = [day for day in by_size if day["miss_with_both"] < 0.75 * day["miss"]]
    text = [f"Since January 2026 a quarter-hour was {found['average_miss']} EUR/MWh off on average, over {found['scored_days']} days. On {len(by_size)} of them it was {found['at_least']} or more.",
            f"On {len(low)} of those {len(by_size)} days the forecast was too low, so the big misses are mostly high prices that the model did not expect." if len(low) > len(by_size) / 2 else "",
            f"On {len(calm)} of them the wind forecast for Denmark was at least a quarter below what was usual.",
            f"On {len(blame)} of them Energinet's own forecast of wind and sun would have removed a quarter or more of the miss. On the rest another weather forecast would have helped little: what the model did not see was how strongly the price would react.",
            "The largest, as the average distance per quarter-hour in EUR/MWh: " + "; ".join(f"{written(day['day'])} {day['miss']} (forecast {day['forecast']}, price {day['price']})" for day in by_size[:10]) + ".", UNSEEN]
    return [row("The days the forecast missed the most, and what they have in common", "/morning.html", None, "\n".join(filter(None, text))), *rows]


def miss_text(day: dict, place: int, found: dict) -> str:
    low, top, helped = day["forecast"] < day["price"], day["top"], 1 - day["miss_with_both"] / day["miss"]
    part, off = max(day["parts"].items(), key=lambda item: abs(item[1]))
    abroad = {"DE": "Germany", "NO2": "southern Norway", "SE3": "central Sweden"}
    moved = day["price"] - day["day_before"]
    along = [abroad[area] for area, (before, after) in day["abroad"].items() if area in abroad and (after - before) * moved > 0 and abs(after - before) > abs(moved) / 2]
    learned, missing = day["learned"], day.get("missing", {})
    text = [f"The forecast was {day['forecast']} EUR/MWh on average and the price was {day['price']}, so it was too {'low' if low else 'high'}. A quarter-hour was {day['miss']} off on average, "
            f"{'the largest miss' if place == 1 else f'number {place} of the largest misses'} since January 2026 (usually {found['average_miss']}).",
            f"It was worst in the {part}, {abs(off)} too {'low' if off < 0 else 'high'}. The highest price was {top['price']} at {top['time']}, where the forecast said {top['forecast']}.",
            f"The price went from {day['day_before']} the day before to {day['price']}. The model expected {day['forecast']}: it saw {'the direction' if (day['forecast'] - day['day_before']) * moved > 0 else 'the opposite direction'}, but not the size.",
            f"Wind in Denmark: the model's own forecast was {day['own_wind']} MW and Energinet's {day['market_wind']}, against {day['usual_wind']} usually in the month before. "
            f"Forecast wind abroad was {day['wind_abroad'][1]} m/s, against {day['wind_abroad'][0]} usually.",
            f"Was the weather forecast to blame? With Energinet's wind and sun the miss would have been {day['miss_with_both']} in place of {day['miss']}. "
            + (f"So about {helped:.0%} of it came from the wind and sun forecast." if helped >= 0.25 else "So that was not the main reason: Energinet expected much the same weather, and the model did not see how strongly the price would react to it."),
            "Average price the day before and that day: " + ", ".join(f"{abroad[area]} {before} and {after}" for area, (before, after) in day["abroad"].items() if area in abroad) + "."
            + (f" Prices moved the same way in {', '.join(along)}, so it was not only a Danish event." if along else " The neighbours did not move as much, so it was mostly local."),
            f"The model had learned from {learned['hours']:,} earlier hours, and in {learned['above'] or 'none'} of them the price was as high as this day's average. The highest was {learned['highest']}. A model like this "
            "answers with something like what it has seen, so it seldom forecasts a price that is rare in it." if low and learned["above"] < 0.02 * learned["hours"] else "",
            f"Temperature: {day['heat'][1]} °C, against {day['heat'][0]} usually. Gas price: {day['gas']} EUR/MWh.",
            "Known to be out of use before the auction, against the usual in the month before: " + ", ".join(
                f"{label} {missing[name][1]} MW (usually {missing[name][0]})" for name, label in (("plants", "power plants in western Denmark"), ("cables_in", "cables into it")) if name in missing) + "." if missing else "",
            UNSEEN, REPORTED.get(day["day"], "")]
    return "\n".join(filter(None, text))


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
