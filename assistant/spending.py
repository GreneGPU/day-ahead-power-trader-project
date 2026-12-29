"""The stop on what the model may cost in a month. Azure can only warn about spending, so the app has to stop by itself.

Before a question is answered, the most it can cost is set aside. Afterwards that is changed to what it did cost. When
the rest of the month's amount is too small for one more question, the chat says no until the next month.
"""
from __future__ import annotations

from datetime import date, datetime
import os
from zoneinfo import ZoneInfo

from .database import connect

LIMIT = float(os.environ.get("ASK_DKK_A_MONTH", 100))
# Dollars per million tokens, for the most expensive model azure/setup.sh can choose, with 10% more for staying in the EU. Cheaper repeated input is ignored.
INPUT, OUTPUT = float(os.environ.get("ASK_DOLLARS_INPUT", 0.825)), float(os.environ.get("ASK_DOLLARS_OUTPUT", 4.95))
EMBEDDING = 0.022
DKK = 7.5 * 1.25  # a high exchange rate, and Danish VAT
MOST = 1.5  # DKK for one question; the limits in agent.py keep it below this, and a test checks that


def cost(input_tokens: int, output_tokens: int) -> float:
    return (input_tokens * INPUT + output_tokens * OUTPUT) / 1e6 * DKK


class Bill:
    """What one question costs."""

    def __init__(self, month: date):
        self.month, self.spent, self.open = month, 0.0, 0.0

    def expect(self, output_tokens: int, *sent) -> None:
        """The most a call can cost. It counts if no usage comes back: after an error, or when the visitor leaves."""
        self.open = cost(sum(len(str(part)) for part in sent) // 2, output_tokens)  # two characters a token is more than it is

    def add(self, usage) -> None:
        self.open = 0.0
        self.spent += cost(usage.input_tokens, usage.output_tokens)

    def settle(self) -> None:
        final = self.spent + self.open
        with connect() as db:
            db.execute("update app.spending set dkk = dkk + %s where month = %s", [final - MOST, self.month])


def add_embedding(tokens: int) -> None:
    """Text turned into vectors. It costs next to nothing, but it counts too."""
    with connect() as db:
        db.execute("insert into app.spending as s values (%s, %s) on conflict (month) do update set dkk = s.dkk + excluded.dkk", [this_month(), tokens * EMBEDDING / 1e6 * DKK])


def this_month() -> date:
    return datetime.now(ZoneInfo("Europe/Copenhagen")).date().replace(day=1)


def open_bill() -> Bill | None:
    """Set money aside for one question. None when the month's amount is used up."""
    month = this_month()
    with connect() as db:
        db.execute("insert into app.spending values (%s, 0) on conflict do nothing", [month])
        ok = db.execute("update app.spending set dkk = dkk + %s where month = %s and dkk + %s <= %s returning 1", [MOST, month, MOST, LIMIT]).fetchone()
    return Bill(month) if ok else None
