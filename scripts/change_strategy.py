"""Change the strategy the paper trading follows. The change is added to a log that the morning note shows.

    python scripts/change_strategy.py "Night long, evening short" "Forecast momentum loses money"

Orders already written stand. The new strategy begins on the first day without orders whose auction is still open, and
takes over the battery as it is. On GitHub this runs from Actions, "Change strategy".
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from intraday_power_quant.paper import change_strategy  # noqa: E402

FOLDER = ROOT / "public" / "data" / "paper"
LOG = FOLDER / "strategy.json"


def main(strategy: str, note: str = "") -> None:
    changes = json.loads(LOG.read_text(encoding="utf-8"))["changes"]
    last_orders = max(path.stem for path in FOLDER.glob("20??-??-??.json"))
    try:
        changes = change_strategy(changes, strategy, note, pd.Timestamp.now(tz="UTC"), last_orders)
    except ValueError as problem:
        raise SystemExit(str(problem))
    LOG.write_text(json.dumps({"changes": changes}, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    print(f"{strategy} is used from {changes[-1]['first_day']}.")


if __name__ == "__main__":
    if len(sys.argv) not in (2, 3):
        raise SystemExit(__doc__)
    main(*sys.argv[1:])
