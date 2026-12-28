import json
from pathlib import Path
import sys

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from build_market import total_return, yearly  # noqa: E402


def test_the_return_on_shares_includes_dividends_and_is_given_per_year():
    shares = pd.DataFrame({"SP500": [100.0, 110.0, 99.0], "Dividend": [12.0, 12.0, 12.0]}, ["2026-01", "2026-02", "2026-03"])
    assert total_return(shares, "2026-01", "2026-03") == pytest.approx(1.11 * 100 / 110)
    assert yearly(1.21, 24) == pytest.approx(0.10)


def test_the_published_figures_are_shares_of_the_price_and_not_percent():
    market = json.loads((ROOT / "public" / "data" / "paper" / "market.json").read_text(encoding="utf-8"))
    assert 5e7 < market["battery"]["price_dkk"] < 2e8 and market["battery"]["life_years"] == 20
    assert 0.05 < market["shares"]["average"] < 0.15 and all(-0.9 < market["shares"][name] < 2 for name in ("dollars", "kroner"))
