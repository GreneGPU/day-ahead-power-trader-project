import json
from pathlib import Path

import numpy as np
import pytest

from intraday_power_quant.oil_storage import (
    cut_out_tanks, estimate_as_known, hide_missing_tanks, image_shift, score, shadow_depth,
)

ROOT = Path(__file__).resolve().parents[1]


def _picture(shadow_m: float, azimuth: float = 160.0) -> np.ndarray:
    """A 160 m tank in the middle of a 600 m square, with the wall's shadow on the side facing the sun."""
    y, x = np.mgrid[295:-300:-10, -295:300:10].astype(float)
    towards = x * np.sin(np.radians(azimuth)) + y * np.cos(np.radians(azimuth))
    across = x * np.cos(np.radians(azimuth)) - y * np.sin(np.radians(azimuth))
    inside = np.hypot(x, y) <= 80
    image = np.where(inside, 6000.0, 1500.0)
    image[inside & (np.hypot(towards + shadow_m, across) > 80)] = 500.0
    return image


TANK = np.array([[0.0, 0.0, 160.0]])


def test_lower_roof_gives_a_deeper_shadow_whatever_the_sun_direction():
    for azimuth in (120.0, 160.0, 200.0):
        depth = [shadow_depth(cut_out_tanks(_picture(m, azimuth), TANK, -300, 300, azimuth), 50.0)[0] for m in (0, 20, 40, 60)]
        assert depth == sorted(depth) and depth[-1] > depth[0] + 0.3


def test_moved_image_is_lined_up_again():
    picture = np.pad(_picture(30), 20, mode="edge")
    rows, cols = image_shift(np.roll(picture, (2, -1), axis=(0, 1)), picture)
    assert rows == pytest.approx(2, abs=0.1) and cols == pytest.approx(-1, abs=0.1)


def test_estimates_never_use_figures_published_after_the_image():
    rng = np.random.default_rng(3)
    days = np.arange(0, 900, 6.0)
    stock = 40 + 10 * np.sin(days / 90)
    depth = 0.5 - stock[:, None] * rng.uniform(0.002, 0.01, 30) + rng.normal(0, 0.01, (len(days), 30))
    zenith = 40 + 15 * np.cos(days / 58)
    first = estimate_as_known(days, depth, zenith, stock, days, 600)
    use = np.isfinite(first)
    assert use.sum() == 50 and score(first[use], stock[use])["correlation"] > 0.9
    changed, moved = stock.copy(), depth.copy()
    changed[days >= 695], moved[days > 700] = 999, 0
    again = estimate_as_known(days, moved, zenith, changed, days, 600)
    before = use & (days <= 700)
    assert np.array_equal(first[before], again[before])


def test_tank_that_is_not_built_yet_is_left_out():
    brightness = np.full((100, 2), 5000.0)
    brightness[:30, 1] = 1500  # bare ground at first
    hidden = hide_missing_tanks(np.ones((100, 2)), brightness)
    assert np.isnan(hidden[:30, 1]).all() and np.isfinite(hidden[30:]).all() and np.isfinite(hidden[:, 0]).all()
    days = np.arange(100) * 6.0
    stock = 30 + 5 * np.sin(days / 60)
    estimate = estimate_as_known(days, hidden * -stock[:, None], np.linspace(20, 60, 100), stock, days, 500)
    assert np.isfinite(estimate[days >= 500]).all()


def test_saved_page_data_is_complete():
    data = json.loads((ROOT / "public" / "data" / "oil-storage.json").read_text(encoding="utf-8"))
    assert len(data["days"]) == len(data["full"]) == data["images"]
    assert all(len(row) == len(data["circles"]) == data["tanks"] for row in data["full"])
    actual, scores = dict(data["stock"]), data["scores"]
    assert scores["estimate"]["images"] <= len(data["estimates"]) and min(actual.values()) > 0
    assert scores["last_week"]["miss"] < scores["estimate"]["miss"] < scores["year_ago"]["miss"]  # as the page says


@pytest.fixture
def job(monkeypatch):
    import sys

    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    sys.modules.pop("build_oil_storage", None)
    import build_oil_storage

    return build_oil_storage


def test_both_ways_the_catalogue_names_the_sun_are_read(job):
    common = {"datetime": "2026-12-19T17:17:31Z", "s2:processing_baseline": "05.13"}
    old = job.scene_details({"id": "a", "properties": {**common, "s2:mean_solar_zenith": 60.9, "s2:mean_solar_azimuth": 163.6}})
    new = job.scene_details({"id": "a", "properties": {**common, "view:sun_elevation": 29.1, "view:sun_azimuth": 163.6}})
    assert new["zen"] == pytest.approx(old["zen"]) and new["azi"] == old["azi"]


def test_an_update_that_loses_data_or_makes_no_sense_is_stopped(job):
    page = json.loads((ROOT / "public" / "data" / "oil-storage.json").read_text(encoding="utf-8"))
    job.check_update(page, page)
    for change in ({"days": page["days"][1:]}, {"stock": page["stock"][:-1]}, {"tanks": page["tanks"] - 1},
                   {"estimates": [*page["estimates"], ["2027-01-01", 400.0]]}):
        with pytest.raises(ValueError, match="Not updated"):
            job.check_update(page, page | change)


def test_official_figures_are_only_asked_for_when_due_and_a_refusal_is_survived(job, monkeypatch, tmp_path):
    from datetime import date

    assert not job.stock_is_due("2026-12-11", date(2026, 12, 22)) and job.stock_is_due("2026-12-11", date(2026, 12, 23))

    def refuse():
        raise OSError("403")

    monkeypatch.setattr(job, "CACHE", tmp_path)
    monkeypatch.setattr(job, "collect_stock", refuse)
    job.refresh_stock({"stock": [["2020-01-03", 35.5]]})
    assert json.loads((tmp_path / "stock.json").read_text(encoding="utf-8")) == [["20200103", 35500.0]]
