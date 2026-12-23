"""A model may only be replaced by its stand-in when its package is not installed."""
import builtins

import pytest

from intraday_power_quant import models


@pytest.mark.parametrize("missing, raises", [("catboost", False), ("six", True)])
def test_a_broken_package_is_an_error_and_an_absent_one_is_not(monkeypatch, missing, raises):
    real = builtins.__import__

    def fake(name, *args, **kwargs):
        if name == "catboost":
            raise ModuleNotFoundError(f"No module named '{missing}'", name=missing)
        return real(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake)
    if raises:
        with pytest.raises(ImportError, match="six is missing"):
            models.make_cat()
    else:
        assert type(models.make_cat()).__name__ == "ExtraTreesRegressor"
