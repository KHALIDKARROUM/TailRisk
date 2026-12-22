"""The most important property of a backtest: a forecast may not know the future.

Everything from day ``CUT`` onwards is replaced with a violent fake market. Every forecast made up
to and including day ``CUT`` (which only sees closes up to ``CUT - 1``) must stay bit-identical.
"""

import numpy as np
import pytest

from tailrisk.backtest import run_backtest, select
from tailrisk.data import VIX, Book
from tailrisk.models import COLUMNS, MODELS

CUT = 823  # position in the return series; deliberately not on a refit boundary


@pytest.fixture(scope="module")
def runs(prices):
    tampered = prices.copy()
    shocks = np.random.default_rng(9).normal(0, 0.08, tampered.iloc[CUT + 1 :].shape)
    tampered.iloc[CUT + 1 :] *= np.exp(shocks)
    tampered.iloc[CUT + 1 :, tampered.columns.get_loc(VIX)] = 90.0
    # A negative weight, because the Moroccan books are bills to pay.
    weights = {"SPY": 0.5, "TLT": 0.3, "GLD": -0.2}
    book = {"mix": Book("Mix", "test", "USD", weights, "")}
    return tuple(run_backtest({"test": p}, book, n_jobs=1) for p in (prices, tampered))


@pytest.mark.parametrize("model", MODELS)
def test_future_data_never_changes_past_forecasts(runs, prices, model):
    clean, tampered = (select(run, "mix", model)[COLUMNS] for run in runs)
    cut_date = prices.index[CUT + 1]  # returns start one row after prices
    np.testing.assert_array_equal(clean.loc[:cut_date], tampered.loc[:cut_date])
    # The test has teeth: the fake market does change what comes afterwards.
    after = clean.index > cut_date
    assert not np.allclose(clean[after], tampered[after])


def test_es_is_never_below_var(runs):
    clean = runs[0]
    assert (clean["es975"] >= clean["var975"]).all()
    assert (clean["var99"] >= clean["var975"]).all()
