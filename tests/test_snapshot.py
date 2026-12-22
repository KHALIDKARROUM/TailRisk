import numpy as np
import pandas as pd
import pytest

from tailrisk.cli import parse_weights
from tailrisk.data import asset_returns
from tailrisk.snapshot import risk_contributions, stress_replay, take_snapshot


def test_contributions_add_up_and_single_asset_is_all_of_it(prices):
    r = asset_returns(prices)
    shares = risk_contributions(r, {"SPY": 0.5, "TLT": 0.3, "GLD": 0.2})
    assert shares.sum() == pytest.approx(1)
    assert risk_contributions(r, {"SPY": 1.0})["SPY"] == pytest.approx(1)


def test_a_hedge_has_a_negative_contribution():
    x = np.random.default_rng(0).normal(0, 0.01, 500)
    r = pd.DataFrame({"A": x, "B": -x})
    assert risk_contributions(r, {"A": 0.8, "B": 0.2})["B"] < 0


def test_stress_replay_by_hand():
    index = pd.bdate_range("2020-02-03", periods=3)
    row = stress_replay(pd.Series([-0.10, -0.10, 0.05], index=index)).loc["COVID-19 crash"]
    assert row["total_return"] == pytest.approx(0.9 * 0.9 * 1.05 - 1)
    assert row["max_drawdown"] == pytest.approx(0.81 - 1)
    assert row["worst_day"] == pytest.approx(-0.10)


def test_snapshot_is_ordered_and_positive(prices):
    snap = take_snapshot(prices, {"SPY": 0.6, "IEF": 0.4})
    assert snap.as_of == prices.index[-1]
    assert (snap.forecasts > 0).all().all()
    assert (snap.forecasts["es975"] >= snap.forecasts["var975"]).all()


def test_parse_weights():
    assert parse_weights("spy=0.6, TLT=0.4") == {"SPY": 0.6, "TLT": 0.4}
    assert parse_weights("equity") == {"SPY": 1.0}
    for bad in ("SPY", "SPY=x", "SPY=0.5,SPY=0.5"):
        with pytest.raises(SystemExit):
            parse_weights(bad)
