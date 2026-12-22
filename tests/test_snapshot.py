import numpy as np
import pandas as pd
import pytest

from tailrisk.cli import parse_position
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
    oil = pd.DataFrame({"BRENT": [0.50, -0.60, 0.10]}, index=index)  # 100, 150, 60, 66
    held = stress_replay(oil, {"BRENT": 1.0}).loc["COVID-19 crash"]
    assert held.tolist() == pytest.approx([-0.34, -0.40, -0.60])
    # The buyer pays 34% less in the end, whatever happened on the way.
    bill = stress_replay(oil, {"BRENT": -1.0}).loc["COVID-19 crash"]
    assert bill.tolist() == pytest.approx([0.34, -0.50, -0.50])


def test_snapshot_is_ordered_and_positive(prices):
    snap = take_snapshot(prices, {"SPY": 0.6, "IEF": 0.4})
    assert snap.as_of == prices.index[-1]
    assert (snap.forecasts > 0).all().all()
    assert (snap.forecasts["es975"] >= snap.forecasts["var975"]).all()


def test_parse_position():
    assert parse_position("oil_bill") == ("morocco", "MAD", {"BRENT": -1.0})
    assert parse_position("usd=-0.4, BRENT=-0.6") == (
        "morocco",
        "MAD",
        {"USD": -0.4, "BRENT": -0.6},
    )
    assert parse_position("SPY=0.6,TLT=0.4") == ("us", "USD", {"SPY": 0.6, "TLT": 0.4})
    for bad in ("BRENT", "USD=x", "USD=0.5,USD=0.5", "USD=0.5,SPY=0.5", "DOGE=1"):
        with pytest.raises(SystemExit):
            parse_position(bad)
