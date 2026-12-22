import numpy as np
import pytest

from tailrisk.data import PORTFOLIOS, VIX, asset_returns, clean_prices, portfolio_returns


def test_portfolio_weights_sum_to_one():
    for weights in PORTFOLIOS.values():
        assert sum(weights.values()) == pytest.approx(1)


def test_portfolio_return_by_hand(prices):
    r = asset_returns(prices)
    mix = portfolio_returns(r, {"SPY": 0.6, "IEF": 0.4})
    assert mix.iloc[5] == pytest.approx(0.6 * r["SPY"].iloc[5] + 0.4 * r["IEF"].iloc[5])


def test_bad_weights_are_rejected(prices):
    r = asset_returns(prices)
    with pytest.raises(ValueError, match="sum to 1"):
        portfolio_returns(r, {"SPY": 0.6})
    with pytest.raises(ValueError, match="unknown assets"):
        portfolio_returns(r, {"DOGE": 1.0})


def test_clean_prices_refuses_corrupt_data(prices):
    hole = prices.copy()
    hole.iloc[10, 0] = np.nan
    with pytest.raises(ValueError, match="missing"):
        clean_prices(hole)
    split = prices.copy()
    split.iloc[400:, 0] /= 4
    with pytest.raises(ValueError, match="implausible"):
        clean_prices(split)


def test_vix_gaps_are_filled_forward_only(prices):
    gap = prices.copy()
    gap.iloc[50, gap.columns.get_loc(VIX)] = np.nan
    assert clean_prices(gap)[VIX].iloc[50] == prices[VIX].iloc[49]
