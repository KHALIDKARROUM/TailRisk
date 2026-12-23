import numpy as np
import pandas as pd
import pytest

from tailrisk.data import (
    BOOKS,
    IAM_DIVIDENDS,
    VIX,
    asset_returns,
    build_morocco,
    clean_prices,
    dirham_dividends,
    portfolio_returns,
)
from tailrisk.sources import parse_rates


def test_book_weights_are_fully_invested():
    for book in BOOKS.values():
        assert sum(abs(w) for w in book.weights.values()) == pytest.approx(1)


def test_a_bill_loses_exactly_what_the_price_gains(prices):
    r = asset_returns(prices)
    pd.testing.assert_series_equal(
        portfolio_returns(r, {"SPY": -1.0}), -r["SPY"], check_names=False
    )


@pytest.fixture
def raw():
    """Five days of sources, small enough to check by hand."""
    days = pd.to_datetime(["2008-05-14", "2008-05-15", "2008-05-16", "2008-05-19", "2008-05-20"])
    return {
        "rates": pd.DataFrame({"EUR": [11.0, 11.0, 11.0, 11.0, 11.0], "USD": 7.0}, index=days),
        "brent": pd.Series([100.0, 110.0, 120.0, 130.0], index=days[[0, 1, 3, 4]]),
        "share": pd.Series([14.0, 14.0, 14.0, 13.0, 13.0], index=days),
        "dividends": pd.Series([11.0], index=days[[3]]),  # in dirhams: exactly one euro
        VIX: pd.Series([17.0] * 5, index=days),
    }


def build(raw):
    return build_morocco(*(raw[k] for k in ("rates", "brent", "share", "dividends", VIX)))


def test_everything_is_converted_to_dirhams(raw):
    out = build(raw)
    assert out["USD"].iloc[0] == 7.0
    assert out["BRENT"].iloc[0] == 700.0
    assert out["IAM"].iloc[0] == 14.0 * 11.0


def test_a_holiday_abroad_repeats_the_last_price_never_the_next(raw):
    assert build(raw)["BRENT"].iloc[2] == 110.0 * 7.0


def test_a_dividend_is_not_a_loss(raw):
    # The share falls by one euro on the day it pays one euro.
    assert build(raw)["IAM"].pct_change().iloc[3] == pytest.approx(0.0)


def test_the_table_stops_when_a_source_stops(raw):
    raw["brent"] = raw["brent"].iloc[:-1]
    assert build(raw).index[-1] == pd.Timestamp("2008-05-19")


def test_a_dividend_on_an_unknown_day_is_refused(raw):
    raw["dividends"].index = [pd.Timestamp("2008-05-17")]
    with pytest.raises(ValueError, match="dividend"):
        build(raw)


def test_known_dividends_do_not_depend_on_what_yahoo_says_today():
    euro = pd.Series([11.0, 11.5], index=pd.to_datetime(["2026-12-21", "2026-12-22"]))
    # The same dividend of 4.78 dirhams, converted at two rates and dated two trading days early.
    lists = [pd.Series([4.78 / rate], index=[pd.Timestamp("2022-09-02")]) for rate in (11.0, 11.5)]
    first, second = (dirham_dividends(x, euro) for x in lists)
    pd.testing.assert_series_equal(first, second)
    assert first[pd.Timestamp("2022-09-06")] == 4.78
    assert len(first) == len(IAM_DIVIDENDS)


def test_a_new_dividend_is_used_and_announced():
    euro = pd.Series([11.0], index=pd.to_datetime(["2027-10-01"]))
    reported = pd.Series([0.5], index=pd.to_datetime(["2027-09-02"]))
    with pytest.warns(UserWarning, match="2027-09-02"):
        assert dirham_dividends(reported, euro)[pd.Timestamp("2027-09-02")] == pytest.approx(5.5)


def test_rates_are_read_without_the_disclaimer():
    text = (
        "Currency,ISO Code,UIC Code,Rate,Rate convention,Reference date (CET)\n"
        "Moroccan Dirham,MAD,084,11.05,Foreign currency amount for 1 Euro.,2026-12-22\n"
        "Moroccan Dirham,MAD,084,11.08,Foreign currency amount for 1 Euro.,2026-12-21\n"
        "\n# DISCLAIMER\n# Rates, indicative, only\n"
    )
    assert parse_rates(text).tolist() == [11.08, 11.05]
    with pytest.raises(ValueError, match="dirham"):
        parse_rates(text.replace("MAD", "TND"))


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
