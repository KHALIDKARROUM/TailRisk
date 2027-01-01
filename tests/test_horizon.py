import numpy as np
import pandas as pd
import pytest
from conftest import simulate_garch

from tailrisk.cli import main
from tailrisk.data import BOOKS, Book
from tailrisk.evaluation import diebold_mariano, kupiec, overlap_test
from tailrisk.garch import GarchParams
from tailrisk.horizon import (
    HORIZONS,
    METHODS,
    direction,
    garch_paths,
    historical_periods,
    log_gains,
    next_periods,
    period_loss,
    position_losses,
    realised_losses,
    run_horizons,
    simulate_gains,
)
from tailrisk.models import COLUMNS

MIX = {"OIL": -0.6, "SHARE": 0.4}
FLAT = GarchParams(omega=1.0, alpha=0.0, gamma=0.0, beta=0.0, nu=8.0, loglik=0.0)


def test_a_bill_and_a_holding_by_hand():
    price = pd.Series([0.50, -0.60, 0.10])  # 100, 150, 60, 66
    bill = realised_losses(log_gains(-price, -1), 2, -1)
    assert bill.tolist() == pytest.approx([60 / 100 - 1, 66 / 150 - 1])
    holding = realised_losses(log_gains(price, 1), 2, 1)
    assert holding.tolist() == pytest.approx([1 - 60 / 100, 1 - 66 / 150])


def test_a_bill_can_cost_more_than_its_value_but_a_holding_cannot():
    total = np.array([-200.0])  # log percent
    assert period_loss(total, -1)[0] > 1 > period_loss(total, 1)[0]
    assert direction({"USD": -0.4, "BRENT": -0.6}) == -1 and direction({"IAM": 1.0}) == 1


def test_steady_markets_follow_the_square_root_of_time():
    shocks = np.random.default_rng(0).standard_normal(5000)
    short, long = simulate_gains(shocks, 1.0, FLAT, [21, 63], np.random.default_rng(1))
    assert short.std() == pytest.approx(np.sqrt(21), rel=0.04)
    assert long.std() == pytest.approx(np.sqrt(63), rel=0.04)


def test_blocks_keep_moves_that_follow_each_other():
    e = np.random.default_rng(2).standard_normal(5000)
    trending = e[1:] + 0.5 * e[:-1]
    spread = [
        simulate_gains(trending, 1.0, FLAT, [63], np.random.default_rng(3), block)[0].std()
        for block in (1, 10)
    ]
    assert spread[1] > 1.2 * spread[0]


def test_no_forecast_knows_the_future():
    gains = simulate_garch(900, seed=4)
    cut = 810  # inside the block that starts at 800
    fake = gains.copy()
    fake[cut:] = np.random.default_rng(5).normal(0, 8, len(fake) - cut)
    for forecast in (
        lambda g: garch_paths(g, 800, 821, -1),
        lambda g: np.stack([historical_periods(g, d, -1, 800) for d in HORIZONS.values()]),
    ):
        clean, tampered = forecast(gains), forecast(fake)
        known = cut - 800 + 1
        np.testing.assert_array_equal(clean[:, :known], tampered[:, :known])
        assert not np.allclose(clean[:, known:], tampered[:, known:])


def two_assets(n):
    """Two linked assets: their daily returns have a correlation of about 0.8."""
    oil, other = simulate_garch(n, seed=6) / 100, simulate_garch(n, seed=7) / 100
    return pd.DataFrame({"OIL": oil, "SHARE": 0.8 * oil + 0.6 * other})


def test_a_mix_is_left_alone_on_every_path():
    assets = two_assets(803)
    mix = position_losses(assets, MIX, 800, 803)
    oil = position_losses(assets, {"OIL": -1.0}, 800, 803)
    share = position_losses(assets, {"SHARE": 1.0}, 800, 803)
    for both, a, b in zip(mix, oil, share, strict=True):
        for j in range(len(HORIZONS)):
            np.testing.assert_allclose(both[j], 0.6 * a[j] + 0.4 * b[j])


def test_linked_assets_stay_linked():
    assets = two_assets(1501)
    expected = assets.corr().iloc[0, 1]
    (oil,) = position_losses(assets, {"OIL": 1.0}, 1500, 1501)
    (share,) = position_losses(assets, {"SHARE": 1.0}, 1500, 1501)
    for a, b in zip(oil, share, strict=True):
        assert np.corrcoef(a, b)[0, 1] == pytest.approx(expected, abs=0.1)


def test_next_periods_never_reads_the_day_it_forecasts():
    table = next_periods(two_assets(801), MIX)
    changed = two_assets(801)
    changed.iloc[-1] = -0.3
    pd.testing.assert_frame_equal(table, next_periods(changed, MIX))
    assert list(table.index) == list(HORIZONS) and list(table.columns) == COLUMNS
    assert (table.loc["90 days"] > table.loc["30 days"]).all()
    assert (table["es975"] >= table["var975"]).all()


def test_overlap_test_allows_long_runs_but_not_a_bad_model():
    p, low, high = overlap_test(49, 4885, 0.01, 63)
    assert p > 0.5 and low < 49 < high
    # Twice too many breaches: proof of a bad model over one day, not over 63.
    assert kupiec(np.arange(4885) < 98, 0.01) < 1e-6
    assert overlap_test(98, 4885, 0.01, 63)[0] > 0.05
    assert overlap_test(340, 4885, 0.01, 63)[0] < 0.001


def test_overlap_test_has_the_right_size():
    rng = np.random.default_rng(8)
    level = np.cumsum(rng.standard_t(6, (400, 2021)), axis=1)
    moves = level[:, 21:] - level[:, :-21]
    counts = (moves > np.quantile(moves, 0.975)).sum(axis=1)
    p = np.array([overlap_test(int(c), 2000, 0.025, 21)[0] for c in counts])
    assert np.mean(p < 0.05) == pytest.approx(0.05, abs=0.035)


def test_overlapping_scores_are_less_conclusive():
    noise = np.random.default_rng(9).normal(0.1, 1, 3000)
    smooth = np.convolve(noise, np.ones(21) / 21, mode="valid")
    zero = np.zeros(len(smooth))
    assert diebold_mariano(smooth, zero, 21)[1] > diebold_mariano(smooth, zero)[1]


def test_run_horizons_scores_every_method(prices):
    dates = prices.index[1:][750:]
    daily = pd.DataFrame({"var99": 0.03, "var975": 0.024, "es975": 0.032}, index=dates)
    forecasts = pd.concat({("us_equity", "ensemble"): daily}, names=["portfolio", "model", "date"])
    table = run_horizons({"us": prices}, forecasts, ["us_equity"], n_jobs=1)
    assert len(table) == len(HORIZONS) * len(METHODS)
    assert table["periods"].unique().tolist() == [len(dates) - 21 + 1, len(dates) - 63 + 1]
    assert table[["var99_p", "var975_p", "fz_loss"]].notna().all().all()
    with pytest.raises(ValueError, match="run the backtest again"):
        run_horizons({"us": prices}, forecasts.iloc[1:], ["us_equity"], n_jobs=1)


def test_run_horizons_refuses_a_mix(prices, monkeypatch):
    mix = Book("Mix", "us", "USD", {"SPY": 0.6, "TLT": 0.4}, "")
    monkeypatch.setitem(BOOKS, "mix", mix)
    with pytest.raises(ValueError, match="mix is a mix: only positions in one asset"):
        run_horizons({"us": prices}, pd.DataFrame(), ["mix"], n_jobs=1)


def test_today_shows_the_track_record(tmp_path, monkeypatch, prices, capsys):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "data").mkdir()
    (tmp_path / "results").mkdir()
    prices.to_parquet("data/us.parquet")
    record = pd.DataFrame(
        {
            "portfolio": "us_equity",
            "method": "gjr_paths",
            "horizon": list(HORIZONS),
            "var99_breach_rate": [0.011, 0.046],
            "var99_p": [0.8, 0.0],
        }
    )
    record.to_csv("results/horizons.csv", index=False)
    main(["today", "SPY=1"])  # the same position as us_equity
    out = capsys.readouterr().out
    assert "1.1%" in out and "4.6%" in out
    assert "Warning: too low in the past over 90 days." in out
    main(["today", "SPY=0.6,TLT=0.4"])
    assert "not tested on this position" in capsys.readouterr().out
