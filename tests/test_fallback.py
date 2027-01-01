"""One source down must never cost more than what depends on it."""

import pandas as pd
import pytest

from tailrisk import data
from tailrisk.cli import main
from tailrisk.data import download_markets, load_markets
from tailrisk.sources import SourceError


def fails(message):
    def source(*_):
        raise SourceError(message)

    return source


@pytest.fixture
def folder(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    return tmp_path


def test_the_mirror_replaces_the_bank_of_italy_and_says_so(monkeypatch):
    copy = pd.DataFrame({"EUR": [11.0], "USD": [10.0]})
    monkeypatch.setattr(data, "dirham_rates", fails("the bank is down"))
    monkeypatch.setattr(data, "mirrored_rates", lambda *_: copy)
    with pytest.warns(UserWarning, match=r"the bank is down\. .*Frankfurter"):
        assert data._official_rates(pd.Timestamp("2026-12-22")) is copy


def test_the_mirror_is_not_used_when_the_bank_answers(monkeypatch):
    rates = pd.DataFrame({"EUR": [11.0], "USD": [10.0]})
    monkeypatch.setattr(data, "dirham_rates", lambda *_: rates)
    monkeypatch.setattr(data, "mirrored_rates", fails("must not be called"))
    assert data._official_rates(pd.Timestamp("2026-12-22")) is rates


def test_both_names_are_given_when_the_mirror_is_down_too(monkeypatch):
    monkeypatch.setattr(data, "dirham_rates", fails("the bank is down"))
    monkeypatch.setattr(data, "mirrored_rates", fails("so is the copy"))
    with pytest.raises(SourceError, match="the bank is down, and so is the copy"):
        data._official_rates(pd.Timestamp("2026-12-22"))


@pytest.mark.parametrize(("down", "up"), [("morocco", "us"), ("us", "morocco")])
def test_a_failed_market_keeps_its_old_prices_and_spares_the_other(
    folder, monkeypatch, prices, down, up
):
    for name in data.MARKETS:
        monkeypatch.setattr(data, f"_download_{name}", lambda _: prices.iloc[:-50])
    assert download_markets()[1] == {}

    monkeypatch.setattr(data, f"_download_{down}", fails("down"))
    monkeypatch.setattr(data, f"_download_{up}", lambda _: prices)
    updated, failed = download_markets()
    assert list(updated) == [up] and failed == {down: "down"}
    saved = load_markets()
    assert len(saved[up]) == len(prices) and len(saved[down]) == len(prices) - 50


def test_bad_prices_never_replace_good_ones(folder, monkeypatch, prices):
    split = prices.copy()
    split.iloc[400:, 0] /= 4
    monkeypatch.setattr(data, "_download_morocco", lambda _: prices)
    monkeypatch.setattr(data, "_download_us", lambda _: prices)
    download_markets()
    monkeypatch.setattr(data, "_download_us", lambda _: split)
    updated, failed = download_markets()
    assert list(updated) == ["morocco"] and "implausible" in failed["us"]
    pd.testing.assert_frame_equal(
        load_markets(["us"])["us"], prices, check_freq=False, check_names=False
    )


def test_data_command_explains_a_failure_and_exits_with_an_error(
    folder, monkeypatch, prices, capsys
):
    monkeypatch.setattr(data, "_download_morocco", fails("FRED is down"))
    monkeypatch.setattr(data, "_download_us", lambda _: prices)
    with pytest.raises(SystemExit, match=r"morocco .*FRED is down\. No prices were saved earlier"):
        main(["data"])
    assert "us       900 days" in capsys.readouterr().out

    prices.to_parquet(folder / "data/morocco.parquet")
    with pytest.raises(SystemExit, match=rf"are kept, to {prices.index[-1]:%Y-%m-%d}"):
        main(["data"])


def test_data_command_prints_warnings_as_notes(folder, monkeypatch, prices, capsys):
    def download(_):
        data.warnings.warn("the copy was used", stacklevel=2)
        return prices

    monkeypatch.setattr(data, "_download_morocco", download)
    monkeypatch.setattr(data, "_download_us", lambda _: prices)
    main(["data"])
    assert capsys.readouterr().err == "note: the copy was used\n"


def test_today_needs_only_its_own_market_and_flags_old_prices(folder, prices, capsys):
    (folder / "data").mkdir()
    prices.to_parquet(folder / "data/us.parquet")
    main(["today", "us_equity"])
    out = capsys.readouterr().out
    assert "Ensemble" in out and "days old" in out
    with pytest.raises(SystemExit, match="no morocco prices"):
        main(["today", "dollar_bill"])
