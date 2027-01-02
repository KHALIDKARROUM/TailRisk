"""The page in the browser must say what the command line says, and only to this computer."""

import http.client
import json
import os
import threading
from concurrent.futures import Future, ThreadPoolExecutor
from concurrent.futures.process import BrokenProcessPool

import pytest

from tailrisk import app, data
from tailrisk.data import BOOKS
from tailrisk.snapshot import take_snapshot


@pytest.fixture
def folder(tmp_path, monkeypatch, prices):
    (tmp_path / "data").mkdir()
    prices.to_parquet(tmp_path / "data/us.parquet")
    monkeypatch.chdir(tmp_path)
    return tmp_path


@pytest.fixture
def call(folder):
    pool = ThreadPoolExecutor(1)
    desk = app.Desk(lambda: pool)
    server = app.Server(0, desk)
    threading.Thread(target=server.serve_forever, daemon=True).start()

    def call(path, method="GET", host=None, **headers):
        link = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=60)
        headers["Host"] = host or f"127.0.0.1:{server.server_port}"
        link.request(method, path, headers=headers)
        answer = link.getresponse()
        body = answer.read().decode()
        is_json = answer.headers["Content-Type"].startswith("application/json")
        return answer.status, json.loads(body) if is_json else body

    yield call
    server.shutdown()
    server.server_close()
    pool.shutdown(cancel_futures=True)


def test_the_page_gets_the_figures_of_the_command_line(call, prices):
    code, shown = call("/api/risk?position=us_equity")
    assert code == 200
    snap = take_snapshot(prices, BOOKS["us_equity"].weights)
    ensemble = next(m for m in shown["models"] if m["name"] == "Ensemble")
    for column, value in snap.forecasts.loc["ensemble"].items():
        assert ensemble[column] == pytest.approx(value, rel=1e-6)
    for row in shown["periods"]:
        assert row["var99"] == pytest.approx(snap.periods.loc[row["name"], "var99"], rel=1e-6)
    assert shown["as_of"] == f"{prices.index[-1]:%Y-%m-%d}"
    assert shown["currency"] == "USD" and not shown["bill"]
    assert len(shown["dates"]) == len(shown["gains"]) == len(shown["prices"][0]["values"])
    assert shown["prices"][0]["values"][-1] == pytest.approx(prices["SPY"].iloc[-1], abs=1e-4)


def test_the_past_tests_are_shown_for_tested_positions_only(folder, monkeypatch):
    (folder / "results").mkdir(exist_ok=True)
    (folder / "results/summary.csv").write_text(
        "portfolio,model,days,breaches,expected,kupiec_p\nus_equity,ensemble,4885,80,48.85,0.001\n"
    )
    (folder / "results/horizons.csv").write_text(
        "portfolio,method,horizon,var99_breach_rate,var99_p\n"
        "us_equity,gjr_paths,30 days,0.024,0.01\nus_equity,gjr_paths,90 days,0.011,0.8\n"
    )
    tested = app.measure("us_equity")
    assert tested["daily_record"] == {
        "breaches": 80,
        "expected": 48.85,
        "days": 4885,
        "too_low": True,
    }
    assert [(p["broken"], p["too_low"]) for p in tested["periods"]] == [
        (0.024, True),
        (0.011, False),
    ]
    mix = app.measure("SPY=-0.5,GLD=-0.5")
    assert mix["bill"] and mix["daily_record"] is None
    assert [(p["broken"], p["too_low"]) for p in mix["periods"]] == [(None, False)] * 2
    assert sum(c["share"] for c in mix["contributions"]) == pytest.approx(1)


def test_status_says_which_prices_are_missing(call, prices):
    code, status = call("/api/status")
    assert code == 200
    assert [book["id"] for book in status["books"]] == list(BOOKS)
    assert status["markets"]["morocco"] is None
    us = status["markets"]["us"]
    assert us == {"as_of": f"{prices.index[-1]:%Y-%m-%d}", "old": True}


@pytest.mark.parametrize(
    ("position", "message"),
    [
        ("DOGE=1", "one market only"),
        ("nonsense", "cannot read"),
        ("dollar_bill", "no morocco prices"),
        ("SPY=0.5", "weights must sum to 1"),
    ],
)
def test_a_bad_request_is_explained(call, position, message):
    code, answer = call(f"/api/risk?position={position}")
    assert code == 400 and message in answer["error"]


def test_other_web_sites_are_refused(call, monkeypatch):
    monkeypatch.setattr(app, "update_prices", lambda: pytest.fail("must not run"))
    assert call("/api/status", host="evil.example")[0] == 403
    assert call("/api/update", "POST")[0] == 403
    assert call("/api/update", "POST", host="evil.example", **{"X-TailRisk": "1"})[0] == 403
    assert call("/api/update")[0] == 404


@pytest.mark.parametrize(
    ("saved", "what_is_left"),
    [(True, "The prices saved earlier are kept."), (False, "No prices are saved yet.")],
)
def test_an_update_reports_each_market(call, folder, monkeypatch, prices, saved, what_is_left):
    def down(_):
        raise data.SourceError("Yahoo Finance did not answer in time")

    if not saved:
        (folder / "data/us.parquet").unlink()
    monkeypatch.setattr(data, "_download_morocco", lambda _: prices)
    monkeypatch.setattr(data, "_download_us", down)
    code, lines = call("/api/update", "POST", **{"X-TailRisk": "1"})
    assert code == 200
    assert lines == [
        {"ok": True, "text": f"Morocco: updated to {prices.index[-1]:%d %b %Y}."},
        {
            "ok": False,
            "text": "United States: not updated. Yahoo Finance did not answer in time. "
            + what_is_left,
        },
    ]


class Pool:
    """Works at once, or fails like a pool whose worker crashes: then it refuses all work."""

    def __init__(self, crashes=False):
        self.crashes, self.broken = crashes, False

    def submit(self, task, *args):
        if self.broken:
            raise BrokenProcessPool("a worker died")
        job, self.broken = Future(), self.crashes
        if self.crashes:
            job.set_exception(BrokenProcessPool("a worker died"))
        else:
            job.set_result(task(*args))
        return job


@pytest.fixture
def measured(folder, monkeypatch):
    """The positions that were really calculated, in order."""
    asked = []

    def measure(position):
        asked.append(position)
        return {"position": position}

    monkeypatch.setattr(app, "measure", measure)
    return asked


def test_the_position_asked_for_comes_first_and_only_once(measured):
    desk = app.Desk(Pool)
    for _ in range(3):
        assert desk.risk("SPY=0.5,GLD=0.5") == {"position": "SPY=0.5,GLD=0.5"}
    assert measured == ["SPY=0.5,GLD=0.5", "us_equity"]  # the other positions have no prices


def test_figures_are_kept_for_the_next_visit_until_something_changes(folder, measured):
    for _ in range(2):
        assert app.Desk(Pool).risk("us_equity") == {"position": "us_equity"}
    assert len(measured) == 1

    (folder / "results").mkdir()
    for changed in ("data/us.parquet", "results/horizons.csv"):
        path, before = folder / changed, len(measured)
        path.touch()
        os.utime(path, ns=(path.stat().st_atime_ns, path.stat().st_mtime_ns + 10**9))
        app.Desk(Pool).risk("us_equity")
        assert len(measured) == before + 1

    (folder / "data/app/us_equity.json").write_text('{"key": ')  # stopped while writing
    assert app.Desk(Pool).risk("us_equity") == {"position": "us_equity"}
    assert len(measured) == 4


def test_figures_are_shown_even_if_they_cannot_be_kept(folder, measured):
    (folder / "data/app").write_text("a file where the folder should be")
    assert app.Desk(Pool).risk("us_equity") == {"position": "us_equity"}


def test_a_crashed_worker_is_replaced_once(measured):
    pools = iter([Pool(crashes=True), Pool()])
    assert app.Desk(lambda: next(pools)).risk("SPY=1") == {"position": "SPY=1"}
    pools = iter([Pool(crashes=True), Pool(crashes=True)])
    with pytest.raises(BrokenProcessPool):
        app.Desk(lambda: next(pools)).risk("GLD=1")
