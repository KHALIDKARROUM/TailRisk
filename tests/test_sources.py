import io
from urllib.error import HTTPError, URLError

import pandas as pd
import pytest

from tailrisk import sources
from tailrisk.sources import SourceError, brent_spot, dirham_rates, parse_mirror, yahoo

END = pd.Timestamp("2026-12-22")
BRENT = "observation_date,DCOILBRENTEU\n2026-12-17,61.5\n2026-12-18,.\n2026-12-21,62.5\n"


@pytest.fixture
def server(monkeypatch):
    """A fake network: each request gets the next answer, the last one being repeated."""

    def start(*answers, seconds_per_request=0):
        calls, clock = [], [0.0]

        def urlopen(request, **_):
            calls.append(request.full_url)
            clock[0] += seconds_per_request
            answer = answers[min(len(calls), len(answers)) - 1]
            if isinstance(answer, Exception):
                raise answer
            return io.BytesIO(answer.encode())

        monkeypatch.setattr(sources, "urlopen", urlopen)
        monkeypatch.setattr(sources.time, "sleep", lambda _: None)
        monkeypatch.setattr(sources.time, "monotonic", lambda: clock[0])
        return calls

    return start


def http_error(code):
    return HTTPError("https://example.test", code, "", {}, None)


@pytest.mark.parametrize(
    ("answer", "message"),
    [
        (TimeoutError(), "did not answer in time"),
        (URLError(TimeoutError()), "did not answer in time"),
        (URLError("no such host"), r"could not be reached \(no such host\)"),
        (ConnectionResetError("cut off"), r"could not be reached \(cut off\)"),
        (http_error(503), "answered with error 503"),
        ("<html>\n<p>Down, for maintenance</p>\n</html>", "could not be read"),
        ("", "could not be read"),
    ],
)
def test_every_failure_names_the_source(server, answer, message):
    server(answer)
    with pytest.raises(SourceError, match=rf"^the Bank of Italy .*{message}"):
        dirham_rates("2026-12-01", END)
    with pytest.raises(SourceError, match=rf"^FRED .*{message}"):
        brent_spot("2026-12-01", END)
    with pytest.raises(SourceError, match=rf"^Yahoo Finance \(IAM.PA\) .*{message}"):
        yahoo("IAM.PA", "2026-12-01", END)


def test_an_answer_without_prices_is_a_failure(server):
    server("observation_date,DCOILBRENTEU\n")
    with pytest.raises(SourceError, match="no price"):
        brent_spot("2026-12-01", END)
    server('{"chart": {"result": null, "error": {"code": "Not Found"}}}')
    with pytest.raises(SourceError, match="could not be read"):
        yahoo("IAM.PA", "2026-12-01", END)


def test_a_short_failure_is_tried_again(server):
    calls = server(http_error(503), http_error(503), BRENT)
    assert brent_spot("2026-12-01", END).tolist() == [61.5, 62.5]
    assert len(calls) == 3


def test_a_source_that_hangs_is_not_tried_three_times(server):
    calls = server(TimeoutError(), seconds_per_request=20)
    with pytest.raises(SourceError):
        brent_spot("2026-12-01", END)
    assert len(calls) == 2


def test_the_mirror_gives_dirhams_per_euro_and_per_dollar():
    rates = parse_mirror(
        "date,base,quote,rate\n"
        "2026-12-18,EUR,MAD,11.0\n2026-12-18,EUR,USD,1.1\n"
        "2026-12-21,EUR,MAD,11.1\n"  # no dollar that day: the day is dropped
    )
    assert rates.index.tolist() == [pd.Timestamp("2026-12-18")]
    assert rates["EUR"].item() == 11.0
    assert rates["USD"].item() == pytest.approx(10.0)


def test_the_mirror_is_asked_for_the_bank_of_italy_only(server):
    calls = server("date,base,quote,rate\n2026-12-21,EUR,MAD,11.0\n2026-12-21,EUR,USD,1.1\n")
    sources.mirrored_rates("2026-12-01", END)
    assert "providers=BDI" in calls[0] and "to=2026-12-21" in calls[0]
