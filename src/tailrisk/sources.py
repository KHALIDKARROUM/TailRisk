"""Where the raw data comes from. Nothing here is modelled, only downloaded and parsed.

- Bank of Italy: official daily dirham rates against the euro and the dollar, since 2004.
- Frankfurter: a copy of the same Bank of Italy rates, used only when the bank's server is down.
- US Energy Information Administration, through FRED: Brent spot price in dollars.
- Yahoo Finance: Maroc Telecom in Paris, US funds and the VIX.

Yahoo's own dirham rates are *not* used. The daily moves of its dollar rate have a standard
deviation of 1.6%, against 0.4% for the official rate, and do not follow the euro-dollar rate.

Every failure, from a dead server to an unreadable answer, is raised as a ``SourceError``.
"""

from __future__ import annotations

import io
import json
import ssl
import time
from collections.abc import Iterator
from contextlib import contextmanager
from http.client import HTTPException
from urllib.error import HTTPError
from urllib.parse import quote, urlencode
from urllib.request import Request, urlopen

import certifi
import numpy as np
import pandas as pd

RATES_URL = "https://tassidicambio.bancaditalia.it/terzevalute-wf-web/rest/v1.0/dailyTimeSeries"
RATES_MIRROR_URL = "https://api.frankfurter.dev/v2/rates.csv"
BRENT_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv"
YAHOO_URL = "https://query1.finance.yahoo.com/v8/finance/chart/"
PATIENCE = 30  # seconds after which a failing source is not tried again


class SourceError(Exception):
    """A source is down or unreadable. The message is meant for the person running the command."""


@contextmanager
def _reading(source: str) -> Iterator[None]:
    """Say in one sentence which source failed, and how."""
    try:
        yield
    except HTTPError as error:
        raise SourceError(f"{source} answered with error {error.code}") from error
    except (OSError, HTTPException) as error:
        reason = getattr(error, "reason", error)  # urllib hides the real cause in ``reason``
        if isinstance(reason, TimeoutError):
            raise SourceError(f"{source} did not answer in time") from error
        raise SourceError(f"{source} could not be reached ({reason})") from error
    except (LookupError, TypeError, ValueError) as error:
        raise SourceError(f"{source} sent an answer that could not be read ({error})") from error


def _get(url: str, query: dict[str, str | int], headers: dict[str, str] | None = None) -> str:
    # certifi: Windows may not know the Bank of Italy's certificate authority yet.
    context = ssl.create_default_context(cafile=certifi.where())
    request = Request(f"{url}?{urlencode(query)}", headers=headers or {})
    started = time.monotonic()
    for attempt in range(3):
        try:
            with urlopen(request, timeout=30, context=context) as response:
                return response.read().decode("utf-8")
        except (OSError, HTTPException):
            if attempt == 2 or time.monotonic() - started > PATIENCE:
                raise
            time.sleep(2 ** (attempt + 1))
    raise AssertionError("unreachable")


def parse_rates(text: str) -> pd.Series:
    """Dirhams per unit of foreign currency. Lines starting with # are the bank's disclaimer."""
    rows = "\n".join(x for x in text.splitlines() if x.strip() and not x.startswith("#"))
    frame = pd.read_csv(io.StringIO(rows))
    if set(frame["ISO Code"]) != {"MAD"}:
        raise ValueError("expected dirham rates only")
    dates = pd.to_datetime(frame["Reference date (CET)"])
    return pd.Series(frame["Rate"].to_numpy(float), index=dates).sort_index()


def dirham_rates(start: str, end: pd.Timestamp) -> pd.DataFrame:
    """Dirhams per euro and per dollar. ``end`` is exclusive."""
    columns = {}
    for currency in ("EUR", "USD"):
        query = {
            "startDate": start,
            "endDate": f"{end - pd.Timedelta(days=1):%Y-%m-%d}",
            "baseCurrencyIsoCode": "MAD",
            "currencyIsoCode": currency,
            "lang": "en",
        }
        with _reading("the Bank of Italy (dirham rates)"):
            columns[currency] = parse_rates(_get(RATES_URL, query, {"Accept": "text/csv"}))
    return pd.DataFrame(columns).dropna()


def parse_mirror(text: str) -> pd.DataFrame:
    """Dirhams per euro and per dollar, from the dirhams and dollars that one euro buys."""
    rows = pd.read_csv(io.StringIO(text), parse_dates=["date"])
    per_euro = rows.pivot(index="date", columns="quote", values="rate")
    dirhams = per_euro["MAD"]
    return pd.DataFrame({"EUR": dirhams, "USD": dirhams / per_euro["USD"]}).dropna()


def mirrored_rates(start: str, end: pd.Timestamp) -> pd.DataFrame:
    """The Bank of Italy's rates, as republished by Frankfurter. ``end`` is exclusive."""
    query = {
        "from": start,
        "to": f"{end - pd.Timedelta(days=1):%Y-%m-%d}",
        "base": "EUR",
        "quotes": "MAD,USD",
        "providers": "BDI",  # Banca d'Italia only: by default Frankfurter averages central banks
    }
    with _reading("Frankfurter (copy of the dirham rates)"):
        return parse_mirror(_get(RATES_MIRROR_URL, query))


def brent_spot(start: str, end: pd.Timestamp) -> pd.Series:
    """Dollars per barrel. Published with a delay of a few days."""
    query = {"id": "DCOILBRENTEU", "cosd": start, "coed": f"{end - pd.Timedelta(days=1):%Y-%m-%d}"}
    with _reading("FRED (Brent price)"):
        text = io.StringIO(_get(BRENT_URL, query))
        frame = pd.read_csv(text, na_values=".", parse_dates=[0], date_format="%Y-%m-%d")
        brent = frame.set_index(frame.columns[0]).iloc[:, 0].dropna().astype(float)
        if brent.empty:
            raise ValueError("no price in it")
        return brent


def yahoo(ticker: str, start: str, end: pd.Timestamp) -> tuple[pd.DataFrame, pd.Series]:
    """Daily ``close`` and ``adjusted`` close, and the dividends paid."""
    with _reading(f"Yahoo Finance ({ticker})"):
        return _yahoo(ticker, start, end)


def _yahoo(ticker: str, start: str, end: pd.Timestamp) -> tuple[pd.DataFrame, pd.Series]:
    query = {
        "period1": int(pd.Timestamp(start, tz="UTC").timestamp()),
        "period2": int(end.tz_localize("UTC").timestamp()),
        "interval": "1d",
        "events": "div",
    }
    # Yahoo refuses Python's default user agent; FRED never answers anything else.
    text = _get(YAHOO_URL + quote(ticker), query, {"User-Agent": "Mozilla/5.0"})
    result = json.loads(text)["chart"]["result"][0]
    # Timestamps mark the session open in UTC; shift to exchange time before taking the date.
    offset = result["meta"]["gmtoffset"]

    def day(seconds: list[int]) -> pd.DatetimeIndex:
        return pd.to_datetime(np.array(seconds, dtype="int64") + offset, unit="s").normalize()

    prices = pd.DataFrame(
        {
            "close": result["indicators"]["quote"][0]["close"],
            "adjusted": result["indicators"]["adjclose"][0]["adjclose"],
        },
        index=day(result["timestamp"]),
        dtype=float,
    )
    paid = list(result.get("events", {}).get("dividends", {}).values())
    dividends = pd.Series([d["amount"] for d in paid], index=day([d["date"] for d in paid]))
    return prices, dividends.astype(float).sort_index()
