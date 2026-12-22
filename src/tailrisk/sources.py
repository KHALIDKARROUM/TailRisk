"""Where the raw data comes from. Nothing here is modelled, only downloaded and parsed.

- Bank of Italy: official daily dirham rates against the euro and the dollar, since 2004.
- US Energy Information Administration, through FRED: Brent spot price in dollars.
- Yahoo Finance: Maroc Telecom in Paris, US funds and the VIX.

Yahoo's own dirham rates are *not* used. The daily moves of its dollar rate have a standard
deviation of 1.6%, against 0.4% for the official rate, and do not follow the euro-dollar rate.
"""

from __future__ import annotations

import io
import json
import ssl
import time
from urllib.error import URLError
from urllib.parse import quote, urlencode
from urllib.request import Request, urlopen

import certifi
import numpy as np
import pandas as pd

RATES_URL = "https://tassidicambio.bancaditalia.it/terzevalute-wf-web/rest/v1.0/dailyTimeSeries"
BRENT_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv"
YAHOO_URL = "https://query1.finance.yahoo.com/v8/finance/chart/"


def _get(url: str, query: dict[str, str | int], headers: dict[str, str] | None = None) -> str:
    # certifi: Windows may not know the Bank of Italy's certificate authority yet.
    context = ssl.create_default_context(cafile=certifi.where())
    request = Request(f"{url}?{urlencode(query)}", headers=headers or {})
    for attempt in range(3):
        try:
            with urlopen(request, timeout=30, context=context) as response:
                return response.read().decode("utf-8")
        except (URLError, TimeoutError):
            if attempt == 2:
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
        columns[currency] = parse_rates(_get(RATES_URL, query, {"Accept": "text/csv"}))
    return pd.DataFrame(columns).dropna()


def brent_spot(start: str, end: pd.Timestamp) -> pd.Series:
    """Dollars per barrel. Published with a delay of a few days."""
    query = {"id": "DCOILBRENTEU", "cosd": start, "coed": f"{end - pd.Timedelta(days=1):%Y-%m-%d}"}
    frame = pd.read_csv(io.StringIO(_get(BRENT_URL, query)), na_values=".", parse_dates=[0])
    return frame.set_index(frame.columns[0]).iloc[:, 0].dropna().astype(float)


def yahoo(ticker: str, start: str, end: pd.Timestamp) -> tuple[pd.DataFrame, pd.Series]:
    """Daily ``close`` and ``adjusted`` close, and the dividends paid."""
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
