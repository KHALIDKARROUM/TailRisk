"""What is measured, and the clean price tables it is measured on.

Two markets, each with its own calendar: Morocco in dirhams, and the United States in dollars as a
reference. Raw prices are cached under ``data/`` and are deliberately not committed: they are free
to use but not ours to redistribute. ``tailrisk data`` rebuilds the cache, one market at a time: a
source that is down never costs the other market, nor the prices saved earlier.
"""

from __future__ import annotations

import warnings
from collections.abc import Iterable, Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from tailrisk.sources import SourceError, brent_spot, dirham_rates, mirrored_rates, yahoo

MOROCCO_ASSETS: dict[str, str] = {
    "USD": "US dollar, in dirhams",
    "BRENT": "Brent crude oil, in dirhams",
    "IAM": "Maroc Telecom shares with dividends, in dirhams",
}
US_ASSETS: dict[str, str] = {
    "SPY": "US equities",
    "EFA": "Developed ex-US equities",
    "EEM": "Emerging-market equities",
    "IEF": "US Treasuries 7-10y",
    "TLT": "US Treasuries 20y+",
    "LQD": "Investment-grade credit",
    "GLD": "Gold",
    "VNQ": "US real estate",
}
VIX = "^VIX"
MOROCCO_START = "2004-12-13"  # Maroc Telecom's first day in Paris
US_START = "2004-11-18"  # first day on which every fund above trades


@dataclass(frozen=True)
class Book:
    """A position to measure. A weight of -1 is a bill to pay: it loses when the price rises."""

    label: str
    market: str
    currency: str
    weights: Mapping[str, float]
    meaning: str


BOOKS: dict[str, Book] = {
    "dollar_bill": Book(
        "Dollar bill",
        "morocco",
        "MAD",
        {"USD": -1.0},
        "A Moroccan company has to pay in dollars. It loses when the dollar rises against the "
        "dirham.",
    ),
    "oil_bill": Book(
        "Oil bill",
        "morocco",
        "MAD",
        {"BRENT": -1.0},
        "A Moroccan company has to buy Brent oil. It loses when the price rises in dirhams.",
    ),
    "maroc_telecom": Book(
        "Maroc Telecom",
        "morocco",
        "MAD",
        {"IAM": 1.0},
        "An investor holds Maroc Telecom shares, dividends included. Prices come from the Paris "
        "listing, which trades very little today.",
    ),
    "us_equity": Book(
        "US equity (reference)",
        "us",
        "USD",
        {"SPY": 1.0},
        "An investor holds the S&P 500. The best-studied market, as a point of comparison.",
    ),
}

CACHE = Path("data")
MARKETS = ("morocco", "us")
MAX_GAP = 6  # the longest hole in the official Brent series, in March 2005
MAX_MOVE = {"BRENT": 0.60}  # spot Brent really moved by 47% and 51% on 21 and 22 April 2020
DEFAULT_MAX_MOVE = 0.35

# Maroc Telecom: first day the share traded in Paris without the dividend, and dirhams per share.
# Yahoo's own list is not used. It converts every past dividend at today's euro rate, so the amounts
# change every day, and since 2021 its dates come two trading days before the price really falls.
IAM_DIVIDENDS: dict[str, float] = {
    "2005-05-04": 5.00,
    "2006-05-02": 6.96,
    "2006-06-13": 4.00,  # no trade on the official date, 12 June
    "2007-05-15": 7.88,
    "2008-05-19": 9.20,
    "2009-05-25": 10.83,
    "2010-05-24": 10.31,
    "2011-05-20": 10.58,
    "2012-05-22": 9.26,
    "2013-05-23": 7.40,
    "2014-05-26": 6.00,  # no trade on the official date, 23 May
    "2015-05-22": 6.90,
    "2016-05-24": 6.36,
    "2017-05-24": 6.36,
    "2018-05-25": 6.48,
    "2019-05-24": 6.83,
    "2020-08-03": 5.54,
    "2021-09-06": 4.01,
    "2022-09-06": 4.78,
    "2023-09-06": 2.19,
    "2024-09-03": 4.20,
    "2025-09-01": 1.43,
    "2026-09-04": 4.00,  # date read from the price: published sources disagree
}


def dirham_dividends(reported: pd.Series, euro: pd.Series) -> pd.Series:
    """The dividends above, plus any newer one that Yahoo reports, at the latest euro rate."""
    known = pd.Series(IAM_DIVIDENDS)
    known.index = pd.to_datetime(known.index)
    is_new = [abs(known.index - day).min() > pd.Timedelta(days=7) for day in reported.index]
    new = reported[is_new]
    if len(new):
        days = ", ".join(f"{d:%Y-%m-%d}" for d in new.index)
        warnings.warn(f"add this Maroc Telecom dividend to IAM_DIVIDENDS: {days}", stacklevel=2)
    return pd.concat([known, new * euro.iloc[-1]]).sort_index()


def build_morocco(
    rates: pd.DataFrame,
    brent: pd.Series,
    share: pd.Series,
    dividends: pd.Series,
    vix: pd.Series,
) -> pd.DataFrame:
    """Everything in dirhams, on the days with an official dirham rate. Shares are in euros.

    Other markets close on different holidays. Their last price is carried *forward*, so no future
    value is ever used. The table stops on the last day that every source covers.
    """
    last = min(s.index[-1] for s in (rates, brent, share, vix))
    days = rates.loc[share.index[0] : last].index

    def on_days(s: pd.Series) -> pd.Series:
        return s.reindex(days.union(s.index)).ffill(limit=MAX_GAP).reindex(days)

    euro, dollar = rates["EUR"].loc[days], rates["USD"].loc[days]
    price = on_days(share)
    dividends = dividends.loc[days[0] : days[-1]]
    if not dividends.index.isin(days).all():
        raise ValueError("a dividend falls on a day without a dirham rate")
    paid = dividends.reindex(days).fillna(0.0) / euro
    growth = (price + paid) / price.shift(1) * euro / euro.shift(1)
    first = price.iloc[0] * euro.iloc[0]
    return pd.DataFrame(
        {
            "USD": dollar,
            "BRENT": on_days(brent) * dollar,
            "IAM": first * growth.fillna(1.0).cumprod(),
            VIX: on_days(vix),
        }
    ).rename_axis("date")


def clean_prices(prices: pd.DataFrame) -> pd.DataFrame:
    """Keep trading days and refuse data with holes, duplicates or bad ticks.

    The VIX may be missing on a few days when the assets trade; it is carried *forward* only, so no
    future value is ever used.
    """
    prices = prices.sort_index()
    if prices.index.has_duplicates:
        raise ValueError("duplicate dates in price data")
    assets = [c for c in prices.columns if c != VIX]
    prices = prices.dropna(subset=assets, how="all")
    if VIX in prices:
        prices[VIX] = prices[VIX].ffill()
    missing = prices.isna().sum()
    if missing.any():
        raise ValueError(f"missing prices: {missing[missing > 0].to_dict()}")
    if (prices <= 0).any().any():
        raise ValueError("non-positive prices")
    jumps = prices[assets].pct_change().abs().max()
    limits = pd.Series({a: MAX_MOVE.get(a, DEFAULT_MAX_MOVE) for a in assets})
    if (jumps > limits).any():
        raise ValueError(f"implausible one-day moves: {jumps[jumps > limits].to_dict()}")
    return prices


def _official_rates(stop: pd.Timestamp) -> pd.DataFrame:
    """The Bank of Italy's dirham rates, from a copy of them when its own server is down."""
    try:
        return dirham_rates(MOROCCO_START, stop)
    except SourceError as down:
        try:
            rates = mirrored_rates(MOROCCO_START, stop)
        except SourceError as also_down:
            raise SourceError(f"{down}, and {also_down}") from also_down
        warnings.warn(f"{down}. Its rates were read from Frankfurter instead.", stacklevel=2)
        return rates


def _download_morocco(stop: pd.Timestamp) -> pd.DataFrame:
    with ThreadPoolExecutor(max_workers=4) as pool:
        rates = pool.submit(_official_rates, stop)
        brent = pool.submit(brent_spot, MOROCCO_START, stop)
        telecom = pool.submit(yahoo, "IAM.PA", MOROCCO_START, stop)
        vix = pool.submit(yahoo, VIX, MOROCCO_START, stop)
    share, dividends = telecom.result()
    return build_morocco(
        rates.result(),
        brent.result(),
        share["close"].dropna(),
        dirham_dividends(dividends, rates.result()["EUR"]),
        vix.result()[0]["close"].dropna(),
    )


def _download_us(stop: pd.Timestamp) -> pd.DataFrame:
    with ThreadPoolExecutor(max_workers=3) as pool:
        frames = pool.map(lambda t: yahoo(t, US_START, stop)[0]["adjusted"], [*US_ASSETS, VIX])
        return pd.concat(dict(zip([*US_ASSETS, VIX], frames, strict=True)), axis=1)


def download_markets(
    end: str | None = None, cache: Path = CACHE
) -> tuple[dict[str, pd.DataFrame], dict[str, str]]:
    """Download, validate and cache each market. ``end`` is exclusive.

    ``end`` defaults to today, so a session still in progress is never included. Returns the new
    prices, and for each market that could not be updated, the reason. Its file is left untouched.
    """
    stop = pd.Timestamp(end) if end else pd.Timestamp.now("America/New_York").tz_localize(None)
    stop = stop.normalize()
    cache.mkdir(parents=True, exist_ok=True)
    updated, failed = {}, {}
    for name, download in zip(MARKETS, (_download_morocco, _download_us), strict=True):
        try:
            prices = clean_prices(download(stop)).rename_axis("date")
        except (SourceError, ValueError) as error:
            failed[name] = str(error)
        else:
            prices.to_parquet(cache / f"{name}.parquet")
            updated[name] = prices
    return updated, failed


def load_markets(names: Iterable[str] = MARKETS, cache: Path = CACHE) -> dict[str, pd.DataFrame]:
    """Saved prices of ``names`` only, so that a missing market does not block the other."""
    paths = {name: cache / f"{name}.parquet" for name in names}
    missing = [name for name, path in paths.items() if not path.exists()]
    if missing:
        raise SystemExit(
            f"no {' or '.join(missing)} prices in {cache.as_posix()}/. Run `tailrisk data` first."
        )
    return {name: pd.read_parquet(path) for name, path in paths.items()}


def asset_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Simple daily returns of the investable assets (simple returns aggregate across assets)."""
    return prices[[c for c in prices.columns if c != VIX]].pct_change().iloc[1:]


def portfolio_returns(returns: pd.DataFrame, weights: Mapping[str, float]) -> pd.Series:
    """Daily gain as a share of the position, with fixed weights. Negative weights are bills."""
    unknown = set(weights) - set(returns.columns)
    if unknown:
        raise ValueError(f"unknown assets {sorted(unknown)}; choose from {list(returns.columns)}")
    w = pd.Series(dict(weights), dtype=float)
    if not np.isclose(w.abs().sum(), 1.0):
        raise ValueError(f"weights must sum to 1 (ignoring signs), got {w.abs().sum():.4f}")
    return returns[w.index] @ w
