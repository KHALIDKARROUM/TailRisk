"""Market data: download, cache and sanity-check daily adjusted closes.

Raw prices are cached under ``data/`` and are deliberately not committed: Yahoo Finance data is
free to use but not ours to redistribute. ``tailrisk data`` rebuilds the cache.
"""

from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.error import URLError
from urllib.parse import quote, urlencode
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd

ASSETS: dict[str, str] = {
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
START = "2004-11-18"  # first day on which every fund above trades

PORTFOLIOS: dict[str, dict[str, float]] = {
    "equity": {"SPY": 1.0},
    "balanced": {"SPY": 0.60, "IEF": 0.40},
    "multi_asset": {
        "SPY": 0.25,
        "EFA": 0.15,
        "EEM": 0.10,
        "IEF": 0.15,
        "TLT": 0.10,
        "LQD": 0.10,
        "GLD": 0.075,
        "VNQ": 0.075,
    },
}

DEFAULT_CACHE = Path("data/prices.parquet")


def _fetch_adjusted_close(ticker: str, end: pd.Timestamp) -> pd.Series:
    """Daily closes adjusted for splits and dividends from Yahoo's public chart endpoint."""
    query = urlencode(
        {
            "period1": int(pd.Timestamp(START, tz="UTC").timestamp()),
            "period2": int(end.tz_localize("UTC").timestamp()),
            "interval": "1d",
        }
    )
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{quote(ticker)}?{query}"
    request = Request(url, headers={"User-Agent": "Mozilla/5.0"})
    for attempt in range(3):
        try:
            with urlopen(request, timeout=15) as response:
                result = json.load(response)["chart"]["result"][0]
            break
        except (URLError, TimeoutError):
            if attempt == 2:
                raise
            time.sleep(2**attempt)
    # Timestamps mark the session open in UTC; shift to exchange time before taking the date.
    offset = result["meta"]["gmtoffset"]
    dates = pd.to_datetime(np.array(result["timestamp"]) + offset, unit="s").normalize()
    close = pd.Series(result["indicators"]["adjclose"][0]["adjclose"], index=dates, dtype=float)
    return close.rename(ticker)


def download_prices(end: str | None = None, cache: Path = DEFAULT_CACHE) -> pd.DataFrame:
    """Download every asset plus the VIX, validate and cache them. ``end`` is exclusive.

    ``end`` defaults to today, so a session still in progress is never included.
    """
    stop = pd.Timestamp(end) if end else pd.Timestamp.now("America/New_York").tz_localize(None)
    stop = stop.normalize()
    with ThreadPoolExecutor(max_workers=3) as pool:
        columns = list(pool.map(lambda t: _fetch_adjusted_close(t, stop), [*ASSETS, VIX]))
    prices = clean_prices(pd.concat(columns, axis=1).rename_axis("date"))
    cache.parent.mkdir(parents=True, exist_ok=True)
    prices.to_parquet(cache)
    return prices


def clean_prices(prices: pd.DataFrame) -> pd.DataFrame:
    """Keep exchange trading days and refuse data with holes, duplicates or bad ticks.

    The VIX may be missing on a few days when the ETFs trade; it is carried *forward* only, so no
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
    if (jumps > 0.35).any():
        raise ValueError(
            f"implausible one-day moves, check splits: {jumps[jumps > 0.35].to_dict()}"
        )
    return prices


def load_prices(cache: Path = DEFAULT_CACHE) -> pd.DataFrame:
    if not cache.exists():
        raise FileNotFoundError(f"{cache} not found. Run `tailrisk data` first.")
    return pd.read_parquet(cache)


def asset_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Simple daily returns of the investable assets (simple returns aggregate across assets)."""
    return prices[[c for c in prices.columns if c != VIX]].pct_change().iloc[1:]


def portfolio_returns(returns: pd.DataFrame, weights: dict[str, float]) -> pd.Series:
    """Return of a portfolio rebalanced daily to fixed weights."""
    unknown = set(weights) - set(returns.columns)
    if unknown:
        raise ValueError(f"unknown assets {sorted(unknown)}; choose from {list(returns.columns)}")
    w = pd.Series(weights, dtype=float)
    if not np.isclose(w.sum(), 1.0):
        raise ValueError(f"weights must sum to 1, got {w.sum():.4f}")
    return returns[w.index] @ w
