"""Run every model on every book, walking forward through time."""

from __future__ import annotations

import os
from collections.abc import Mapping

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from tailrisk.data import BOOKS, Book, portfolio_returns
from tailrisk.models import (
    BURN_IN,
    GARCH_REFIT,
    MODELS,
    ensemble,
    garch_family,
    historical_simulation,
    lightgbm_fhs,
    riskmetrics,
    split_inputs,
)

FITS_PER_TASK = 60


def _tasks(returns: pd.Series, assets: pd.DataFrame, vix: pd.Series) -> list:
    tasks = [
        delayed(lambda: {"hist_sim": historical_simulation(returns)})(),
        delayed(lambda: {"ewma": riskmetrics(returns)})(),
        delayed(lambda: {"lgbm_fhs": lightgbm_fhs(returns, assets, vix)})(),
    ]
    step = GARCH_REFIT * FITS_PER_TASK
    for asymmetric in (False, True):
        for first in range(BURN_IN, len(returns), step):
            last = min(first + step, len(returns))
            tasks.append(delayed(garch_family)(returns, asymmetric, first, last))
    return tasks


def select(forecasts: pd.DataFrame, portfolio: str, model: str) -> pd.DataFrame:
    """Forecasts of one model on one portfolio, indexed by date."""
    return forecasts.xs((portfolio, model), level=("portfolio", "model"))


def run_backtest(
    markets: Mapping[str, pd.DataFrame],
    books: Mapping[str, Book] = BOOKS,
    n_jobs: int | None = None,
) -> pd.DataFrame:
    """Tidy frame indexed by (portfolio, model, date) with realised ``loss`` and the forecasts."""
    series, tasks, owners = {}, [], []
    for name, book in books.items():
        assets, vix = split_inputs(markets[book.market])
        series[name] = portfolio_returns(assets, book.weights)
        new = _tasks(series[name], assets, vix)
        tasks += new
        owners += [name] * len(new)
    n_jobs = n_jobs or max(1, (os.cpu_count() or 2) - 4)
    results = Parallel(n_jobs=n_jobs)(tasks)

    frames = {}
    for name, returns in series.items():
        parts: dict[str, list[pd.DataFrame]] = {}
        for owner, result in zip(owners, results, strict=True):
            if owner == name:
                for model, frame in result.items():
                    parts.setdefault(model, []).append(frame)
        forecasts = {model: pd.concat(chunks) for model, chunks in parts.items()}
        forecasts["ensemble"] = ensemble(forecasts)
        for model in MODELS:
            frame = forecasts[model]
            if not np.isfinite(frame.to_numpy()).all() or (frame.to_numpy() <= 0).any():
                raise ValueError(f"invalid forecasts from {model} on {name}")
            frames[name, model] = frame.assign(loss=-returns.loc[frame.index])
    return pd.concat(frames, names=["portfolio", "model", "date"])
