"""Tomorrow's risk for any portfolio of the supported assets."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from tailrisk.data import portfolio_returns
from tailrisk.evaluation import CRISES
from tailrisk.models import (
    ENSEMBLE_MEMBERS,
    EWMA_DECAY,
    ensemble,
    garch_family,
    lightgbm_fhs,
    split_inputs,
)


@dataclass(frozen=True)
class Snapshot:
    as_of: pd.Timestamp
    forecasts: pd.DataFrame  # per model: var99, var975, es975
    contributions: pd.Series  # share of portfolio risk by asset, sums to 1
    stress: pd.DataFrame  # what today's weights would have lost in past crises


def risk_contributions(assets: pd.DataFrame, weights: dict[str, float]) -> pd.Series:
    """Euler allocation w_i (Sigma w)_i / w' Sigma w with an EWMA covariance matrix.

    A negative share marks a hedge: adding to it lowers portfolio risk.
    """
    w = pd.Series(weights, dtype=float)
    x = assets[w.index].to_numpy()
    decay = EWMA_DECAY ** np.arange(len(x))[::-1]
    cov = (x * decay[:, None]).T @ x / decay.sum()
    marginal = cov @ w.to_numpy()
    return pd.Series(w.to_numpy() * marginal / (w.to_numpy() @ marginal), index=w.index)


def stress_replay(returns: pd.Series) -> pd.DataFrame:
    """Total return, deepest drawdown and worst day of the portfolio in each past crisis."""
    rows = {}
    for name, (first, last) in CRISES.items():
        r = returns.loc[first:last]
        if len(r):
            wealth = np.concatenate([[1.0], (1 + r).cumprod()])
            drawdown = (wealth / np.maximum.accumulate(wealth) - 1).min()
            rows[name] = (wealth[-1] - 1, drawdown, r.min())
    return pd.DataFrame.from_dict(
        rows, orient="index", columns=["total_return", "max_drawdown", "worst_day"]
    )


def take_snapshot(prices: pd.DataFrame, weights: dict[str, float]) -> Snapshot:
    """Forecast the first trading day after the data ends.

    A placeholder row stands in for tomorrow so that forecasting uses exactly the code path that was
    backtested. No model reads the row it is forecasting, so its content is irrelevant.
    """
    tomorrow = prices.index[-1] + pd.offsets.BDay(1)
    extended = pd.concat([prices, prices.iloc[[-1]].set_axis([tomorrow])])
    assets, vix = split_inputs(extended)
    returns = portfolio_returns(assets, weights)
    n = len(returns)
    forecasts = garch_family(returns, asymmetric=True, start=n - 1)
    forecasts["lgbm_fhs"] = lightgbm_fhs(returns, assets, vix).iloc[[-1]]
    forecasts["ensemble"] = ensemble(forecasts)
    table = pd.concat({m: forecasts[m].iloc[-1] for m in (*ENSEMBLE_MEMBERS, "ensemble")}, axis=1).T
    history = assets.iloc[:-1]
    return Snapshot(
        as_of=prices.index[-1],
        forecasts=table,
        contributions=risk_contributions(history, weights),
        stress=stress_replay(returns.iloc[:-1]),
    )
