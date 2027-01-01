"""Tomorrow's risk for any position in the supported assets."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd

from tailrisk.data import portfolio_returns
from tailrisk.evaluation import CRISES
from tailrisk.horizon import direction, next_periods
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
    periods: pd.DataFrame  # the same over 30 and 90 days, from simulated paths
    contributions: pd.Series  # share of portfolio risk by asset, sums to 1
    stress: pd.DataFrame  # what today's weights would have lost in past crises


def risk_contributions(assets: pd.DataFrame, weights: Mapping[str, float]) -> pd.Series:
    """Euler allocation w_i (Sigma w)_i / w' Sigma w with an EWMA covariance matrix.

    A negative share marks a hedge: adding to it lowers portfolio risk.
    """
    w = pd.Series(dict(weights), dtype=float)
    x = assets[w.index].to_numpy()
    decay = EWMA_DECAY ** np.arange(len(x))[::-1]
    cov = (x * decay[:, None]).T @ x / decay.sum()
    marginal = cov @ w.to_numpy()
    return pd.Series(w.to_numpy() * marginal / (w.to_numpy() @ marginal), index=w.index)


def stress_replay(assets: pd.DataFrame, weights: Mapping[str, float]) -> pd.DataFrame:
    """What the position would have gained in each past crisis, as a share of its first value.

    The position is set on the first day and left alone. Resetting it every day would suit a fund,
    but not a bill: with wild prices it shows a loss even when the bill ends up cheaper.
    """
    w = pd.Series(dict(weights), dtype=float)
    rows = {}
    for name, (first, last) in CRISES.items():
        r = assets.loc[first:last, w.index]
        if len(r):
            gain = ((1 + r).cumprod() - 1) @ w
            rows[name] = (gain.iloc[-1], min(gain.min(), 0.0), (r @ w).min())
    return pd.DataFrame.from_dict(
        rows, orient="index", columns=["total_gain", "worst_point", "worst_day"]
    )


def take_snapshot(prices: pd.DataFrame, weights: Mapping[str, float]) -> Snapshot:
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
        periods=next_periods(returns, direction(weights)),
        contributions=risk_contributions(history, weights),
        stress=stress_replay(history, weights),
    )
