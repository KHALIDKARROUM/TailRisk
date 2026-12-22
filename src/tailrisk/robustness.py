"""Would the conclusions survive a sceptical reader?

Does the machine-learning result depend on the random seed? Does it come from the VIX rather than
from learning, and would the VIX alone do as well? Is historical simulation only losing because of
its window length? And does the VIX, which closes hours after the dirham rate is fixed, give an
unfair advantage to the models that use it?
"""

from __future__ import annotations

import os
from collections.abc import Mapping

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from tailrisk.backtest import select
from tailrisk.data import BOOKS, portfolio_returns
from tailrisk.evaluation import diebold_mariano, fz_loss, kupiec
from tailrisk.models import (
    ensemble,
    historical_simulation,
    lightgbm_fhs,
    split_inputs,
    vix_fhs,
)

VIX_FEATURES = ("log_implied_var", "vix_change_5d")
SEEDS = (1, 2, 3, 4, 5)
OLD_VIX = "VIX one day older"


def run_robustness(
    markets: Mapping[str, pd.DataFrame], forecasts: pd.DataFrame, n_jobs: int | None = None
) -> pd.DataFrame:
    """Score each variant against the best single econometric model and against the ensemble.

    A negative Diebold-Mariano statistic means the variant has the lower loss.
    """
    labels, tasks = [], []
    for portfolio, book in BOOKS.items():
        assets, vix = split_inputs(markets[book.market])
        r = portfolio_returns(assets, book.weights)
        variants = {
            f"Historical simulation, {days} days": delayed(historical_simulation)(
                r, window_days=days
            )
            for days in (250, 500, 750)
        }
        variants["VIX only, no volatility model"] = delayed(vix_fhs)(r, vix)
        variants["LightGBM without VIX"] = delayed(lightgbm_fhs)(r, assets, vix, drop=VIX_FEATURES)
        older = vix.shift(1, fill_value=vix.iloc[0])
        variants[f"LightGBM, {OLD_VIX}"] = delayed(lightgbm_fhs)(r, assets, older)
        for seed in SEEDS:
            variants[f"LightGBM, seed {seed}"] = delayed(lightgbm_fhs)(r, assets, vix, seed=seed)
        labels += [(portfolio, name) for name in variants]
        tasks += variants.values()
    n_jobs = n_jobs or max(1, (os.cpu_count() or 2) - 4)
    results = dict(zip(labels, Parallel(n_jobs=n_jobs)(tasks), strict=True))
    for portfolio in BOOKS:
        members = {m: select(forecasts, portfolio, m) for m in ("gjr_t", "gjr_fhs", "gjr_evt")}
        members["lgbm_fhs"] = results[portfolio, f"LightGBM, {OLD_VIX}"]
        results[portfolio, f"Ensemble, {OLD_VIX}"] = ensemble(members)

    rows = []
    for (portfolio, name), f in results.items():
        loss = select(forecasts, portfolio, "ensemble")["loss"].to_numpy()

        def score(x: pd.DataFrame, loss=loss) -> np.ndarray:
            return fz_loss(loss, x["var975"].to_numpy(), x["es975"].to_numpy(), 0.975)

        hit = loss > f["var99"].to_numpy()
        row = {
            "portfolio": portfolio,
            "variant": name,
            "breaches": int(hit.sum()),
            "breach_rate": hit.mean(),
            "kupiec_p": kupiec(hit, 0.01),
            "avg_var99": f["var99"].mean(),
            "fz_loss": score(f).mean(),
        }
        for reference in ("gjr_evt", "ensemble"):
            stat, p = diebold_mariano(score(f), score(select(forecasts, portfolio, reference)))
            row |= {f"dm_vs_{reference}": stat, f"p_vs_{reference}": p}
        rows.append(row)
    return pd.DataFrame(rows)
