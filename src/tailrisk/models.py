"""One-day-ahead VaR and ES forecasters.

Contract shared by every model: the forecast stored at date ``t`` uses information up to the close
of ``t - 1`` only. ``tests/test_no_lookahead.py`` enforces it by corrupting the future.

Forecasts are positive losses expressed as a fraction of portfolio value.
"""

from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd

from tailrisk.data import VIX
from tailrisk.garch import backcast_variance, filter_variance, fit_garch
from tailrisk.tails import empirical_tail, evt_tail, normal_tail, student_tail

VAR_LEVEL = 0.99  # Basel VaR backtesting level
ES_LEVEL = 0.975  # Basel III / FRTB Expected Shortfall level
COLUMNS = ["var99", "var975", "es975"]

BURN_IN = 750  # first forecast after about three years of data
MAX_WINDOW = 1500  # estimation window grows to about six years, then rolls
HS_WINDOW = 500
EWMA_DECAY = 0.94
GARCH_REFIT = 5  # trading days between re-estimations
ML_REFIT = 63
ML_TRAIN_MIN = 500  # the remaining burn-in supplies out-of-sample residuals

MODELS: dict[str, str] = {
    "hist_sim": "Historical simulation",
    "ewma": "RiskMetrics EWMA",
    "garch_n": "GARCH, normal",
    "gjr_t": "GJR-GARCH, Student-t",
    "gjr_fhs": "GJR-GARCH, filtered HS",
    "gjr_evt": "GJR-GARCH, EVT tail",
    "lgbm_fhs": "LightGBM vol, filtered HS",
    "ensemble": "Ensemble",
}
# Fixed before any result was seen: every fat-tailed, volatility-adaptive model, equal weights.
ENSEMBLE_MEMBERS = ("gjr_t", "gjr_fhs", "gjr_evt", "lgbm_fhs")


def _row(sigma: np.ndarray, mu: float, at_var: tuple, at_es: tuple) -> np.ndarray:
    """Scale standardised tail numbers (computed on percent returns) into loss forecasts."""
    standardised = np.array([at_var[0], at_es[0], at_es[1]])
    return (np.outer(sigma, standardised) - mu) / 100


def historical_simulation(
    returns: pd.Series, start: int = BURN_IN, window_days: int = HS_WINDOW
) -> pd.DataFrame:
    losses = -returns.to_numpy()
    rows = []
    for t in range(start, len(losses)):
        window = losses[t - window_days : t]
        rows.append((empirical_tail(window, VAR_LEVEL)[0], *empirical_tail(window, ES_LEVEL)))
    return pd.DataFrame(rows, index=returns.index[start:], columns=COLUMNS)


def ewma_variance(r: np.ndarray, decay: float = EWMA_DECAY) -> np.ndarray:
    """One-step-ahead EWMA variances; element t uses r[0..t-1] (length n + 1)."""
    return filter_variance(r, 0.0, 1 - decay, 0.0, decay, backcast_variance(r))


def riskmetrics(returns: pd.Series, start: int = BURN_IN) -> pd.DataFrame:
    sigma = np.sqrt(ewma_variance(100 * returns.to_numpy())[start:-1])
    values = _row(sigma, 0.0, normal_tail(VAR_LEVEL), normal_tail(ES_LEVEL))
    return pd.DataFrame(values, index=returns.index[start:], columns=COLUMNS)


def garch_block(r: np.ndarray, first: int, last: int, asymmetric: bool) -> dict[str, np.ndarray]:
    """Fit on data before ``first``, then forecast days ``first .. last - 1`` with fixed parameters.

    ``r`` is in percent. Daily returns keep updating the variance inside the block; the parameters
    and the residual distribution do not move until the next fit.
    """
    low = max(0, first - MAX_WINDOW)
    mu = r[low:first].mean()
    x = r[low:last] - mu
    train = x[: first - low]
    p = fit_garch(train, asymmetric=asymmetric, student=asymmetric)
    sigma = np.sqrt(
        filter_variance(x, p.omega, p.alpha, p.gamma, p.beta, backcast_variance(train))[:-1]
    )
    ahead = sigma[len(train) :]
    if not asymmetric:
        return {"garch_n": _row(ahead, mu, normal_tail(VAR_LEVEL), normal_tail(ES_LEVEL))}
    residual_losses = -train / sigma[: len(train)]
    return {
        "gjr_t": _row(ahead, mu, student_tail(VAR_LEVEL, p.nu), student_tail(ES_LEVEL, p.nu)),
        "gjr_fhs": _row(
            ahead,
            mu,
            empirical_tail(residual_losses, VAR_LEVEL),
            empirical_tail(residual_losses, ES_LEVEL),
        ),
        "gjr_evt": _row(ahead, mu, *evt_tail(residual_losses, (VAR_LEVEL, ES_LEVEL))),
    }


def garch_family(
    returns: pd.Series, asymmetric: bool, start: int = BURN_IN, stop: int | None = None
) -> dict[str, pd.DataFrame]:
    """Walk-forward forecasts of the GARCH models for positions ``start .. stop - 1``."""
    r = 100 * returns.to_numpy()
    stop = len(r) if stop is None else stop
    blocks = [
        garch_block(r, first, min(first + GARCH_REFIT, stop), asymmetric)
        for first in range(start, stop, GARCH_REFIT)
    ]
    return {
        name: pd.DataFrame(
            np.vstack([b[name] for b in blocks]), index=returns.index[start:stop], columns=COLUMNS
        )
        for name in blocks[0]
    }


def volatility_features(
    returns: pd.Series, assets: pd.DataFrame, vix: pd.Series
) -> tuple[pd.DataFrame, pd.Series]:
    """Features known at the close of ``t - 1`` for day ``t``, and the EWMA variance they refine.

    Ratios to the EWMA variance keep every feature scale-free, so the trees can transfer what they
    learn in calm markets to turbulent ones.
    """
    r = 100 * returns
    base = pd.Series(ewma_variance(r.to_numpy())[1:], index=r.index)  # known at close of same day
    sd = np.sqrt(base)
    f = pd.DataFrame(index=r.index)
    for days in (5, 22, 66, 250):
        f[f"log_var_{days}d"] = np.log((r**2).rolling(days).mean() / base)
    f["downside_share_22d"] = (r.clip(upper=0) ** 2).rolling(22).sum() / (r**2).rolling(22).sum()
    f["last_return"] = r / sd
    f["return_5d"] = r.rolling(5).sum() / sd
    f["drawdown_66d"] = (r.cumsum() - r.cumsum().rolling(66).max()) / sd
    f["log_implied_var"] = np.log(vix**2 / 252 / base)
    f["vix_change_5d"] = np.log(vix / vix.shift(5))
    asset_var = (100 * assets).pow(2).ewm(alpha=1 - EWMA_DECAY).mean()
    f["cross_asset_stress"] = np.log(asset_var / asset_var.rolling(250).mean()).mean(axis=1)
    return f.shift(1), base.shift(1)


LGBM_PARAMS = {
    "objective": "gamma",  # gamma deviance on squared returns is the QLIKE volatility loss
    "learning_rate": 0.03,
    "num_leaves": 6,
    "min_child_samples": 100,
    "subsample": 0.7,
    "subsample_freq": 1,
    "colsample_bytree": 0.7,
    "reg_lambda": 10.0,
    "deterministic": True,
    "force_row_wise": True,
    "num_threads": 1,
    "verbosity": -1,
}
LGBM_ROUNDS = 150


def lightgbm_volatility(
    returns: pd.Series,
    assets: pd.DataFrame,
    vix: pd.Series,
    start: int = ML_TRAIN_MIN,
    seed: int = 7,
    drop: tuple[str, ...] = (),
) -> pd.Series:
    """Walk-forward volatility (in percent). Boosting starts from the log EWMA variance, so the
    model learns a multiplicative correction to a sensible baseline instead of a level."""
    features, base = volatility_features(returns, assets, vix)
    features = features.drop(columns=list(drop))
    params = LGBM_PARAMS | {"seed": seed}
    x, offset = features.to_numpy(), np.log(base.to_numpy())
    y = np.maximum((100 * returns.to_numpy()) ** 2, 1e-4)  # gamma needs positive targets
    first_valid = int(features.notna().all(axis=1).to_numpy().argmax())
    log_var = np.full(len(y), np.nan)
    for first in range(start, len(y), ML_REFIT):
        last = min(first + ML_REFIT, len(y))
        train = slice(first_valid, first)
        data = lgb.Dataset(x[train], y[train], init_score=offset[train])
        booster = lgb.train(params, data, num_boost_round=LGBM_ROUNDS)
        log_var[first:last] = offset[first:last] + booster.predict(x[first:last], raw_score=True)
    return pd.Series(np.exp(log_var / 2), index=returns.index)


def filtered_by(
    sigma: np.ndarray, returns: pd.Series, first_residual: int, start: int = BURN_IN
) -> pd.DataFrame:
    """Historical simulation on losses standardised by a volatility forecast ``sigma`` (percent)."""
    losses = -100 * returns.to_numpy() / sigma
    rows = []
    for t in range(start, len(losses)):
        past = losses[max(first_residual, t - MAX_WINDOW) : t]
        at_var, at_es = empirical_tail(past, VAR_LEVEL), empirical_tail(past, ES_LEVEL)
        rows.append(_row(sigma[t : t + 1], 0.0, at_var, at_es)[0])
    return pd.DataFrame(rows, index=returns.index[start:], columns=COLUMNS)


def lightgbm_fhs(
    returns: pd.Series,
    assets: pd.DataFrame,
    vix: pd.Series,
    seed: int = 7,
    drop: tuple[str, ...] = (),
) -> pd.DataFrame:
    """Scale past *out-of-sample* standardised losses by the machine-learning volatility.

    In-sample residuals of a boosted model look too tame and would understate the tail.
    """
    sigma = lightgbm_volatility(returns, assets, vix, seed=seed, drop=drop)
    return filtered_by(sigma.to_numpy(), returns, first_residual=ML_TRAIN_MIN)


def vix_fhs(returns: pd.Series, vix: pd.Series) -> pd.DataFrame:
    """No volatility model at all: yesterday's VIX is the forecast. Used as a sanity check."""
    sigma = (vix / np.sqrt(252)).shift(1).to_numpy()
    return filtered_by(sigma, returns, first_residual=1)


def ensemble(forecasts: dict[str, pd.DataFrame]) -> pd.DataFrame:
    return sum(forecasts[m] for m in ENSEMBLE_MEMBERS) / len(ENSEMBLE_MEMBERS)


def split_inputs(prices: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Asset returns and the VIX aligned on the same dates."""
    assets = prices.drop(columns=VIX).pct_change().iloc[1:]
    return assets, prices[VIX].loc[assets.index]
