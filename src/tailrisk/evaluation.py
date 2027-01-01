"""Statistical backtests and forecast comparison for VaR and ES.

Calibration tests ask "is this model right?"; scoring rules ask "which model is better?".
Losses and forecasts are positive numbers throughout.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import pandas as pd
from scipy.special import xlogy
from scipy.stats import chi2, norm

# --------------------------------------------------------------------------- calibration tests


def kupiec(breaches: np.ndarray, p: float) -> float:
    """p-value of Kupiec's (1995) proportion-of-failures test. H0: breach probability is ``p``."""
    n, x = len(breaches), int(np.sum(breaches))
    rate = x / n
    lr = 2 * (xlogy(x, rate) + xlogy(n - x, 1 - rate) - xlogy(x, p) - xlogy(n - x, 1 - p))
    return float(chi2.sf(max(lr, 0.0), 1))


def christoffersen(breaches: np.ndarray) -> float:
    """p-value of Christoffersen's (1998) independence test against first-order clustering."""
    b = np.asarray(breaches, dtype=int)
    prev, now = b[:-1], b[1:]
    n00, n01 = np.sum((prev == 0) & (now == 0)), np.sum((prev == 0) & (now == 1))
    n10, n11 = np.sum((prev == 1) & (now == 0)), np.sum((prev == 1) & (now == 1))
    if n10 + n11 == 0 or n01 + n11 == 0:
        return 1.0
    p01, p11 = n01 / (n00 + n01), n11 / (n10 + n11)
    pooled = (n01 + n11) / len(now)
    restricted = xlogy(n00 + n10, 1 - pooled) + xlogy(n01 + n11, pooled)
    free = xlogy(n00, 1 - p01) + xlogy(n01, p01) + xlogy(n10, 1 - p11) + xlogy(n11, p11)
    return float(chi2.sf(max(2 * (free - restricted), 0.0), 1))


def es_residual_test(
    loss: np.ndarray, var: np.ndarray, es: np.ndarray, draws: int = 10_000, seed: int = 7
) -> tuple[float, float]:
    """McNeil & Frey (2000) test that ES is large enough.

    On days when VaR is breached, the average of (loss - ES) / ES should be zero. Returns that
    average and the one-sided bootstrap p-value against "losses exceed ES on average".
    """
    hit = loss > var
    x = (loss[hit] - es[hit]) / es[hit]
    n = len(x)
    if n < 5:
        return float("nan"), float("nan")
    t_stat = x.mean() / (x.std(ddof=1) / np.sqrt(n))
    sample = np.random.default_rng(seed).choice(x - x.mean(), size=(draws, n))
    t_boot = sample.mean(axis=1) / (sample.std(axis=1, ddof=1) / np.sqrt(n))
    return float(x.mean()), float((1 + np.sum(t_boot >= t_stat)) / (draws + 1))


@lru_cache
def _lucky_counts(n: int, p: float, days: int, draws: int = 4000, seed: int = 7) -> np.ndarray:
    """Breach counts of a perfect model over ``n`` overlapping periods, sorted.

    Shocks are Student-t with 4 degrees of freedom: one violent day then puts many periods in breach
    at once, as in real markets, so the test does not mistake a single crash for a bad model.
    """
    rng = np.random.default_rng(seed)
    counts, batch = [], 200
    for _ in range(draws // batch):
        level = np.cumsum(rng.standard_t(4, (batch, n + days)), axis=1)
        counts.append(level[:, days:] - level[:, :-days])
        # The limit is the quantile of all simulated periods, estimated batch by batch.
        counts[-1] = (counts[-1] > np.quantile(counts[-1], 1 - p)).sum(axis=1)
    return np.sort(np.concatenate(counts))


def overlap_test(breaches: int, n: int, p: float, days: int) -> tuple[float, int, int]:
    """Kupiec's question for periods of several ``days``, one starting each day.

    Such periods share most of their days, so breaches come in long runs and the usual test rejects
    good models. The count is compared with what luck gives to a perfect model instead. Returns the
    two-sided p-value and the range that holds 95% of the lucky counts.
    """
    lucky = _lucky_counts(n, p, days)
    above = np.mean(lucky >= breaches)
    below = np.mean(lucky <= breaches)
    low, high = np.quantile(lucky, [0.025, 0.975])
    return float(min(1.0, 2 * min(above, below))), int(low), int(high)


# --------------------------------------------------------------------------- scoring rules


def quantile_loss(loss: np.ndarray, var: np.ndarray, level: float) -> np.ndarray:
    """Pinball loss, the strictly consistent score for VaR. Lower is better."""
    return ((loss > var) - (1 - level)) * (loss - var)


def fz_loss(loss: np.ndarray, var: np.ndarray, es: np.ndarray, level: float) -> np.ndarray:
    """Zero-homogeneous Fissler-Ziegel loss (Patton, Ziegel & Chen, 2019).

    ES has no scoring rule of its own, but VaR and ES are jointly elicitable. Lower is better.
    """
    excess = np.maximum(loss - var, 0.0)
    return excess / ((1 - level) * es) + var / es + np.log(es) - 1


def diebold_mariano(a: np.ndarray, b: np.ndarray, days: int = 1) -> tuple[float, float]:
    """(t-statistic, two-sided p-value) for equal expected loss, with Newey-West variance.

    A negative statistic means ``a`` has the lower loss. Forecasts over several ``days`` overlap, so
    their variance counts correlations up to twice that length.
    """
    d = np.asarray(a) - np.asarray(b)
    n = len(d)
    lags = max(int(4 * (n / 100) ** (2 / 9)), 2 * (days - 1))
    e = d - d.mean()
    variance = e @ e / n
    for k in range(1, lags + 1):
        variance += 2 * (1 - k / (lags + 1)) * (e[k:] @ e[:-k]) / n
    stat = d.mean() / np.sqrt(variance / n)
    return float(stat), float(2 * norm.sf(abs(stat)))


def model_confidence_set(
    losses: pd.DataFrame, reps: int = 2000, block: int = 22, seed: int = 7
) -> pd.Series:
    """Hansen, Lunde & Nason (2011) p-values. Models below 0.10 leave the 90% confidence set."""
    from arch.bootstrap import MCS

    mcs = MCS(losses, size=0.10, reps=reps, block_size=block, method="R", seed=seed)
    mcs.compute()
    return mcs.pvalues["Pvalue"].reindex(losses.columns)


# --------------------------------------------------------------------------- Basel rules

ZONE_WINDOW = 250
# Basel II/2.5 multiplier by number of 99% VaR breaches in the last 250 days (10 or more: 4.0).
MULTIPLIERS = np.array([3.0, 3.0, 3.0, 3.0, 3.0, 3.4, 3.5, 3.65, 3.75, 3.85, 4.0])


def rolling_breaches(breaches: pd.Series) -> pd.Series:
    """Breaches over the last 250 days, including the current one."""
    return breaches.astype(int).rolling(ZONE_WINDOW).sum().dropna().astype(int)


def traffic_light(count: pd.Series) -> pd.Series:
    """Basel zone: green up to 4 breaches, yellow 5 to 9, red from 10."""
    return pd.cut(count, [-1, 4, 9, np.inf], labels=["green", "yellow", "red"])


def basel_capital(var99: pd.Series, breaches: pd.Series) -> pd.Series:
    """Daily capital requirement as a fraction of portfolio value.

    max(latest VaR, multiplier x 60-day average VaR), scaled to ten days by the square root of
    time. The multiplier for day t uses breaches up to t - 1.
    """
    count = rolling_breaches(breaches).shift(1).dropna().astype(int)
    multiplier = pd.Series(MULTIPLIERS[np.minimum(count, 10)], index=count.index)
    average = var99.rolling(60).mean().loc[count.index]
    return np.sqrt(10) * np.maximum(var99.loc[count.index], multiplier * average)


# --------------------------------------------------------------------------- summaries

CRISES: dict[str, tuple[str, str]] = {
    "Global financial crisis": ("2007-12-01", "2009-06-30"),
    "Euro crisis, US downgrade": ("2011-07-01", "2011-12-31"),
    "COVID-19 crash": ("2020-02-01", "2020-06-30"),
    "Inflation and rate shock": ("2022-01-01", "2022-12-31"),
    "Tariff shock": ("2025-03-01", "2025-06-30"),
}


@dataclass(frozen=True)
class Evaluation:
    summary: pd.DataFrame  # one row per portfolio and model
    crises: pd.DataFrame  # breaches by crisis
    pairwise: pd.DataFrame  # Diebold-Mariano tests against two references


def evaluate(
    forecasts: pd.DataFrame, var_level: float = 0.99, es_level: float = 0.975
) -> Evaluation:
    rows, crisis_rows, pair_rows = [], [], []
    for portfolio, block in forecasts.groupby(level="portfolio", sort=False):
        fz, tick = {}, {}
        for model, f in block.droplevel("portfolio").groupby(level="model", sort=False):
            f = f.droplevel("model")
            loss, var99, var975, es975 = (
                f[c].to_numpy() for c in ("loss", "var99", "var975", "es975")
            )
            hit = f["loss"] > f["var99"]
            zone = traffic_light(rolling_breaches(hit)).value_counts(normalize=True)
            es_gap, es_p = es_residual_test(loss, var975, es975)
            fz[model] = fz_loss(loss, var975, es975, es_level)
            tick[model] = quantile_loss(loss, var99, var_level)
            rows.append(
                {
                    "portfolio": portfolio,
                    "model": model,
                    "days": len(f),
                    "breaches": int(hit.sum()),
                    "expected": len(f) * (1 - var_level),
                    "breach_rate": hit.mean(),
                    "kupiec_p": kupiec(hit.to_numpy(), 1 - var_level),
                    "independence_p": christoffersen(hit.to_numpy()),
                    "es_gap": es_gap,
                    "es_p": es_p,
                    "green": zone["green"],
                    "yellow": zone["yellow"],
                    "red": zone["red"],
                    "avg_var99": var99.mean(),
                    "avg_capital": basel_capital(f["var99"], hit).mean(),
                    "tick_loss": tick[model].mean(),
                    "fz_loss": fz[model].mean(),
                }
            )
            for crisis, (first, last) in CRISES.items():
                window = hit.loc[first:last]
                crisis_rows.append(
                    {
                        "portfolio": portfolio,
                        "crisis": crisis,
                        "model": model,
                        "days": len(window),
                        "breaches": int(window.sum()),
                        "expected": len(window) * (1 - var_level),
                    }
                )
        confidence = model_confidence_set(pd.DataFrame(fz))
        for row in rows:
            if row["portfolio"] == portfolio:
                row["mcs_p"] = confidence[row["model"]]
        for reference in ("hist_sim", "ensemble"):
            for model in fz:
                if model != reference:
                    stat, p = diebold_mariano(fz[model], fz[reference])
                    pair_rows.append(
                        {
                            "portfolio": portfolio,
                            "model": model,
                            "reference": reference,
                            "dm_stat": stat,
                            "p_value": p,
                        }
                    )
    return Evaluation(pd.DataFrame(rows), pd.DataFrame(crisis_rows), pd.DataFrame(pair_rows))
