"""Value-at-Risk and Expected Shortfall of a standardised (zero-mean, unit-scale) loss.

Every function returns losses as positive numbers.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from scipy.stats import norm, t


def normal_tail(level: float) -> tuple[float, float]:
    var = norm.ppf(level)
    return float(var), float(norm.pdf(var) / (1 - level))


def student_tail(level: float, nu: float) -> tuple[float, float]:
    """Student-t rescaled to unit variance."""
    scale = np.sqrt((nu - 2) / nu)
    q = t.ppf(level, nu)
    es = t.pdf(q, nu) / (1 - level) * (nu + q**2) / (nu - 1)
    return float(scale * q), float(scale * es)


def empirical_tail(losses: np.ndarray, level: float) -> tuple[float, float]:
    var = np.quantile(losses, level)
    return float(var), float(losses[losses >= var].mean())


def fit_gpd(excess: np.ndarray) -> tuple[float, float]:
    """Maximum-likelihood (shape, scale) of a generalised Pareto distribution."""
    mean = excess.mean()

    def nll(theta: np.ndarray) -> float:
        xi, beta = theta[0], np.exp(theta[1])
        if abs(xi) < 1e-6:
            return np.log(beta) + mean / beta
        z = 1 + xi * excess / beta
        if z.min() <= 0:
            return 1e6
        return np.log(beta) + (1 + 1 / xi) * np.log(z).mean()

    # A shape above 0.5 would mean infinite variance, implausible for GARCH-filtered losses.
    result = minimize(
        nll, [0.1, np.log(mean)], method="L-BFGS-B", bounds=[(-0.5, 0.5), (None, None)]
    )
    return float(result.x[0]), float(np.exp(result.x[1]))


def evt_tail(
    losses: np.ndarray, levels: tuple[float, ...], threshold: float = 0.90
) -> list[tuple[float, float]]:
    """Peaks-over-threshold tail (McNeil & Frey, 2000): GPD beyond the ``threshold`` quantile."""
    u = np.quantile(losses, threshold)
    excess = losses[losses > u] - u
    xi, beta = fit_gpd(excess)
    share = len(excess) / len(losses)
    out = []
    for level in levels:
        ratio = (1 - level) / share
        var = u - beta * np.log(ratio) if abs(xi) < 1e-6 else u + beta / xi * (ratio**-xi - 1)
        out.append((float(var), float((var + beta - xi * u) / (1 - xi))))
    return out
