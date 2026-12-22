"""GJR-GARCH(1,1) by maximum likelihood, with normal or Student-t innovations.

    r_t = sigma_t z_t
    sigma2_t = omega + (alpha + gamma * 1[r_{t-1} < 0]) * r_{t-1}^2 + beta * sigma2_{t-1}

Written from scratch rather than imported so that the walk-forward can re-estimate it thousands of
times; the test suite checks it against the reference ``arch`` package. Two ideas keep it fast and
stable:

* given the parameters, the variance recursion is a linear filter, so ``scipy.signal.lfilter``
  evaluates it in C;
* the optimiser works on an unconstrained vector that always maps to a positive, stationary model.

Returns are expected in percent (a scale on which the optimiser is well conditioned).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.signal import lfilter
from scipy.special import expit, gammaln

MAX_PERSISTENCE = 0.9995
MIN_DOF = 2.1


@dataclass(frozen=True)
class GarchParams:
    omega: float
    alpha: float
    gamma: float
    beta: float
    nu: float | None  # None means normal innovations
    loglik: float

    @property
    def persistence(self) -> float:
        return self.alpha + self.gamma / 2 + self.beta


def filter_variance(
    r: np.ndarray, omega: float, alpha: float, gamma: float, beta: float, backcast: float
) -> np.ndarray:
    """Conditional variances for r[0..n-1] plus the one-step-ahead forecast (length n + 1).

    Element t depends on r[0..t-1] only.
    """
    shock = omega + (alpha + gamma * (r < 0)) * r**2
    first = omega + (alpha + gamma / 2 + beta) * backcast
    tail, _ = lfilter([1.0], [1.0, -beta], shock, zi=[beta * first])
    return np.concatenate([[first], tail])


def loglikelihood(r: np.ndarray, sigma2: np.ndarray, nu: float | None) -> float:
    if nu is None:
        return float(-0.5 * np.sum(np.log(2 * np.pi) + np.log(sigma2) + r**2 / sigma2))
    const = gammaln((nu + 1) / 2) - gammaln(nu / 2) - 0.5 * np.log(np.pi * (nu - 2))
    kernel = np.log1p(r**2 / (sigma2 * (nu - 2)))
    return float(np.sum(const - 0.5 * np.log(sigma2) - 0.5 * (nu + 1) * kernel))


def backcast_variance(r: np.ndarray, decay: float = 0.94, span: int = 75) -> float:
    """Exponentially weighted variance of the first observations, used to start the recursion."""
    head = r[:span] ** 2
    w = decay ** np.arange(len(head))
    return float(w @ head / w.sum())


def _unpack(theta: np.ndarray, asymmetric: bool, student: bool) -> tuple:
    """Map an unconstrained vector to (omega, alpha, gamma, beta, nu)."""
    long_run_variance = np.exp(theta[0])
    persistence = MAX_PERSISTENCE * expit(theta[1])
    # Split persistence between alpha, gamma / 2 and beta with a softmax (beta is the reference).
    logits = np.array([theta[2], theta[3] if asymmetric else -np.inf, 0.0])
    share = np.exp(logits - logits.max())
    share /= share.sum()
    alpha, half_gamma, beta = persistence * share
    nu = MIN_DOF + np.exp(theta[-1]) if student else None
    return long_run_variance * (1 - persistence), alpha, 2 * half_gamma, beta, nu


def fit_garch(r: np.ndarray, asymmetric: bool = True, student: bool = True) -> GarchParams:
    """Maximum-likelihood fit. ``asymmetric=False`` gives plain GARCH(1,1)."""
    r = np.asarray(r, dtype=float)
    backcast = backcast_variance(r)
    log_var = np.log(r.var())

    def objective(theta: np.ndarray) -> float:
        omega, alpha, gamma, beta, nu = _unpack(theta, asymmetric, student)
        sigma2 = filter_variance(r, omega, alpha, gamma, beta, backcast)[:-1]
        return -loglikelihood(r, sigma2, nu) / len(r)

    best = None
    # Two starting points guard against stopping at a poor local optimum.
    for persistence_logit, alpha_logit, gamma_logit in ((4.0, -3.0, -2.5), (2.5, -2.0, -2.0)):
        start = [log_var, persistence_logit, alpha_logit]
        start += [gamma_logit] if asymmetric else []
        start += [np.log(6.0)] if student else []
        bounds = [(log_var - 4, log_var + 4), (-2, 9), (-12, 3)]
        bounds += [(-12, 3)] if asymmetric else []
        bounds += [(-3, 5)] if student else []
        result = minimize(objective, start, method="L-BFGS-B", bounds=bounds)
        if best is None or result.fun < best.fun:
            best = result
    return GarchParams(*_unpack(best.x, asymmetric, student), loglik=-best.fun * len(r))
