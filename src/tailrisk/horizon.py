"""Risk over 30 and 90 days, the time a company usually has to pay a bill.

A one-day limit cannot simply be stretched. Volatility drifts back to its usual level, a move can
spread over several days, and prices compound. So whole price paths are simulated instead.

The contract is the same as in ``models.py``: the forecast stored at date ``t`` covers the ``h``
trading days that start at ``t`` and uses information up to the close of ``t - 1`` only.
"""

from __future__ import annotations

import os
from collections.abc import Iterator, Mapping, Sequence

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from tailrisk.backtest import select
from tailrisk.data import BOOKS, portfolio_returns
from tailrisk.evaluation import diebold_mariano, fz_loss, overlap_test
from tailrisk.garch import GarchParams, backcast_variance, filter_variance, fit_garch
from tailrisk.models import BURN_IN, COLUMNS, ES_LEVEL, MAX_WINDOW, VAR_LEVEL, split_inputs
from tailrisk.tails import empirical_tail

HORIZONS: dict[str, int] = {"30 days": 21, "90 days": 63}  # calendar days: trading days
METHODS: dict[str, str] = {
    "sqrt_time": "One-day ensemble x square root of time",
    "hist_sim": "Historical simulation",
    "gjr_paths": "GJR-GARCH paths",
}
PATHS = 10_000
BLOCK = 10  # past shocks are drawn ten days at a time, to keep moves that follow each other
REFIT = 21  # trading days between re-estimations
SEED = 7


def direction(weights: Mapping[str, float]) -> int:
    """-1 for a bill, whose loss grows with the price and has no ceiling; 1 for a holding."""
    return -1 if sum(weights.values()) < 0 else 1


def log_gains(returns: pd.Series, side: int) -> np.ndarray:
    """Daily gains in log percent. They add up over time, and ``period_loss`` undoes the log."""
    return 100 * side * np.log1p(side * returns.to_numpy())


def period_loss(total: np.ndarray, side: int) -> np.ndarray:
    """Loss over a period, as a share of the position's first value, from its total log gain."""
    return -side * np.expm1(side * total / 100)


def realised_losses(gains: np.ndarray, days: int, side: int) -> np.ndarray:
    """Element ``t`` is the loss over days ``t .. t + days - 1``."""
    level = np.concatenate([[0.0], np.cumsum(gains)])
    return period_loss(level[days:] - level[:-days], side)


def simulate_gains(
    shocks: np.ndarray,
    variance: float,
    p: GarchParams,
    days: Sequence[int],
    rng: np.random.Generator,
    block: int = BLOCK,
) -> list[np.ndarray]:
    """Total log gain of each path after each number of ``days``.

    Blocks of past standardised shocks are replayed through the GJR-GARCH recursion, from tomorrow's
    ``variance``. No trend is assumed: a past trend is a poor guide to the next three months.
    """
    steps = max(days)
    starts = rng.integers(0, len(shocks) - block + 1, size=(-(-steps // block), 1, PATHS))
    z = shocks[(starts + np.arange(block)[:, None]).reshape(-1, PATHS)[:steps]]
    variances, total, out = np.full(PATHS, variance), np.zeros(PATHS), {}
    for k in range(steps):
        x = np.sqrt(variances) * z[k]
        total += x
        variances = p.omega + (p.alpha + p.gamma * (x < 0)) * x**2 + p.beta * variances
        if k + 1 in days:
            out[k + 1] = total.copy()
    return [out[d] for d in days]


def _tail_row(losses: np.ndarray) -> tuple[float, float, float]:
    return (empirical_tail(losses, VAR_LEVEL)[0], *empirical_tail(losses, ES_LEVEL))


def path_losses(
    gains: np.ndarray, first: int, last: int, side: int, block: int = BLOCK
) -> Iterator[list[np.ndarray]]:
    """Simulated losses at ``first .. last - 1`` from one fit on earlier data, by horizon.

    The random days depend on the date only. Two assets with the same history therefore replay the
    same past days, path by path, which keeps the way they move together.
    """
    low = max(0, first - MAX_WINDOW)
    x = gains[low:last] - gains[low:first].mean()
    train = x[: first - low]
    p = fit_garch(train)
    variance = filter_variance(x, p.omega, p.alpha, p.gamma, p.beta, backcast_variance(train))
    shocks = train / np.sqrt(variance[: len(train)])
    shocks = shocks - shocks.mean()
    days = list(HORIZONS.values())
    for t in range(first, last):
        rng = np.random.default_rng([SEED, t])
        totals = simulate_gains(shocks, variance[t - low], p, days, rng, block)
        yield [period_loss(total, side) for total in totals]


def garch_paths(
    gains: np.ndarray, first: int, last: int, side: int, block: int = BLOCK
) -> np.ndarray:
    """Forecasts at ``first .. last - 1`` from one fit on earlier data: (horizon, date, column)."""
    rows = [
        [_tail_row(x) for x in losses] for losses in path_losses(gains, first, last, side, block)
    ]
    return np.array(rows).transpose(1, 0, 2)


def historical_periods(gains: np.ndarray, days: int, side: int, start: int) -> np.ndarray:
    """Quantiles of the past periods of the same length that had ended by ``t - 1``."""
    losses = realised_losses(gains, days, side)
    return np.array(
        [_tail_row(losses[max(0, t - MAX_WINDOW) : t - days + 1]) for t in range(start, len(gains))]
    )


def position_losses(
    assets: pd.DataFrame, weights: Mapping[str, float], first: int, last: int
) -> Iterator[list[np.ndarray]]:
    """Simulated losses of a position that is set on the first day and left alone.

    Each asset has its own model, and the losses are added path by path. Simulating the mix as one
    series would reset its weights every day and hide a part of its large losses.
    """
    parts = []
    for asset, weight in weights.items():
        side = direction({asset: weight})
        gains = log_gains(side * assets[asset], side)
        parts.append((abs(weight), path_losses(gains, first, last, side)))
    for _ in range(first, last):
        losses = [[size * x for x in next(paths)] for size, paths in parts]
        yield [sum(by_asset) for by_asset in zip(*losses, strict=True)]


def next_periods(assets: pd.DataFrame, weights: Mapping[str, float]) -> pd.DataFrame:
    """Risk over each horizon from the last date of ``assets``, which is not read."""
    t = len(assets) - 1
    (losses,) = position_losses(assets, weights, t, t + 1)
    return pd.DataFrame([_tail_row(x) for x in losses], index=list(HORIZONS), columns=COLUMNS)


def run_horizons(
    markets: Mapping[str, pd.DataFrame],
    forecasts: pd.DataFrame,
    books: Sequence[str] = tuple(BOOKS),
    n_jobs: int | None = None,
) -> pd.DataFrame:
    """Walk every method forward and score it on periods that overlap, one starting each day."""
    gains, sides, index, tasks, owners = {}, {}, {}, [], []
    for name in books:
        book = BOOKS[name]
        if len(book.weights) > 1:
            raise ValueError(f"{name} is a mix: only positions in one asset can be tested here")
        returns = portfolio_returns(split_inputs(markets[book.market])[0], book.weights)
        sides[name], index[name] = direction(book.weights), returns.index
        gains[name] = log_gains(returns, sides[name])
        for first in range(BURN_IN, len(returns), REFIT):
            last = min(first + REFIT, len(returns))
            tasks.append(delayed(garch_paths)(gains[name], first, last, sides[name]))
            owners.append(name)
    n_jobs = n_jobs or max(1, (os.cpu_count() or 2) - 4)
    blocks = Parallel(n_jobs=n_jobs)(tasks)

    rows = []
    for name in books:
        paths = np.concatenate(
            [b for b, o in zip(blocks, owners, strict=True) if o == name], axis=1
        )
        daily = select(forecasts, name, "ensemble")[COLUMNS]
        if not daily.index.equals(index[name][BURN_IN:]):
            raise ValueError(
                "the one-day forecasts do not match the prices: run the backtest again"
            )
        for j, (label, days) in enumerate(HORIZONS.items()):
            by_method = {
                "sqrt_time": daily.to_numpy() * np.sqrt(days),
                "hist_sim": historical_periods(gains[name], days, sides[name], BURN_IN),
                "gjr_paths": paths[j],
            }
            loss = realised_losses(gains[name], days, sides[name])[BURN_IN:]
            rows += _score(name, label, days, loss, by_method)
    return pd.DataFrame(rows)


def _score(
    portfolio: str, label: str, days: int, loss: np.ndarray, by_method: Mapping[str, np.ndarray]
) -> list[dict]:
    """One row per method. The last periods are still open, so they are left out."""
    n, rows = len(loss), []
    score = {m: fz_loss(loss, f[:n, 1], f[:n, 2], ES_LEVEL) for m, f in by_method.items()}
    for method, f in by_method.items():
        row = {
            "portfolio": portfolio,
            "horizon": label,
            "method": method,
            "periods": n,
            "separate_periods": n // days,
        }
        for column, level in ((0, VAR_LEVEL), (1, ES_LEVEL)):
            hit = loss > f[:n, column]
            p, low, high = overlap_test(int(hit.sum()), n, 1 - level, days)
            tag = COLUMNS[column]
            row |= {f"{tag}_breach_rate": hit.mean(), f"{tag}_p": p}
            row |= {f"{tag}_luck_low": low / n, f"{tag}_luck_high": high / n}
        row |= {"avg_var99": f[:n, 0].mean(), "fz_loss": score[method].mean()}
        if method != "sqrt_time":
            stat, p = diebold_mariano(score[method], score["sqrt_time"], days)
            row |= {"dm_vs_sqrt_time": stat, "p_vs_sqrt_time": p}
        rows.append(row)
    return rows
