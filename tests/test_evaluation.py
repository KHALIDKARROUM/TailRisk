import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from tailrisk.evaluation import (
    basel_capital,
    christoffersen,
    diebold_mariano,
    es_residual_test,
    fz_loss,
    kupiec,
    model_confidence_set,
    quantile_loss,
    rolling_breaches,
    traffic_light,
)
from tailrisk.tails import normal_tail


def flags(n, x):
    b = np.zeros(n, dtype=int)
    b[:x] = 1
    return b


def test_kupiec_likelihood_ratio_by_hand():
    # 250 days, 7 breaches at 1%: LR = 5.497 (textbook example), p = 0.019.
    assert kupiec(flags(250, 7), 0.01) == pytest.approx(0.0190, abs=2e-4)
    assert kupiec(flags(1000, 10), 0.01) == pytest.approx(1.0)
    assert kupiec(flags(250, 0), 0.01) == pytest.approx(0.0250, abs=2e-4)


def test_kupiec_has_the_right_size():
    rng = np.random.default_rng(0)
    p = np.array([kupiec(rng.random(4000) < 0.01, 0.01) for _ in range(2000)])
    assert np.mean(p < 0.05) == pytest.approx(0.05, abs=0.02)


def test_christoffersen_flags_clusters_only():
    spread, clustered = np.zeros(2000), np.zeros(2000)
    spread[::100] = 1
    clustered[500:520] = 1
    assert christoffersen(spread) > 0.3
    assert christoffersen(clustered) < 1e-6
    assert christoffersen(np.zeros(100)) == 1.0


def test_es_test_accepts_the_truth_and_rejects_understatement():
    loss = np.random.default_rng(1).standard_normal(20_000)
    var, es = (np.full(len(loss), v) for v in normal_tail(0.975))
    gap, p = es_residual_test(loss, var, es)
    assert abs(gap) < 0.02 and p > 0.05
    gap, p = es_residual_test(loss, var, 0.95 * es)
    assert gap > 0.03 and p < 0.01


def test_scores_are_minimised_by_the_true_forecast():
    loss = np.random.default_rng(2).standard_normal(200_000)
    var, es = normal_tail(0.975)
    best_fz = fz_loss(loss, np.full_like(loss, var), np.full_like(loss, es), 0.975).mean()
    best_tick = quantile_loss(loss, np.full_like(loss, var), 0.975).mean()
    for k in (0.8, 0.9, 1.1, 1.25):
        v, e = np.full_like(loss, k * var), np.full_like(loss, k * es)
        assert fz_loss(loss, v, e, 0.975).mean() > best_fz
        assert quantile_loss(loss, v, 0.975).mean() > best_tick


def test_diebold_mariano_sign_and_significance():
    rng = np.random.default_rng(3)
    base = rng.normal(size=3000)
    stat, p = diebold_mariano(base + rng.normal(size=3000), base + 0.2 + rng.normal(size=3000))
    assert stat < 0 and p < 0.001
    stat, p = diebold_mariano(rng.normal(size=3000), rng.normal(size=3000))
    assert abs(stat) < 3 and p > 0.002


def test_model_confidence_set_drops_the_bad_model():
    rng = np.random.default_rng(4)
    noise = rng.normal(size=1500)
    losses = pd.DataFrame({"good": noise, "same": noise + rng.normal(0, 0.1, 1500)})
    losses["bad"] = noise + 0.3 + rng.normal(0, 0.1, 1500)
    p = model_confidence_set(losses, reps=300)
    assert p["bad"] < 0.10 and p["good"] >= 0.10


def test_traffic_light_boundaries():
    assert list(traffic_light(pd.Series([0, 4, 5, 9, 10, 40]))) == [
        "green",
        "green",
        "yellow",
        "yellow",
        "red",
        "red",
    ]


def test_rolling_breaches_counts_250_days():
    b = pd.Series(flags(300, 3))
    counts = rolling_breaches(b)
    assert len(counts) == 51 and counts.iloc[0] == 3 and counts.iloc[-1] == 0


def test_capital_multiplier_by_hand():
    var = pd.Series(np.full(400, 0.02))
    calm = basel_capital(var, pd.Series(flags(400, 0)))
    np.testing.assert_allclose(calm, np.sqrt(10) * 3 * 0.02)
    # Ten breaches in the window move the bank to the red zone and the multiplier to 4.
    red = basel_capital(var, pd.Series(flags(400, 10)))
    assert red.iloc[0] == pytest.approx(np.sqrt(10) * 4 * 0.02)
    assert red.iloc[-1] == pytest.approx(np.sqrt(10) * 3 * 0.02)


def test_normal_constant_sanity():
    assert norm.ppf(0.99) == pytest.approx(normal_tail(0.99)[0])
