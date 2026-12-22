import numpy as np
import pytest
from arch import arch_model
from conftest import simulate_garch

from tailrisk.garch import filter_variance, fit_garch


def test_filter_matches_explicit_recursion():
    r = simulate_garch(300, seed=3)
    omega, alpha, gamma, beta, start = 0.02, 0.04, 0.1, 0.87, 1.3
    expected = [omega + (alpha + gamma / 2 + beta) * start]
    for x in r:
        expected.append(omega + (alpha + gamma * (x < 0)) * x**2 + beta * expected[-1])
    np.testing.assert_allclose(filter_variance(r, omega, alpha, gamma, beta, start), expected)


@pytest.mark.parametrize("seed", range(4))
def test_gjr_student_agrees_with_arch_package(seed):
    r = simulate_garch(1500, seed=seed)
    ours = fit_garch(r)
    ref = arch_model(r, mean="Zero", p=1, o=1, q=1, dist="t", rescale=False).fit(disp="off")
    assert ours.loglik >= ref.loglikelihood - 0.05
    np.testing.assert_allclose([ours.alpha, ours.gamma, ours.beta], ref.params.iloc[1:4], atol=0.01)
    assert ours.nu == pytest.approx(ref.params["nu"], rel=0.03)


@pytest.mark.parametrize("seed", range(2))
def test_garch_normal_agrees_with_arch_package(seed):
    r = simulate_garch(1500, gamma=0.0, alpha=0.08, seed=seed)
    ours = fit_garch(r, asymmetric=False, student=False)
    ref = arch_model(r, mean="Zero", p=1, q=1, rescale=False).fit(disp="off")
    assert ours.gamma == 0 and ours.nu is None
    assert ours.loglik >= ref.loglikelihood - 0.05
    np.testing.assert_allclose([ours.alpha, ours.beta], ref.params.iloc[1:3], atol=0.01)


def test_recovers_true_parameters_on_a_long_sample():
    p = fit_garch(simulate_garch(20_000, seed=5))
    np.testing.assert_allclose([p.alpha, p.gamma, p.beta], [0.03, 0.12, 0.88], atol=0.02)
    assert p.nu == pytest.approx(7, abs=1)


def test_estimates_are_always_stationary():
    for seed in range(5):
        assert 0 < fit_garch(simulate_garch(600, seed=seed)).persistence < 1
