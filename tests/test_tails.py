import numpy as np
import pytest
from scipy.stats import genpareto

from tailrisk.tails import empirical_tail, evt_tail, fit_gpd, normal_tail, student_tail


def test_normal_tail_known_values():
    assert normal_tail(0.99)[0] == pytest.approx(2.3263, abs=1e-4)
    assert normal_tail(0.975)[1] == pytest.approx(2.3378, abs=1e-4)


@pytest.mark.parametrize("nu", [4.0, 8.0])
def test_student_tail_matches_simulation(nu):
    z = np.random.default_rng(0).standard_t(nu, 2_000_000) * np.sqrt((nu - 2) / nu)
    np.testing.assert_allclose(student_tail(0.975, nu), empirical_tail(z, 0.975), rtol=0.01)


def test_student_tail_tends_to_normal():
    np.testing.assert_allclose(student_tail(0.99, 1e6), normal_tail(0.99), rtol=1e-4)


def test_empirical_tail_by_hand():
    var, es = empirical_tail(np.arange(1, 102, dtype=float), 0.95)
    assert var == 96 and es == np.mean([96, 97, 98, 99, 100, 101])


def test_gpd_fit_recovers_parameters():
    x = genpareto.rvs(0.2, scale=1.5, size=20_000, random_state=1)
    xi, beta = fit_gpd(x)
    assert xi == pytest.approx(0.2, abs=0.03) and beta == pytest.approx(1.5, abs=0.05)


def test_evt_extrapolates_a_heavy_tail():
    nu = 5.0
    z = np.random.default_rng(2).standard_t(nu, 100_000) * np.sqrt((nu - 2) / nu)
    (var99, _), (_, es975) = evt_tail(z, (0.99, 0.975))
    assert var99 == pytest.approx(student_tail(0.99, nu)[0], rel=0.03)
    assert es975 == pytest.approx(student_tail(0.975, nu)[1], rel=0.03)
