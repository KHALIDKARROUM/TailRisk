import numpy as np
import pandas as pd
import pytest

from tailrisk.data import US_ASSETS, VIX


def simulate_garch(n, omega=0.02, alpha=0.03, gamma=0.12, beta=0.88, nu=7.0, seed=0):
    """Percent returns from a known GJR-GARCH model with standardised Student-t shocks."""
    rng = np.random.default_rng(seed)
    z = rng.standard_t(nu, n + 500) * np.sqrt((nu - 2) / nu)
    r = np.empty(n + 500)
    s2 = omega / (1 - alpha - gamma / 2 - beta)
    for t in range(n + 500):
        r[t] = np.sqrt(s2) * z[t]
        s2 = omega + (alpha + gamma * (r[t] < 0)) * r[t] ** 2 + beta * s2
    return r[500:]


@pytest.fixture(scope="session")
def prices():
    """Synthetic market with volatility clustering, so no test touches the network."""
    n = 900
    index = pd.bdate_range("2015-01-01", periods=n)
    common = simulate_garch(n, seed=1)
    frame = {}
    for i, asset in enumerate(US_ASSETS):
        own = simulate_garch(n, seed=10 + i)
        frame[asset] = 100 * np.cumprod(1 + (0.7 * common + 0.5 * own) / 100)
    vol = pd.Series(common, index=index).pow(2).ewm(alpha=0.06).mean().pow(0.5)
    out = pd.DataFrame(frame, index=index)
    out[VIX] = 16 * vol
    return out
