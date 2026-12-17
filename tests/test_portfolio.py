import numpy as np
import pytest
from conftest import MU, SIGMA, WEIGHTS, make_portfolio
from scipy import stats

from mcrisk import Portfolio


@pytest.mark.parametrize("df", [None, 3.0, 10.0])
@pytest.mark.parametrize("alpha", [0.95, 0.99])
def test_exact_var_es_matches_numerical_integration(df, alpha):
    m = -WEIGHTS @ MU
    s = np.sqrt(WEIGHTS @ SIGMA @ WEIGHTS)
    loss = stats.norm(m, s) if df is None else stats.t(df, m, s)

    var, es = make_portfolio(df).exact_var_es(alpha)

    assert var == pytest.approx(loss.ppf(alpha), rel=1e-12)
    assert es == pytest.approx(loss.expect(lambda x: x, lb=var) / (1 - alpha), rel=1e-7)


def test_student_t_tends_to_gaussian():
    gaussian = make_portfolio().exact_var_es(0.99)
    assert make_portfolio(df=1e7).exact_var_es(0.99) == pytest.approx(gaussian, rel=1e-5)


def with_entry(array, index, value):
    array = np.array(array, dtype=float)
    array[index] = value
    return array


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"weights": [1.0, 2.0]}, "expected weights"),
        ({"weights": WEIGHTS[:, None]}, "weights must be 1-D"),
        ({"weights": [], "mu": [], "sigma": np.zeros((0, 0))}, "at least one asset"),
        ({"weights": with_entry(WEIGHTS, 1, np.nan)}, r"weights\[1\] = nan"),
        ({"mu": with_entry(MU, 0, np.inf)}, r"mu\[0\] = inf"),
        ({"sigma": with_entry(SIGMA, (1, 1), np.nan)}, r"sigma\[1, 1\] = nan"),
        ({"sigma": np.diag([1.0, -1.0, 1.0])}, "positive definite"),
        ({"sigma": SIGMA + np.triu(np.ones((3, 3)), 1)}, "symmetric"),
        ({"sigma": 1e-12 * (SIGMA + np.triu(np.ones((3, 3)), 1))}, "symmetric"),
        ({"df": 1.0}, "df must be > 1"),
        ({"df": np.nan}, "df must be > 1"),
        ({"df": np.inf}, "df=None for Gaussian"),
        ({"weights": 1e200 * WEIGHTS}, "overflowed"),
    ],
)
def test_invalid_portfolio(kwargs, message):
    args = {"weights": WEIGHTS, "mu": MU, "sigma": SIGMA} | kwargs
    with pytest.raises(ValueError, match=message):
        Portfolio(**args)


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"weights": WEIGHTS + 1j}, "weights must hold real numbers"),
        ({"mu": [True, False, True]}, "mu must hold real numbers"),
        ({"sigma": SIGMA.astype(str)}, "sigma must hold real numbers"),
        ({"df": True}, "df must be a real number"),
        ({"df": "5"}, "df must be a real number"),
    ],
)
def test_wrong_types(kwargs, message):
    args = {"weights": WEIGHTS, "mu": MU, "sigma": SIGMA} | kwargs
    with pytest.raises(TypeError, match=message):
        Portfolio(**args)


def test_portfolio_is_isolated_from_its_inputs():
    weights, mu, sigma = WEIGHTS.copy(), MU.copy(), SIGMA.copy()
    portfolio = Portfolio(weights, mu, sigma, df=5)
    weights[0] = mu[0] = sigma[0, 0] = 100.0
    np.testing.assert_array_equal(portfolio.weights, WEIGHTS)
    np.testing.assert_array_equal(portfolio.mu, MU)
    np.testing.assert_array_equal(portfolio.sigma, SIGMA)
    assert isinstance(portfolio.df, float)
    for array in (portfolio.weights, portfolio.mu, portfolio.sigma, portfolio.chol):
        with pytest.raises(ValueError, match="read-only"):
            array[0] = 0.0


def test_nearly_symmetric_sigma_is_symmetrized():
    sigma = SIGMA.copy()
    sigma[0, 1] *= 1 + 1e-12
    portfolio = Portfolio(WEIGHTS, MU, sigma)
    np.testing.assert_array_equal(portfolio.sigma, portfolio.sigma.T)
    np.testing.assert_allclose(portfolio.chol @ portfolio.chol.T, portfolio.sigma, rtol=1e-14)


@pytest.mark.parametrize("alpha", [0.0, 1.0, 1.5, -0.1, np.nan])
def test_exact_var_es_rejects_invalid_alpha(alpha):
    with pytest.raises(ValueError, match="alpha must be in"):
        make_portfolio().exact_var_es(alpha)
