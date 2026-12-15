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


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"weights": [1.0, 2.0]}, "expected weights"),
        ({"sigma": np.diag([1.0, -1.0, 1.0])}, "positive definite"),
        ({"sigma": SIGMA + np.triu(np.ones((3, 3)), 1)}, "symmetric"),
        ({"df": 1.0}, "df must be > 1"),
    ],
)
def test_invalid_portfolio(kwargs, message):
    args = {"weights": WEIGHTS, "mu": MU, "sigma": SIGMA} | kwargs
    with pytest.raises(ValueError, match=message):
        Portfolio(**args)
