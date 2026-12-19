import numpy as np
import pytest
from conftest import BOOK, MU, SIGMA, WEIGHTS, DummyModel, DummyPortfolio, make_model
from scipy import stats

from mcrisk import exact_es, exact_var, portfolios

EXACT = [exact_var, exact_es]


@pytest.mark.parametrize("df", [None, 3.0, 10.0])
@pytest.mark.parametrize("alpha", [0.95, 0.99])
def test_closed_form_matches_numerical_integration(df, alpha):
    m = -WEIGHTS @ MU
    s = np.sqrt(WEIGHTS @ SIGMA @ WEIGHTS)
    loss = stats.norm(m, s) if df is None else stats.t(df, m, s)

    var = exact_var(make_model(df), BOOK, alpha)
    es = exact_es(make_model(df), BOOK, alpha)

    assert var == pytest.approx(loss.ppf(alpha), rel=1e-12)
    assert es == pytest.approx(loss.expect(lambda x: x, lb=var) / (1 - alpha), rel=1e-7)


@pytest.mark.parametrize("exact", EXACT)
def test_student_t_tends_to_gaussian(exact):
    gaussian = exact(make_model(), BOOK, 0.99)
    assert exact(make_model(df=1e7), BOOK, 0.99) == pytest.approx(gaussian, rel=1e-5)


@pytest.mark.parametrize("exact", EXACT)
def test_returns_a_float(exact):
    assert type(exact(make_model(), BOOK, 0.99)) is float


@pytest.mark.parametrize("exact", EXACT)
@pytest.mark.parametrize("alpha", [0.0, 1.0, 1.5, -0.1, np.nan])
def test_rejects_invalid_alpha(exact, alpha):
    with pytest.raises(ValueError, match="alpha must be in"):
        exact(make_model(), BOOK, alpha)


@pytest.mark.parametrize("exact", EXACT)
@pytest.mark.parametrize("alpha", ["0.99", True, np.array([0.99]), None])
def test_alpha_must_be_a_real_number(exact, alpha):
    with pytest.raises(TypeError, match="alpha must be a real number"):
        exact(make_model(), BOOK, alpha)


@pytest.mark.parametrize("exact", EXACT)
@pytest.mark.parametrize(
    "model, portfolio, message",
    [
        (make_model(), portfolios.Linear(WEIGHTS[:2]), r"3 risk factor\(s\) but .* 2 position"),
        (make_model(), portfolios.Linear(1e200 * WEIGHTS), "the loss scale overflowed"),
        (make_model(5.0), portfolios.Linear(1e200 * WEIGHTS), "the loss scale overflowed"),
    ],
)
def test_invalid_pair(exact, model, portfolio, message):
    with pytest.raises(ValueError, match=message):
        exact(model, portfolio, 0.99)


@pytest.mark.parametrize("exact", EXACT)
@pytest.mark.parametrize(
    "model, portfolio, message",
    [
        (object(), BOOK, "model must be a mcrisk.models.Model, got object"),
        (BOOK, make_model(), "model must be a mcrisk.models.Model, got Linear"),
        (make_model(), WEIGHTS, "portfolio must be a mcrisk.portfolios.Portfolio, got ndarray"),
    ],
)
def test_wrong_types(exact, model, portfolio, message):
    with pytest.raises(TypeError, match=message):
        exact(model, portfolio, 0.99)


@pytest.mark.parametrize("exact", EXACT)
@pytest.mark.parametrize(
    "model, portfolio, message",
    [
        (DummyModel(), BOOK, "does not support a DummyModel model with a Linear portfolio"),
        (make_model(), DummyPortfolio(), "does not support a Normal model with a DummyPortfolio"),
    ],
)
def test_unsupported_pair(exact, model, portfolio, message):
    with pytest.raises(NotImplementedError, match=f"{exact.__name__} {message}"):
        exact(model, portfolio, 0.99)
