"""Delta-gamma portfolios: moments, horizons, Linear equivalence, validation."""

import dataclasses

import numpy as np
import pytest
from conftest import BOOK, MU, SIGMA, make_model, with_entry
from reference import numpy_impl

from mcrisk import exact_es, exact_var, models, portfolios, simulate_losses, var_es
from mcrisk._estimators import _tail

DELTA = np.array([1.0, -0.5, 2.0])
GAMMA = np.array([[4.0, 1.0, -2.0], [1.0, -3.0, 0.5], [-2.0, 0.5, 6.0]]) * 5.0
QUAD = portfolios.Quadratic(DELTA, GAMMA)
DF = 6.0


def gaussian_moments(h=1):
    """Mean and variance of the loss for R ~ N(h mu, h Sigma)."""
    mu, cov = h * MU, h * SIGMA
    mean = -(DELTA @ mu + 0.5 * mu @ GAMMA @ mu + 0.5 * np.trace(GAMMA @ cov))
    a = DELTA + GAMMA @ mu
    gs = GAMMA @ cov
    var = a @ cov @ a + 0.5 * np.trace(gs @ gs)
    return mean, var


@pytest.mark.parametrize("h", [1, 5])
def test_gaussian_moments(h):
    losses = simulate_losses(make_model(), QUAD, 2_000_000, seed=1, horizon=h)
    mean, var = gaussian_moments(h)
    assert losses.mean() == pytest.approx(mean, abs=6 * np.sqrt(var / losses.size))
    assert losses.var() == pytest.approx(var, rel=0.03)


def test_student_t_mean():
    # E[R R'] = nu/(nu-2) Sigma + mu mu', so E[loss] follows with the covariance rescaled.
    cov = DF / (DF - 2) * SIGMA
    mean = -(DELTA @ MU + 0.5 * MU @ GAMMA @ MU + 0.5 * np.trace(GAMMA @ cov))
    losses = simulate_losses(make_model(DF), QUAD, 4_000_000, seed=2)
    assert losses.mean() == pytest.approx(mean, abs=6 * losses.std() / np.sqrt(losses.size))


@pytest.mark.parametrize("df", [None, DF])
@pytest.mark.parametrize("h", [1, 4])
def test_zero_gamma_reproduces_linear(df, h):
    zero = portfolios.Quadratic(BOOK.weights, np.zeros((3, 3)))
    a = simulate_losses(make_model(df), zero, 50_000, seed=3, horizon=h)
    b = simulate_losses(make_model(df), BOOK, 50_000, seed=3, horizon=h)
    np.testing.assert_allclose(a, b, rtol=0, atol=1e-12)


@pytest.mark.parametrize("df", [None, DF])
def test_seed_and_threads(df):
    runs = [
        simulate_losses(make_model(df), QUAD, 100_000, seed=4, threads=t, horizon=3) for t in (1, 4)
    ]
    np.testing.assert_array_equal(*runs)


def test_gaussian_horizon_shortcut_matches_stepwise_distribution():
    # Normal horizon 3 draws once from N(3 mu, 3 Sigma); Student-t cannot, but the
    # Normal result must match the stepwise NumPy reference in distribution.
    ours = simulate_losses(make_model(), QUAD, 1_000_000, seed=5, horizon=3)
    ref = numpy_impl.simulate_quadratic_losses(
        DELTA, GAMMA, MU, make_model().chol, None, 1_000_000, 5, horizon=3
    )
    (v, es), (rv, res) = (var_es(x, 0.99, ci_level=0.99) for x in (ours, ref))
    assert v.ci[0] <= rv.value <= v.ci[1]
    assert es.ci[0] <= res.value <= es.ci[1]


@pytest.mark.parametrize("df", [None, DF])
@pytest.mark.parametrize("h", [1, 3])
def test_intervals_contain_numpy_reference(df, h):
    model = make_model(df)
    ours = simulate_losses(model, QUAD, 1_000_000, seed=6, horizon=h)
    big = numpy_impl.simulate_quadratic_losses(
        DELTA, GAMMA, MU, model.chol, df, 4_000_000, 7, horizon=h
    )
    ref = _tail(big, 0.99, 0.99, tail_stats=numpy_impl.tail_stats)
    v, es = var_es(ours, 0.99, ci_level=0.99)
    assert v.ci[0] <= ref.var().value <= v.ci[1]
    assert es.ci[0] <= ref.es().value <= es.ci[1]


@pytest.mark.parametrize("exact", [exact_var, exact_es])
def test_no_closed_form(exact):
    with pytest.raises(NotImplementedError, match="Quadratic"):
        exact(make_model(), QUAD, 0.99)


def test_overflow_is_an_error():
    huge = portfolios.Quadratic(DELTA, GAMMA * 1e305)
    with pytest.raises(ValueError, match="overflow"):
        simulate_losses(make_model(), huge, 10, seed=0)


def test_dimension_mismatch():
    with pytest.raises(ValueError, match="risk factor"):
        simulate_losses(models.Normal(MU[:2], SIGMA[:2, :2]), QUAD, 10, seed=0)


@pytest.mark.parametrize(
    "delta, gamma, message",
    [
        (DELTA[:, None], GAMMA, "delta must be 1-D"),
        ([], np.zeros((0, 0)), "at least one position"),
        (DELTA, GAMMA[0], "gamma must be 2-D"),
        (DELTA, GAMMA[:2, :2], r"gamma must have shape \(3, 3\)"),
        (DELTA, GAMMA[:, :2], r"gamma must have shape \(3, 3\)"),
        (DELTA, with_entry(GAMMA, (0, 1), 100.0), "gamma must be symmetric"),
        (with_entry(DELTA, 1, np.nan), GAMMA, r"delta\[1\] = nan"),
        (DELTA, with_entry(GAMMA, (1, 1), np.inf), r"gamma\[1, 1\] = inf"),
    ],
)
def test_invalid(delta, gamma, message):
    with pytest.raises(ValueError, match=message):
        portfolios.Quadratic(delta, gamma)


def test_wrong_types():
    with pytest.raises(TypeError, match="gamma must hold real numbers"):
        portfolios.Quadratic(DELTA, GAMMA.astype(str))
    with pytest.raises(TypeError, match="delta must hold real numbers"):
        portfolios.Quadratic(DELTA + 1j, GAMMA)


def test_rounding_asymmetry_is_symmetrized_and_inputs_are_isolated():
    noisy = GAMMA.copy()
    noisy[0, 1] += 1e-12
    gamma = noisy.copy()
    p = portfolios.Quadratic(DELTA, gamma)
    gamma[0, 0] = 99.0
    np.testing.assert_array_equal(p.gamma, p.gamma.T)
    np.testing.assert_allclose(p.gamma, GAMMA, atol=1e-11)
    assert p.dim == 3 and isinstance(p, portfolios.Portfolio)
    with pytest.raises(ValueError, match="read-only"):
        p.gamma[0, 0] = 0.0
    with pytest.raises(dataclasses.FrozenInstanceError):
        p.delta = DELTA
