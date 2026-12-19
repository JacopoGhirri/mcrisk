"""Multi-period losses (``horizon=``) and square-root-of-time scaling.

Horizons 5 (a week of daily P&L) and 22 (a month). Gaussian results are
checked against the closed form; Student-t results, which have no closed form
in mcrisk, against the characteristic-function reference in ``student_t_sum``.
"""

import math

import numpy as np
import pytest
from conftest import BOOK, MU, SIGMA, WEIGHTS, make_model
from scipy import integrate, stats
from student_t_sum import StudentTSum

from mcrisk import (
    Estimate,
    exact_es,
    exact_var,
    models,
    portfolios,
    simulate_losses,
    sqrt_time,
    var,
    var_es,
)

HORIZONS = [5, 22]
DF = 5.0
M = -WEIGHTS @ MU  # one-period loss: M + S X
S = math.sqrt(WEIGHTS @ SIGMA @ WEIGHTS)
EXACT = [exact_var, exact_es]


def student_t_var_es(h, alpha):
    """Exact VaR and ES of the ``h``-period Student-t loss ``h M + S (X_1 + ... + X_h)``."""
    total = StudentTSum(DF, h)
    return h * M + S * total.ppf(alpha), h * M + S * total.es(alpha)


# The reference itself ------------------------------------------------------


@pytest.mark.parametrize("df", [3.0, 5.0, 10.0])
@pytest.mark.parametrize("alpha", [0.95, 0.99, 0.999])
def test_reference_is_student_t_for_one_period(df, alpha):
    q = stats.t.ppf(alpha, df)
    es = stats.t.pdf(q, df) * (df + q**2) / ((df - 1) * (1 - alpha))
    one = StudentTSum(df, 1)
    assert one.ppf(alpha) == pytest.approx(q, rel=1e-11)
    assert one.es(alpha) == pytest.approx(es, rel=1e-7)


@pytest.mark.parametrize("x", [0.5, 2.0, 5.0, 10.0])
def test_reference_matches_convolution_for_two_periods(x):
    def integrand(y):
        return stats.t.pdf(y, DF) * stats.t.cdf(x - y, DF)

    convolution = integrate.quad(integrand, -np.inf, np.inf, epsabs=1e-14, limit=500)[0]
    assert StudentTSum(DF, 2).cdf(x) == pytest.approx(convolution, abs=1e-12)


def test_reference_tends_to_gaussian():
    h = 1000
    sd = math.sqrt(h * DF / (DF - 2))
    assert StudentTSum(DF, h).ppf(0.95) == pytest.approx(sd * stats.norm.ppf(0.95), rel=1e-3)


# Closed forms ---------------------------------------------------------------


@pytest.mark.parametrize("h", HORIZONS)
@pytest.mark.parametrize("alpha", [0.95, 0.99])
def test_gaussian_closed_form_is_the_summed_loss(h, alpha):
    loss = stats.norm(h * M, math.sqrt(h) * S)
    v = exact_var(make_model(), BOOK, alpha, horizon=h)
    assert v == pytest.approx(loss.ppf(alpha), rel=1e-12)
    expected_es = loss.expect(lambda x: x, lb=v) / (1 - alpha)
    assert exact_es(make_model(), BOOK, alpha, horizon=h) == pytest.approx(expected_es, rel=1e-7)


@pytest.mark.parametrize("exact", EXACT)
@pytest.mark.parametrize("df", [None, DF])
def test_horizon_one_is_the_default(exact, df):
    model = make_model(df)
    assert exact(model, BOOK, 0.99, horizon=1) == exact(model, BOOK, 0.99)


@pytest.mark.parametrize("exact", EXACT)
@pytest.mark.parametrize("h", HORIZONS)
def test_student_t_closed_form_is_not_implemented_beyond_one_period(exact, h):
    message = (
        f"{exact.__name__} does not support horizon > 1 for a StudentT model; "
        rf"estimate it with simulate_losses\(\.\.\., horizon={h}\)"
    )
    with pytest.raises(NotImplementedError, match=message):
        exact(make_model(DF), BOOK, 0.99, horizon=h)


# Monte Carlo ----------------------------------------------------------------


@pytest.mark.parametrize("h", HORIZONS)
@pytest.mark.parametrize("df", [None, DF])
def test_confidence_intervals_contain_exact_values(h, df):
    losses = simulate_losses(make_model(df), BOOK, 1_000_000, seed=h, horizon=h)
    v, es = var_es(losses, 0.99, ci_level=0.99)
    if df is None:
        exact_v = exact_var(make_model(), BOOK, 0.99, horizon=h)
        exact_s = exact_es(make_model(), BOOK, 0.99, horizon=h)
    else:
        exact_v, exact_s = student_t_var_es(h, 0.99)
    assert v.ci[0] <= exact_v <= v.ci[1]
    assert es.ci[0] <= exact_s <= es.ci[1]


@pytest.mark.parametrize("h", HORIZONS)
def test_student_t_sum_is_not_student_t(h):
    # The h-period Student-t loss is not Student-t: neither sqrt(h) scaling of
    # the one-period t nor a t matching its variance and kurtosis gives its VaR.
    true_var = student_t_var_es(h, 0.99)[0]
    scaled = sqrt_time(exact_var(make_model(DF), BOOK, 0.99), h)
    mm_df = h * (DF - 4) + 4  # excess kurtosis 6 / (DF - 4) / h
    mm_scale = S * math.sqrt(h * DF / (DF - 2) * (mm_df - 2) / mm_df)
    moment_matched = h * M + mm_scale * stats.t.ppf(0.99, mm_df)
    for wrong in (scaled, moment_matched):
        assert abs(wrong - true_var) > 1e-3 * abs(true_var)  # the reference is good to 1e-10

    losses = simulate_losses(make_model(DF), BOOK, 1_000_000, seed=0, horizon=h)
    estimate = var(losses, 0.99, ci_level=0.999)
    assert not estimate.ci[0] <= scaled <= estimate.ci[1]


@pytest.mark.parametrize("h", HORIZONS)
@pytest.mark.parametrize("df", [None, DF])
def test_moments_add_up_over_periods(h, df):
    n = 400_000
    losses = simulate_losses(make_model(df), BOOK, n, seed=1, horizon=h)
    variance = h * S**2 * (1 if df is None else df / (df - 2))
    assert losses.mean() == pytest.approx(h * M, abs=5 * math.sqrt(variance / n))
    assert losses.var() == pytest.approx(variance, rel=0.01 if df is None else 0.05)


@pytest.mark.parametrize("df", [None, DF])
def test_simulation_horizon_one_is_the_default(df):
    model = make_model(df)
    np.testing.assert_array_equal(
        simulate_losses(model, BOOK, 50_000, seed=2),
        simulate_losses(model, BOOK, 50_000, seed=2, horizon=1),
    )


@pytest.mark.parametrize("df", [None, DF])
def test_multi_period_results_do_not_depend_on_thread_count(df):
    model = make_model(df)
    one = simulate_losses(model, BOOK, 100_000, seed=3, threads=1, horizon=22)
    many = simulate_losses(model, BOOK, 100_000, seed=3, threads=64, horizon=22)
    np.testing.assert_array_equal(one, many)


# Argument checks ------------------------------------------------------------

CALLS = [
    lambda m, h: simulate_losses(m, BOOK, 100, seed=0, horizon=h),
    lambda m, h: exact_var(m, BOOK, 0.99, horizon=h),
    lambda m, h: exact_es(m, BOOK, 0.99, horizon=h),
]


HORIZON_RANGE = rf"horizon must be in \[1, {2**53}\]"


@pytest.mark.parametrize("call", CALLS)
@pytest.mark.parametrize("h", [0, -1, 2**53 + 1, 2**64, 10**400])
def test_horizon_must_be_in_range(call, h):
    # Large integers too: they must not reach float or usize conversions.
    with pytest.raises(ValueError, match=f"{HORIZON_RANGE}, got {h}"):
        call(make_model(), h)


@pytest.mark.parametrize("exact", EXACT)
def test_largest_horizon_is_accepted(exact):
    assert math.isfinite(exact(make_model(), BOOK, 0.99, horizon=2**53))


@pytest.mark.parametrize("call", CALLS)
@pytest.mark.parametrize("h", [5.0, 1.5, True, "5", None])
def test_horizon_must_be_an_integer(call, h):
    with pytest.raises(TypeError, match="horizon must be an integer"):
        call(make_model(), h)


@pytest.mark.parametrize("call", CALLS)
def test_horizon_overflow_is_an_error(call):
    # The one-period loss scale is finite, 100 periods of it are not.
    model = models.Normal(np.array([1e307, 0.0, 0.0]), SIGMA)
    call(model, 1)
    with pytest.raises(ValueError, match="the loss scale overflowed"):
        call(model, 100)


def test_gaussian_shortcut_does_not_overflow_unused_factors():
    # h * mean overflows in a factor with zero weight; the loss itself is fine.
    model = models.Normal(np.array([1e307, 0.0]), np.eye(2))
    book = portfolios.Linear(np.array([0.0, 1.0]))
    losses = simulate_losses(model, book, 100_000, seed=0, horizon=100)
    assert np.isfinite(losses).all()
    assert losses.mean() == pytest.approx(0.0, abs=5 * math.sqrt(100 / losses.size))
    assert losses.var() == pytest.approx(100.0, rel=0.02)
    assert exact_var(model, book, 0.99, horizon=100) == pytest.approx(10 * stats.norm.ppf(0.99))


def test_gaussian_shortcut_does_not_overflow_weighted_terms():
    # h * mean is finite, but weights * h * mean overflow to +inf and -inf, which
    # would add up to NaN. Stepping through the periods keeps the losses finite,
    # as they are with horizon=1 (at this scale the noise is lost to rounding).
    model = models.Normal(np.array([1e305, -1e305]), np.eye(2))
    book = portfolios.Linear(np.array([10.0, 10.0]))
    for h in (1, 1000):
        assert np.isfinite(simulate_losses(model, book, 10_000, seed=0, horizon=h)).all()
    assert math.isfinite(exact_var(model, book, 0.99, horizon=1000))


# A valid covariance (it has a Cholesky factor) and a book along its smallest
# eigenvector, for which w' cov w is at rounding level: -3.7e-17 with OpenBLAS.
NEAR_SINGULAR_COV = np.array(
    [
        [
            1.1209841150510806,
            -0.2507863278010219,
            -0.16261147046031194,
            0.6849484326444755,
            0.16542160702072478,
        ],
        [
            -0.2507863278010219,
            0.5725312661768321,
            -0.06260219320415292,
            0.06390321049745604,
            0.373879762176655,
        ],
        [
            -0.16261147046031194,
            -0.06260219320415292,
            1.0738328511228468,
            -0.32094094835109627,
            0.05499218048134813,
        ],
        [
            0.6849484326444755,
            0.06390321049745604,
            -0.32094094835109627,
            0.5430839816055592,
            0.2751771823003233,
        ],
        [
            0.16542160702072478,
            0.373879762176655,
            0.05499218048134813,
            0.2751771823003233,
            0.8235034617809948,
        ],
    ]
)
HEDGED_BOOK = portfolios.Linear(
    [
        -0.5180984160769431,
        -0.26634216678138056,
        0.14706798419021075,
        0.7977255680795727,
        -0.05138878779571479,
    ]
)


@pytest.mark.parametrize("df", [None, DF])
@pytest.mark.parametrize("h", [1, 5])
def test_nearly_singular_matrix_gives_a_finite_loss_scale(df, h):
    w = HEDGED_BOOK.weights
    assert abs(w @ NEAR_SINGULAR_COV @ w) < 1e-15  # its sign is down to rounding
    loc = np.zeros(5)
    model = (
        models.Normal(loc, NEAR_SINGULAR_COV)
        if df is None
        else models.StudentT(loc, NEAR_SINGULAR_COV, df)
    )
    losses = simulate_losses(model, HEDGED_BOOK, 1000, seed=0, horizon=h)
    assert np.isfinite(losses).all()
    if df is None or h == 1:
        for exact in EXACT:
            assert math.isfinite(exact(model, HEDGED_BOOK, 0.99, horizon=h))


def test_horizon_is_keyword_only():
    with pytest.raises(TypeError, match="positional"):
        exact_var(make_model(), BOOK, 0.99, 5)


# Square-root-of-time scaling ------------------------------------------------


@pytest.mark.parametrize("exact", EXACT)
@pytest.mark.parametrize("h", HORIZONS)
def test_sqrt_time_is_exact_for_zero_mean_gaussian(exact, h):
    model = models.Normal(np.zeros(3), SIGMA)
    assert sqrt_time(exact(model, BOOK, 0.99), h) == pytest.approx(
        exact(model, BOOK, 0.99, horizon=h), rel=1e-12
    )


@pytest.mark.parametrize("h", HORIZONS)
def test_sqrt_time_misses_a_non_zero_mean(h):
    # The mean adds up linearly: h M rather than sqrt(h) M.
    scaled = sqrt_time(exact_var(make_model(), BOOK, 0.99), h)
    exact = exact_var(make_model(), BOOK, 0.99, horizon=h)
    assert scaled - exact == pytest.approx((math.sqrt(h) - h) * M, rel=1e-9)


def test_sqrt_time_scales_an_estimate():
    estimate = var(simulate_losses(make_model(), BOOK, 10_000, seed=0), 0.95, ci_level=0.9)
    scaled = sqrt_time(estimate, 4)
    assert isinstance(scaled, Estimate)
    assert scaled.value == 2 * estimate.value
    assert scaled.ci == (2 * estimate.ci[0], 2 * estimate.ci[1])
    assert (scaled.alpha, scaled.ci_level, scaled.n) == (0.95, 0.9, 10_000)


@pytest.mark.parametrize("risk", [3, 3.0, np.float64(3.0), np.int32(3)])
def test_sqrt_time_returns_a_float_for_a_number(risk):
    result = sqrt_time(risk, 4)
    assert type(result) is float
    assert result == 6.0
    assert sqrt_time(risk, 1) == 3.0


@pytest.mark.parametrize("risk", ["1", None, True, np.array([1.0]), 1j])
def test_sqrt_time_rejects_non_numbers(risk):
    with pytest.raises(TypeError, match="risk must be a real number or an Estimate"):
        sqrt_time(risk, 5)


@pytest.mark.parametrize("risk", [np.nan, np.inf, -np.inf])
def test_sqrt_time_rejects_non_finite_values(risk):
    with pytest.raises(ValueError, match="risk must be finite"):
        sqrt_time(risk, 5)


def test_sqrt_time_checks_the_horizon_and_overflow():
    for h in (0, 2**53 + 1, 10**400):
        with pytest.raises(ValueError, match=f"{HORIZON_RANGE}, got {h}"):
            sqrt_time(1.0, h)
    with pytest.raises(TypeError, match="horizon must be an integer"):
        sqrt_time(1.0, 2.0)
    with pytest.raises(ValueError, match="overflowed"):
        sqrt_time(1e308, 4)
