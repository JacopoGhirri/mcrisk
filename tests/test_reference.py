import importlib

import numpy as np
import pytest
from conftest import BOOK, MU, SIGMA, WEIGHTS, make_model
from student_t_sum import StudentTSum

from mcrisk import exact_es, exact_var
from mcrisk._estimators import _tail


@pytest.fixture(params=["numpy", "numba"])
def impl(request):
    if request.param == "numba":
        pytest.importorskip("numba")
    return importlib.import_module(f"reference.{request.param}_impl")


def simulate(impl, df, n, seed, threads=None, horizon=1):
    return impl.simulate_losses(WEIGHTS, MU, make_model(df).chol, df, n, seed, threads, horizon)


def estimates(losses, alpha, ci_level=0.95, impl=None):
    tail_stats = {} if impl is None else {"tail_stats": impl.tail_stats}
    tail = _tail(losses, alpha, ci_level, **tail_stats)
    return tail.var(), tail.es()


def test_estimates_agree_with_rust_on_the_same_losses(impl):
    losses = np.random.default_rng(0).standard_t(4, 100_001)
    (var, es), (rust_var, rust_es) = estimates(losses, 0.99, impl=impl), estimates(losses, 0.99)
    assert var == rust_var
    assert es.ci == pytest.approx(rust_es.ci, rel=1e-12)
    assert es.value == pytest.approx(rust_es.value, rel=1e-12)


@pytest.mark.parametrize("df", [None, 5.0])
def test_confidence_intervals_contain_closed_form(impl, df):
    model = make_model(df)
    losses = simulate(impl, df, 1_000_000, seed=1)
    var, es = estimates(losses, 0.99, 0.99, impl)

    assert var.ci[0] < var.value < var.ci[1]
    assert es.ci[0] < es.value < es.ci[1]
    assert var.ci[0] <= exact_var(model, BOOK, 0.99) <= var.ci[1]
    assert es.ci[0] <= exact_es(model, BOOK, 0.99) <= es.ci[1]


@pytest.mark.parametrize("df", [None, 5.0])
def test_multi_period_intervals_contain_exact_values(impl, df):
    h = 5
    losses = simulate(impl, df, 1_000_000, seed=2, horizon=h)
    var, es = estimates(losses, 0.99, 0.99, impl)

    if df is None:
        exact = exact_var(make_model(), BOOK, 0.99, horizon=h)
        exact_tail = exact_es(make_model(), BOOK, 0.99, horizon=h)
    else:
        # Student-t periods: the reference distribution of their sum.
        m, s, total = -WEIGHTS @ MU, np.sqrt(WEIGHTS @ SIGMA @ WEIGHTS), StudentTSum(df, h)
        exact, exact_tail = h * m + s * total.ppf(0.99), h * m + s * total.es(0.99)
    assert var.ci[0] <= exact <= var.ci[1]
    assert es.ci[0] <= exact_tail <= es.ci[1]


def test_numba_results_do_not_depend_on_thread_count():
    pytest.importorskip("numba")
    from reference import numba_impl

    one = simulate(numba_impl, 4.0, 200_000, seed=3, threads=1)
    many = simulate(numba_impl, 4.0, 200_000, seed=3, threads=64)
    np.testing.assert_array_equal(one, many)


def test_seed_controls_the_stream(impl):
    # Several RNG blocks per run (for Numba), so overlapping streams would show up.
    a, b, c = (simulate(impl, None, 200_000, seed=s) for s in (5, 5, 6))
    np.testing.assert_array_equal(a, b)
    assert np.intersect1d(a, c).size == 0


def test_var_rank_is_exact(impl):
    # 10000 * 0.56 is 5600.000000000001 in floats; the VaR is still L_(5600).
    losses = np.arange(10_000.0, 0.0, -1.0)
    assert estimates(losses, 0.56, impl=impl)[0].value == 5600.0


def test_estimate_overflow_is_an_error(impl):
    losses = np.concatenate([np.zeros(10_000), [1e308, -1e308]])
    with pytest.raises(ValueError, match="overflowed"), np.errstate(all="ignore"):
        estimates(losses, 0.9, impl=impl)
