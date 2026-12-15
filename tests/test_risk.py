import numpy as np
import pytest
from conftest import make_portfolio

from mcrisk import simulate_losses, var_es

BACKENDS = ["rust", "numpy", "numba"]


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("df", [None, 5.0])
def test_confidence_intervals_contain_closed_form(backend, df):
    portfolio = make_portfolio(df)
    exact_var, exact_es = portfolio.exact_var_es(0.99)

    losses = simulate_losses(portfolio, 1_000_000, seed=1, backend=backend)
    est = var_es(losses, alpha=0.99, level=0.99, backend=backend)

    assert est.var_ci[0] < est.var < est.var_ci[1]
    assert est.es_ci[0] < est.es < est.es_ci[1]
    assert est.var_ci[0] <= exact_var <= est.var_ci[1]
    assert est.es_ci[0] <= exact_es <= est.es_ci[1]


@pytest.mark.parametrize("df", [None, 8.0])
def test_confidence_interval_coverage(df):
    """Over many independent runs, ~90% of the 90% intervals hold the exact value."""
    portfolio = make_portfolio(df)
    exact_var, exact_es = portfolio.exact_var_es(0.975)
    runs = 300
    hits = np.zeros(2)
    for seed in range(runs):
        est = var_es(simulate_losses(portfolio, 20_000, seed=seed), alpha=0.975, level=0.9)
        hits += [
            est.var_ci[0] <= exact_var <= est.var_ci[1],
            est.es_ci[0] <= exact_es <= est.es_ci[1],
        ]
    np.testing.assert_allclose(hits / runs, 0.9, atol=0.05)


@pytest.mark.parametrize("backend", ["rust", "numba"])
def test_results_do_not_depend_on_thread_count(backend):
    portfolio = make_portfolio(df=4.0)
    one = simulate_losses(portfolio, 100_000, seed=3, threads=1, backend=backend)
    # More threads than any machine has cores: must work, and change nothing.
    many = simulate_losses(portfolio, 100_000, seed=3, threads=64, backend=backend)
    np.testing.assert_array_equal(one, many)


@pytest.mark.parametrize("backend", BACKENDS)
def test_seed_controls_the_stream(backend):
    # Several RNG blocks per run, so overlapping per-block streams would show up.
    portfolio = make_portfolio()
    a, b, c = (simulate_losses(portfolio, 50_000, seed=s, backend=backend) for s in (5, 5, 6))
    np.testing.assert_array_equal(a, b)
    assert np.intersect1d(a, c).size == 0


def test_backends_agree_on_estimates_for_the_same_losses():
    losses = np.random.default_rng(0).standard_t(4, 100_001)
    estimates = [var_es(losses, alpha=0.99, backend=b) for b in BACKENDS]
    for est in estimates[1:]:
        assert est.var == estimates[0].var
        assert est.var_ci == estimates[0].var_ci
        assert est.es == pytest.approx(estimates[0].es, rel=1e-12)


@pytest.mark.parametrize(
    "call, message",
    [
        (lambda p: simulate_losses(p, 100, backend="julia"), "unknown backend"),
        (lambda p: simulate_losses(p, 1), "n must be"),
        (lambda p: simulate_losses(p, 100, seed=-1), "seed must be"),
        (lambda p: var_es(np.zeros(100), alpha=1.0), "alpha and level"),
        (lambda p: var_es(np.zeros((10, 10))), "1-D array"),
    ],
)
def test_invalid_arguments(call, message):
    with pytest.raises(ValueError, match=message):
        call(make_portfolio())
