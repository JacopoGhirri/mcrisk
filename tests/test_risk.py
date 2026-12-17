import sys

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


def with_entry(array, index, value):
    array = np.array(array, dtype=float)
    array[index] = value
    return array


LOSSES = np.random.default_rng(0).standard_normal(1000)


@pytest.mark.parametrize(
    "call, message",
    [
        (lambda p: simulate_losses(p, 100, backend="julia"), "unknown backend"),
        (lambda p: simulate_losses(p, 100, backend=["rust"]), "unknown backend"),
        (lambda p: simulate_losses(p, 1), "n must be at least 2"),
        (lambda p: simulate_losses(p, 100, seed=-1), "seed must be in"),
        (lambda p: simulate_losses(p, 100, seed=2**32), "seed must be in"),
        (lambda p: simulate_losses(p, 100, threads=0), "threads must be at least 1"),
        (lambda p: var_es(LOSSES, alpha=1.0), "alpha must be in"),
        (lambda p: var_es(LOSSES, alpha=np.nan), "alpha must be in"),
        (lambda p: var_es(LOSSES, level=0.0), "level must be in"),
        (lambda p: var_es(np.zeros((10, 10))), "losses must be 1-D"),
        (lambda p: var_es([1.0]), "at least 2 values"),
        (lambda p: var_es(with_entry(LOSSES, 7, np.nan)), r"1 NaN .*losses\[7\] = nan"),
        (lambda p: var_es(with_entry(LOSSES, 3, -np.inf)), r"losses\[3\] = -inf"),
        (lambda p: var_es(np.zeros(100), alpha=0.999), "no loss lies beyond the VaR"),
    ],
)
def test_invalid_arguments(call, message):
    with pytest.raises(ValueError, match=message):
        call(make_portfolio())


@pytest.mark.parametrize(
    "call, message",
    [
        (lambda p: simulate_losses(object(), 100), "portfolio must be a Portfolio"),
        (lambda p: simulate_losses(p, 1e6), "n must be an integer"),
        (lambda p: simulate_losses(p, np.nan), "n must be an integer"),
        (lambda p: simulate_losses(p, True), "n must be an integer"),
        (lambda p: simulate_losses(p, 100, seed=1.5), "seed must be an integer"),
        (lambda p: simulate_losses(p, 100, threads=2.5), "threads must be an integer"),
        (lambda p: var_es(LOSSES + 1j), "losses must hold real numbers"),
        (lambda p: var_es(LOSSES > 0), "losses must hold real numbers"),
        (lambda p: var_es(LOSSES, alpha=np.array([0.99])), "alpha must be a real number"),
        (lambda p: var_es(LOSSES, level="0.95"), "level must be a real number"),
    ],
)
def test_wrong_types(call, message):
    with pytest.raises(TypeError, match=message):
        call(make_portfolio())


@pytest.mark.parametrize("backend", BACKENDS)
def test_integer_like_arguments_are_accepted(backend):
    portfolio = make_portfolio()
    a = simulate_losses(portfolio, np.int64(1000), seed=np.uint32(4), backend=backend)
    b = simulate_losses(portfolio, 1000, seed=4, threads=np.int8(2), backend=backend)
    np.testing.assert_array_equal(a, b)


def test_small_tail_warns():
    with pytest.warns(RuntimeWarning, match="unreliable"):
        var_es(LOSSES, alpha=0.95)  # 50 losses expected beyond the VaR


@pytest.mark.parametrize("backend", BACKENDS)
def test_var_rank_is_exact(backend):
    # 10000 * 0.56 is 5600.000000000001 in floats; the VaR is still L_(5600).
    losses = np.arange(10_000.0, 0.0, -1.0)
    assert var_es(losses, alpha=0.56, backend=backend).var == 5600.0


@pytest.mark.parametrize("backend", BACKENDS)
def test_estimate_overflow_is_an_error(backend):
    losses = np.concatenate([np.zeros(10_000), [1e308, -1e308]])
    with pytest.raises(ValueError, match="overflowed"), np.errstate(all="ignore"):
        var_es(losses, alpha=0.9, backend=backend)


def test_missing_numba_names_the_extra(monkeypatch):
    monkeypatch.setitem(sys.modules, "numba", None)  # makes "import numba" fail
    monkeypatch.delitem(sys.modules, "mcrisk._numba", raising=False)
    with pytest.raises(ImportError, match=r"mcrisk\[numba\]"):
        var_es(LOSSES, backend="numba")


@pytest.mark.parametrize(
    "call",
    [
        lambda core, p: core.tail_stats(LOSSES, 2, 1, 0),
        lambda core, p: core.tail_stats(LOSSES, 0, 1, LOSSES.size),
        lambda core, p: core.tail_stats(LOSSES[:1], 0, 0, 0),
        lambda core, p: core.simulate_losses(p.weights[:2], p.mu, p.chol, None, 10, 0),
        lambda core, p: core.simulate_losses(p.weights, p.mu, p.chol[:2], None, 10, 0),
        lambda core, p: core.simulate_losses(p.weights, p.mu, p.chol, -1.0, 10, 0),
        lambda core, p: core.simulate_losses(p.weights, p.mu, p.chol, np.inf, 10, 0),
    ],
)
def test_rust_core_raises_instead_of_panicking(call):
    from mcrisk import _core

    with pytest.raises(ValueError):
        call(_core, make_portfolio())
