import dataclasses
import warnings
from pathlib import Path

import numpy as np
import pytest
from conftest import BOOK, make_model, with_entry

import mcrisk

ESTIMATORS = [mcrisk.var, mcrisk.es, mcrisk.var_es]
LOSSES = np.random.default_rng(0).standard_normal(1000)
BIG = np.random.default_rng(0).standard_t(4, 100_001)


@pytest.mark.parametrize("df", [None, 5.0])
def test_confidence_intervals_contain_closed_form(df):
    model = make_model(df)
    losses = mcrisk.simulate_losses(model, BOOK, 1_000_000, seed=1)
    var, es = mcrisk.var_es(losses, 0.99, ci_level=0.99)

    assert var.ci[0] < var.value < var.ci[1]
    assert es.ci[0] < es.value < es.ci[1]
    assert var.ci[0] <= mcrisk.exact_var(model, BOOK, 0.99) <= var.ci[1]
    assert es.ci[0] <= mcrisk.exact_es(model, BOOK, 0.99) <= es.ci[1]


@pytest.mark.parametrize("df", [None, 8.0])
def test_confidence_interval_coverage(df):
    """Over many independent runs, ~90% of the 90% intervals hold the exact value."""
    model = make_model(df)
    exact = mcrisk.exact_var(model, BOOK, 0.975), mcrisk.exact_es(model, BOOK, 0.975)
    runs = 300
    hits = np.zeros(2)
    for seed in range(runs):
        losses = mcrisk.simulate_losses(model, BOOK, 20_000, seed=seed)
        estimates = mcrisk.var_es(losses, 0.975, ci_level=0.9)
        hits += [est.ci[0] <= x <= est.ci[1] for est, x in zip(estimates, exact, strict=True)]
    np.testing.assert_allclose(hits / runs, 0.9, atol=0.05)


def test_var_es_equals_var_and_es():
    assert mcrisk.var_es(BIG, 0.99) == (mcrisk.var(BIG, 0.99), mcrisk.es(BIG, 0.99))


def test_estimate_records_how_it_was_made():
    estimates = mcrisk.var_es(BIG, 0.99, ci_level=0.9)
    for est in estimates:
        assert isinstance(est, mcrisk.Estimate)
        assert (est.alpha, est.ci_level, est.n) == (0.99, 0.9, BIG.size)
        assert est.ci[0] < est.value < est.ci[1]
        assert float(est) == est.value
        assert type(float(est)) is float
    with pytest.raises(dataclasses.FrozenInstanceError):
        estimates[0].value = 0.0


def test_es_exceeds_var():
    var, es = mcrisk.var_es(BIG, 0.99)
    assert es.value > var.value


@pytest.mark.parametrize("estimator", ESTIMATORS)
def test_inputs_are_not_modified_and_need_not_be_float_arrays(estimator):
    losses = BIG.copy()
    expected = estimator(losses, 0.99)
    np.testing.assert_array_equal(losses, BIG)
    assert estimator(list(losses), 0.99) == expected
    assert estimator(np.arange(1000), 0.5) == estimator(np.arange(1000.0), 0.5)


@pytest.mark.parametrize("estimator", ESTIMATORS)
@pytest.mark.parametrize(
    "args, kwargs, message",
    [
        ((LOSSES, 1.0), {}, "alpha must be in"),
        ((LOSSES, 0.0), {}, "alpha must be in"),
        ((LOSSES, np.nan), {}, "alpha must be in"),
        ((LOSSES, 0.5), {"ci_level": 0.0}, "ci_level must be in"),
        ((LOSSES, 0.5), {"ci_level": 1.0}, "ci_level must be in"),
        ((np.zeros((10, 10)), 0.5), {}, "losses must be 1-D"),
        (([1.0], 0.5), {}, "at least 2 values"),
        ((with_entry(LOSSES, 7, np.nan), 0.5), {}, r"1 NaN .*losses\[7\] = nan"),
        ((with_entry(LOSSES, 3, -np.inf), 0.5), {}, r"losses\[3\] = -inf"),
        ((np.zeros(100), 0.999), {}, "no loss lies beyond the VaR"),
    ],
)
def test_invalid_arguments(estimator, args, kwargs, message):
    with pytest.raises(ValueError, match=message):
        estimator(*args, **kwargs)


@pytest.mark.parametrize("estimator", ESTIMATORS)
@pytest.mark.parametrize(
    "args, kwargs, message",
    [
        ((LOSSES + 1j, 0.5), {}, "losses must hold real numbers"),
        ((LOSSES > 0, 0.5), {}, "losses must hold real numbers"),
        ((LOSSES, np.array([0.99])), {}, "alpha must be a real number"),
        ((LOSSES, "0.99"), {}, "alpha must be a real number"),
        ((LOSSES, True), {}, "alpha must be a real number"),
        ((LOSSES, 0.5), {"ci_level": "0.95"}, "ci_level must be a real number"),
        ((LOSSES,), {}, "alpha"),
        ((LOSSES, 0.5, 0.9), {}, "positional"),
        ((LOSSES, 0.5), {"level": 0.9}, "level"),
    ],
)
def test_wrong_types(estimator, args, kwargs, message):
    with pytest.raises(TypeError, match=message):
        estimator(*args, **kwargs)


@pytest.mark.parametrize("estimator", ESTIMATORS)
def test_small_tail_warning_starts_below_100_losses(estimator):
    # 1000 * (1 - 0.9) is 99.99999999999997 in floats.
    rng = np.random.default_rng(0)
    for n, alpha in ((1000, 0.9), (500, 0.8), (2000, 0.95), (10_000, 0.99), (100_000, 0.999)):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            estimator(rng.normal(size=n), alpha)
        with pytest.warns(RuntimeWarning, match="unreliable below 100"):
            estimator(rng.normal(size=n - 10), alpha)


@pytest.mark.parametrize("estimator", ESTIMATORS)
def test_small_tail_warns_at_the_caller(estimator):
    with pytest.warns(RuntimeWarning, match="unreliable") as record:
        estimator(LOSSES, 0.95)  # 50 losses expected beyond the VaR
    assert [Path(w.filename).name for w in record] == [Path(__file__).name]


@pytest.mark.parametrize("estimator", [mcrisk.var, lambda *args: mcrisk.var_es(*args)[0]])
def test_var_rank_is_exact(estimator):
    # 10000 * 0.56 is 5600.000000000001 in floats; the VaR is still L_(5600).
    losses = np.arange(10_000.0, 0.0, -1.0)
    assert estimator(losses, 0.56).value == 5600.0


OVERFLOWING = np.concatenate([np.zeros(10_000), [1e308, -1e308]])


@pytest.mark.parametrize("estimator", [mcrisk.es, mcrisk.var_es])
def test_estimate_overflow_is_an_error(estimator):
    with pytest.raises(ValueError, match="overflowed"), np.errstate(all="ignore"):
        estimator(OVERFLOWING, 0.9)


def test_var_does_not_overflow_where_es_does():
    with np.errstate(all="ignore"):
        var = mcrisk.var(OVERFLOWING, 0.9)
    assert (var.value, var.ci) == (0.0, (0.0, 0.0))
