import numpy as np
import pytest
from conftest import BOOK, MU, SIGMA, WEIGHTS, DummyModel, DummyPortfolio, make_model

from mcrisk import _core, portfolios, simulate_losses


@pytest.mark.parametrize("df", [None, 5.0])
def test_output_is_a_float_array_of_n_losses(df):
    for n in (1, 1000):
        losses = simulate_losses(make_model(df), BOOK, n, seed=0)
        assert losses.shape == (n,)
        assert losses.dtype == np.float64


def test_results_do_not_depend_on_thread_count():
    model = make_model(df=4.0)
    one = simulate_losses(model, BOOK, 100_000, seed=3, threads=1)
    # More threads than any machine has cores: must work, and change nothing.
    many = simulate_losses(model, BOOK, 100_000, seed=3, threads=64)
    np.testing.assert_array_equal(one, many)


def test_seed_controls_the_stream():
    # Several RNG blocks per run, so overlapping per-block streams would show up.
    model = make_model()
    a, b, c = (simulate_losses(model, BOOK, 50_000, seed=s) for s in (5, 5, 6))
    np.testing.assert_array_equal(a, b)
    assert np.intersect1d(a, c).size == 0


def test_no_seed_gives_fresh_randomness():
    model = make_model()
    a, b = (simulate_losses(model, BOOK, 10_000) for _ in range(2))
    assert np.intersect1d(a, b).size == 0


def test_largest_seed_is_accepted_and_reproducible():
    model = make_model()
    largest = 2**64 - 1
    a, b = (simulate_losses(model, BOOK, 10_000, seed=s) for s in (largest, np.uint64(largest)))
    np.testing.assert_array_equal(a, b)
    assert np.intersect1d(a, simulate_losses(model, BOOK, 10_000, seed=0)).size == 0


SEED_RANGE = rf"seed must be in \[0, {2**64 - 1}\]"


@pytest.mark.parametrize(
    "call, message",
    [
        (lambda m: simulate_losses(m, BOOK, 0), "n must be at least 1"),
        (lambda m: simulate_losses(m, BOOK, -5), "n must be at least 1"),
        (lambda m: simulate_losses(m, BOOK, 100, seed=-1), SEED_RANGE),
        (lambda m: simulate_losses(m, BOOK, 100, seed=2**64), SEED_RANGE),
        (lambda m: simulate_losses(m, BOOK, 100, threads=0), "threads must be at least 1"),
        (
            lambda m: simulate_losses(m, portfolios.Linear(WEIGHTS[:2]), 100),
            r"model has 3 risk factor\(s\) but portfolio has 2 position\(s\)",
        ),
        (
            lambda m: simulate_losses(m, portfolios.Linear(1e200 * WEIGHTS), 100),
            "the loss scale overflowed",
        ),
    ],
)
@pytest.mark.parametrize("df", [None, 5.0])
def test_invalid_arguments(call, message, df):
    with pytest.raises(ValueError, match=message):
        call(make_model(df))


@pytest.mark.parametrize(
    "call, message",
    [
        (lambda m: simulate_losses(object(), BOOK, 100), "model must be a mcrisk.models.Model"),
        (lambda m: simulate_losses(BOOK, m, 100), "model must be a mcrisk.models.Model"),
        (lambda m: simulate_losses(m, WEIGHTS, 100), "portfolio must be a mcrisk.portfolios"),
        (lambda m: simulate_losses(m, BOOK, 1e6), "n must be an integer"),
        (lambda m: simulate_losses(m, BOOK, np.nan), "n must be an integer"),
        (lambda m: simulate_losses(m, BOOK, True), "n must be an integer"),
        (lambda m: simulate_losses(m, BOOK, 100, seed=1.5), "seed must be an integer"),
        (lambda m: simulate_losses(m, BOOK, 100, seed="1"), "seed must be an integer"),
        (lambda m: simulate_losses(m, BOOK, 100, seed=True), "seed must be an integer"),
        (lambda m: simulate_losses(m, BOOK, 100, threads=2.5), "threads must be an integer"),
        (lambda m: simulate_losses(m, BOOK, 100, 0), "positional"),
    ],
)
def test_wrong_types(call, message):
    with pytest.raises(TypeError, match=message):
        call(make_model())


@pytest.mark.parametrize(
    "model, portfolio, message",
    [
        (DummyModel(), BOOK, "a DummyModel model with a Linear portfolio"),
        (make_model(), DummyPortfolio(), "a Normal model with a DummyPortfolio portfolio"),
    ],
)
def test_unsupported_pair(model, portfolio, message):
    with pytest.raises(NotImplementedError, match=f"simulate_losses does not support {message}"):
        simulate_losses(model, portfolio, 100, seed=0)


def test_integer_like_arguments_are_accepted():
    model = make_model()
    a = simulate_losses(model, BOOK, np.int64(1000), seed=np.uint32(4))
    b = simulate_losses(model, BOOK, 1000, seed=4, threads=np.int8(2))
    np.testing.assert_array_equal(a, b)


LOSSES = np.random.default_rng(0).standard_normal(1000)
CHOL = make_model().chol


@pytest.mark.parametrize(
    "call",
    [
        lambda: _core.tail_stats(LOSSES, 2, 1, 0),
        lambda: _core.tail_stats(LOSSES, 0, 1, LOSSES.size),
        lambda: _core.tail_stats(LOSSES[:1], 0, 0, 0),
        lambda: _core.simulate_losses("linear", {"weights": WEIGHTS[:2]}, MU, CHOL, None, 10, 0),
        lambda: _core.simulate_losses("linear", {"weights": WEIGHTS}, MU, CHOL[:2], None, 10, 0),
        lambda: _core.simulate_losses("linear", {"weights": WEIGHTS}, MU, CHOL, -1.0, 10, 0),
        lambda: _core.simulate_losses("linear", {"weights": WEIGHTS}, MU, CHOL, np.inf, 10, 0),
        lambda: _core.simulate_losses(
            "linear", {"weights": WEIGHTS}, MU, CHOL, None, 10, 0, None, 0
        ),
        lambda: _core.simulate_losses("linear", {}, MU, CHOL, None, 10, 0),
        lambda: _core.simulate_losses(
            "linear", {"weights": [1.0, 2.0, 3.0]}, MU, CHOL, None, 10, 0
        ),
        lambda: _core.simulate_losses("nope", {"weights": WEIGHTS}, MU, CHOL, None, 10, 0),
        lambda: _core.simulate_returns(MU, CHOL[:2], None, 10, 0),
        lambda: _core.simulate_returns(MU, CHOL, -1.0, 10, 0),
        lambda: _core.simulate_returns(MU, CHOL, None, 10, 0, None, 0),
    ],
)
def test_rust_core_raises_instead_of_panicking(call):
    with pytest.raises(ValueError):
        call()


@pytest.mark.parametrize("df", [None, 5.0])
@pytest.mark.parametrize("horizon", [1, 5])
def test_simulate_returns_shape_and_reproducibility(df, horizon):
    model = make_model(df)
    args = (model.mean if df is None else model.loc, model.chol, df, 70_000, 4)
    one = _core.simulate_returns(*args, 1, horizon)
    many = _core.simulate_returns(*args, 64, horizon)
    assert one.shape == (70_000, 3)
    assert one.dtype == np.float64
    np.testing.assert_array_equal(one, many)
    assert _core.simulate_returns(*args[:-1], 5, 1, horizon).shape == (70_000, 3)


def test_simulate_returns_moments_and_loss_consistency():
    model = make_model()
    h = 4
    r = _core.simulate_returns(MU, model.chol, None, 400_000, 1, None, h)
    np.testing.assert_allclose(r.mean(axis=0), h * MU, atol=0.01)
    np.testing.assert_allclose(np.cov(r.T), h * SIGMA, atol=0.01)
    # The same seed drives the loss simulation: -w . R matches it.
    losses = _core.simulate_losses(
        "linear", {"weights": WEIGHTS}, MU, model.chol, None, 1000, 1, None, h
    )
    np.testing.assert_allclose(-(r[:1000] @ WEIGHTS), losses, rtol=1e-9, atol=1e-12)
