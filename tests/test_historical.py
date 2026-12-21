"""models.Historical against a plain loop over the windows, and its rules on n and horizon.

The validation that Historical and Bootstrap share is tested here for both.
"""

import dataclasses
import warnings

import numpy as np
import pytest
from conftest import (
    BOOK,
    BOOKS,
    HISTORY,
    WEIGHTS,
    DummyModel,
    DummyPortfolio,
    make_model,
    numpy_losses,
    with_entry,
)

from mcrisk import _core, exact_es, exact_var, models, portfolios, simulate_losses

T = len(HISTORY)
KINDS = ["Historical", "Bootstrap"]

# One-factor books whose loss is R itself, one per route through the engine.
IDENTITY = {
    "Linear": portfolios.Linear([-1.0]),
    "Quadratic": portfolios.Quadratic([-1.0], [[0.0]]),
    "Custom": portfolios.Custom(lambda r: -r[:, 0], 1),
}

# Overlapping windows are simulated on purpose here; the warning has its own tests.
overlapping_ok = pytest.mark.filterwarnings("ignore:.*overlapping:RuntimeWarning")


def build(kind, returns=HISTORY, **kwargs):
    return getattr(models, kind)(returns, **kwargs)


def historical(returns=HISTORY):
    return models.Historical(returns)


def replay(model, portfolio, **kwargs):
    """Losses of a Historical model, or 1000 seeded ones of any other."""
    if isinstance(model, models.Historical):
        return simulate_losses(model, portfolio, **kwargs)
    return simulate_losses(model, portfolio, 1000, **{"seed": 0} | kwargs)


def windows(returns, h):
    """Sums of ``h`` consecutive rows, one row per window, by a plain loop."""
    return np.array(
        [sum(returns[t + k] for k in range(h)) for t in range(len(returns) - h + 1)], dtype=float
    )


# Replay -------------------------------------------------------------------------------


@overlapping_ok
@pytest.mark.parametrize("h", [1, 4, T])
@pytest.mark.parametrize("name", BOOKS)
def test_losses_match_a_loop_over_the_windows(name, h):
    book = BOOKS[name]
    losses = simulate_losses(historical(), book, horizon=h)
    expected = numpy_losses(book, windows(HISTORY, h), h)
    assert losses.shape == (T - h + 1,)
    assert losses.dtype == np.float64
    np.testing.assert_allclose(losses, expected, rtol=1e-10, atol=1e-9)


@overlapping_ok
@pytest.mark.parametrize("name", BOOKS)
def test_long_history_stays_in_time_order(name):
    # More windows than a block of a Custom function (2**16) or an engine chunk (2**14).
    returns = 0.02 * np.random.default_rng(1).standard_normal((70_002, 3))
    book = BOOKS[name]
    losses = simulate_losses(historical(returns), book, horizon=3)
    expected = numpy_losses(book, returns[:-2] + returns[1:-1] + returns[2:], 3)
    np.testing.assert_allclose(losses, expected, rtol=1e-10, atol=1e-9)


@overlapping_ok
@pytest.mark.parametrize("name", IDENTITY)
def test_windows_do_not_inherit_the_rounding_of_earlier_rows(name):
    # A running or cumulative sum would lose the small rows after the huge one.
    returns = np.array([[1e16], [1.0], [2.0], [3.0], [4.0]])
    losses = simulate_losses(historical(returns), IDENTITY[name], horizon=2)
    np.testing.assert_array_equal(losses[1:], [3.0, 5.0, 7.0])


@pytest.mark.parametrize("name", ["Linear", "Quadratic", "Custom"])
def test_seed_and_threads_do_not_change_the_result(name):
    returns = 0.02 * np.random.default_rng(2).standard_normal((40_000, 3))
    model = historical(returns)
    plain = simulate_losses(model, BOOKS[name])
    for kwargs in ({"seed": 1}, {"seed": 2**64 - 1, "threads": 1}, {"threads": 4}):
        np.testing.assert_array_equal(simulate_losses(model, BOOKS[name], **kwargs), plain)


@overlapping_ok
def test_custom_function_gets_the_documented_blocks():
    # Read-only float64 blocks of at most 2**16 rows, and errors that name the scenario.
    returns = np.arange(70_001.0)[:, None]
    blocks = []

    def fn(r):
        blocks.append((len(r), r.dtype, r.flags.writeable))
        return np.where(r[:, 0] == 2 * 69_000 + 1, np.nan, 0.0)

    with pytest.raises(ValueError, match="Custom fn returned nan for scenario 69000"):
        simulate_losses(historical(returns), portfolios.Custom(fn, 1), horizon=2)
    assert sum(size for size, _, _ in blocks) == 70_000
    assert max(size for size, _, _ in blocks) <= 2**16
    assert {(dtype, writeable) for _, dtype, writeable in blocks} == {(np.dtype(float), False)}


# n and horizon ------------------------------------------------------------------------


@overlapping_ok
@pytest.mark.parametrize("h", [1, 4, T])
def test_n_may_be_the_number_of_windows(h):
    omitted = simulate_losses(historical(), BOOK, horizon=h)
    for n in (None, T - h + 1, np.int64(T - h + 1)):
        np.testing.assert_array_equal(simulate_losses(historical(), BOOK, n, horizon=h), omitted)


@overlapping_ok
@pytest.mark.parametrize("name", ["Linear", "Custom"])
@pytest.mark.parametrize("n, h", [(T - 1, 1), (T + 1, 1), (T, 4), (T - 4, 4), (0, 1), (-1, 1)])
def test_any_other_n_is_an_error(name, n, h):
    with pytest.raises(ValueError, match=r"\bn\b"):
        simulate_losses(historical(), BOOKS[name], n, horizon=h)


@pytest.mark.parametrize("n", [float(T), "60", True])
def test_n_must_be_an_integer(n):
    with pytest.raises(TypeError, match="n must be an integer"):
        simulate_losses(historical(), BOOK, n)


@pytest.mark.parametrize("args", [(), (None,)], ids=["omitted", "None"])
@pytest.mark.parametrize("name", ["Linear", "Custom"])
@pytest.mark.parametrize("kind", ["Normal", "StudentT", "Bootstrap"])
def test_n_is_required_by_the_random_models(kind, name, args):
    model = {
        "Normal": make_model,
        "StudentT": lambda: make_model(5.0),
        "Bootstrap": lambda: build("Bootstrap"),
    }[kind]()
    with pytest.raises(TypeError, match=rf"\bn\b.*{kind}|{kind}.*\bn\b"):
        simulate_losses(model, BOOKS[name], *args, seed=0)


@overlapping_ok
@pytest.mark.parametrize("name", ["Linear", "Custom"])
@pytest.mark.parametrize("h", [T + 1, 2**53])
def test_horizon_longer_than_the_history(name, h):
    with pytest.raises(ValueError, match="horizon"):
        simulate_losses(historical(), BOOKS[name], horizon=h)


# Warnings -----------------------------------------------------------------------------


@pytest.mark.parametrize("h", [2, T])
@pytest.mark.parametrize("name", BOOKS)
def test_overlapping_windows_warn_at_the_call(name, h):
    with pytest.warns(RuntimeWarning, match="overlapping") as record:
        simulate_losses(historical(), BOOKS[name], horizon=h)
    assert [w.filename for w in record] == [__file__]  # once, and at this call


def test_warning_comes_before_the_custom_function():
    calls = []
    book = portfolios.Custom(lambda r: calls.append(1) or np.zeros(len(r)), 3)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(RuntimeWarning, match="overlapping"):
            simulate_losses(historical(), book, horizon=2)
    assert not calls


@pytest.mark.parametrize("name", BOOKS)
def test_single_periods_do_not_warn(name):
    # BOOKS hold short calls and negative gammas, which warn under a StudentT model.
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        simulate_losses(historical(), BOOKS[name])


@pytest.mark.parametrize(
    "returns, portfolio, kwargs, error",
    [
        (HISTORY, BOOK, {"n": T, "horizon": 2}, ValueError),
        (HISTORY, BOOK, {"horizon": T + 1}, ValueError),
        (HISTORY, DummyPortfolio(), {"horizon": 2}, NotImplementedError),
        ([[1e200], [1e200]], portfolios.Linear([1e200]), {"horizon": 2}, ValueError),
        ([[1.5e308], [1.5e308]], portfolios.Linear([1.0]), {"horizon": 2}, ValueError),
        ([[1.5e154], [0.0]], portfolios.Quadratic([0.0], [[1.0]]), {"horizon": 2}, ValueError),
    ],
    ids=["n", "horizon", "portfolio", "loss overflow", "return overflow", "engine overflow"],
)
def test_rejected_calls_do_not_warn(returns, portfolio, kwargs, error):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(error):
            simulate_losses(historical(returns), portfolio, **kwargs)


# Overflow -----------------------------------------------------------------------------

BIG = [[1e200], [-1e200]]


def option(quantity, kind="call"):
    return portfolios.BlackScholes([100.0], [100.0], 0.2, 0.01, 0.5, kind, [quantity])


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize(
    "returns, portfolio",
    [
        (BIG, portfolios.Linear([1e200])),
        (BIG, portfolios.Quadratic([1.0], [[1.0]])),
        (BIG, portfolios.Payoffs([0.0], "call", [1e200])),
        ([[800.0], [-800.0]], option(1e60)),
    ],
    ids=lambda x: type(x).__name__ if isinstance(x, portfolios.Portfolio) else "",
)
def test_overflowing_payoff_is_an_error(kind, returns, portfolio):
    model = build(kind, returns)
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # no NumPy warning about the overflow either
        with pytest.raises(ValueError, match="overflowed"):
            replay(model, portfolio)


@pytest.mark.parametrize("sign", [1.0, -1.0])
@pytest.mark.parametrize("kind", KINDS)
def test_overflowing_accumulated_return_is_an_error(kind, sign):
    model = build(kind, [[sign * 1.5e308], [sign * 1.5e308]])
    seen = []
    custom = portfolios.Custom(lambda r: seen.append(r) or np.zeros(len(r)), 1)
    for portfolio in (portfolios.Linear([1.0]), custom):
        assert np.isfinite(replay(model, portfolio)).all()
        seen.clear()
        with warnings.catch_warnings():
            warnings.simplefilter("error")  # neither NumPy's nor the one about overlapping
            with pytest.raises(ValueError, match="the accumulated return overflowed"):
                replay(model, portfolio, horizon=2)
        assert not seen  # fn never gets an infinite return


@pytest.mark.parametrize("kind", KINDS)
def test_overflow_inside_the_quadratic_form_is_an_error(kind):
    # R' gamma R overflows although the loss, half of it, does not.
    model = build(kind, [[1.5e154], [1.5e154]])
    with pytest.raises(ValueError, match="overflowed"):
        replay(model, portfolios.Quadratic([0.0], [[1.0]]))


@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_bootstrap_overflow_error_does_not_depend_on_the_draws(sign):
    # One extreme row in 1000, which the single scenario of this seed does not visit.
    def run(value, portfolio, **kwargs):
        history = np.zeros((1000, 1))
        history[0] = sign * value
        return simulate_losses(models.Bootstrap(history), portfolio, 1, seed=0, **kwargs)

    for portfolio in IDENTITY.values():
        assert run(1e308, portfolio) == 0.0
        with pytest.raises(ValueError, match="overflowed"):
            run(1e308, portfolio, horizon=2)
    for portfolio in (portfolios.Linear([1e200]), portfolios.Quadratic([1.0], [[1.0]])):
        assert run(1.0, portfolio) == 0.0
        with pytest.raises(ValueError, match="overflowed"):
            run(1e200, portfolio)


@pytest.mark.parametrize("kind", KINDS)
def test_wide_log_returns_cap_the_spot(kind):
    # exp(800) overflows, but the engine caps the spot at SPOT_MAX.
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        losses = replay(build(kind, [[800.0], [-800.0]]), option(-1.0))
    assert np.isfinite(losses).all()
    assert losses.max() == pytest.approx(_core.SPOT_MAX)


@overlapping_ok
@pytest.mark.parametrize("name", IDENTITY)
def test_overflow_bound_uses_the_window_sums(name):
    # h max|R| overflows and so does a cumulative sum, but no window does.
    up = historical([[1e308], [0.0], [1e308], [0.0], [1e308]])
    losses = simulate_losses(up, IDENTITY[name], horizon=2)
    np.testing.assert_array_equal(losses, [1e308] * 4)
    alternating = historical([[1e308], [-1e308]] * 4)
    losses = simulate_losses(alternating, IDENTITY[name], horizon=4)
    np.testing.assert_array_equal(losses, np.zeros(5))


@pytest.mark.parametrize("name", ["Linear", "Quadratic"])
def test_bootstrap_overflow_bound_uses_the_largest_return(name):
    # A block may start at any row and rows can repeat, so |R| can reach h max|R_t|.
    model = build("Bootstrap", [[1e308], [-1e308]] * 4)
    with pytest.raises(ValueError, match="overflowed"):
        replay(model, IDENTITY[name], horizon=4)
    assert set(replay(model, IDENTITY[name])) == {1e308, -1e308}


# Construction, for both models --------------------------------------------------------


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize(
    "returns, message",
    [
        (HISTORY[:, 0], "returns must be 2-D"),
        (HISTORY[None], "returns must be 2-D"),
        (0.01, "returns must be 2-D"),
        ([], "returns must be 2-D"),
        (HISTORY[:0], "returns"),
        (HISTORY[:1], "returns"),
        (HISTORY[:, :0], "returns"),
        (with_entry(HISTORY, (7, 1), np.nan), r"returns\[7, 1\] = nan"),
        (with_entry(HISTORY, (T - 1, 2), np.inf), rf"returns\[{T - 1}, 2\] = inf"),
        (with_entry(HISTORY, (0, 0), -np.inf), r"returns\[0, 0\] = -inf"),
    ],
)
def test_invalid_returns(kind, returns, message):
    with pytest.raises(ValueError, match=message):
        build(kind, returns)


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize(
    "returns", [HISTORY > 0, HISTORY + 0j, HISTORY.astype(str), HISTORY.astype(object), None]
)
def test_returns_must_hold_real_numbers(kind, returns):
    with pytest.raises(TypeError, match="returns must hold real numbers"):
        build(kind, returns)


@pytest.mark.parametrize("kind", KINDS)
def test_two_rows_and_one_factor_are_enough(kind):
    model = build(kind, [[1.0], [2.0]])
    assert model.dim == 1
    assert set(replay(model, portfolios.Linear([1.0]))) == {-1.0, -2.0}


@pytest.mark.parametrize("kind", KINDS)
def test_model_is_immutable_and_isolated_from_its_input(kind):
    returns = HISTORY.copy()
    model = build(kind, returns)
    returns[:] = 100.0
    np.testing.assert_array_equal(model.returns, HISTORY)
    np.testing.assert_array_equal(replay(model, BOOK), replay(build(kind), BOOK))
    with pytest.raises(ValueError, match="read-only"):
        model.returns[0, 0] = 0.0
    with pytest.raises(dataclasses.FrozenInstanceError):
        model.returns = HISTORY
    assert model.dim == 3 and isinstance(model, models.Model)
    assert model != build(kind)  # identity equality, as for the other models
    assert len({model, build(kind)}) == 2


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize(
    "convert",
    [
        np.asfortranarray,
        lambda a: np.repeat(np.repeat(a, 2, axis=0), 2, axis=1)[::2, ::2],
        lambda a: a[::-1, ::-1].copy()[::-1, ::-1],
        lambda a: a.tolist(),
    ],
    ids=["fortran", "strided", "reversed", "lists"],
)
def test_memory_layout_does_not_matter(kind, convert):
    model = build(kind, convert(HISTORY))
    np.testing.assert_array_equal(model.returns, HISTORY)
    for name in ("Linear", "Custom"):
        np.testing.assert_array_equal(replay(model, BOOKS[name]), replay(build(kind), BOOKS[name]))


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("dtype", [np.int64, np.uint8, np.float32])
def test_returns_are_stored_as_float64(kind, dtype):
    model = build(kind, np.arange(6, dtype=dtype).reshape(3, 2))
    assert model.returns.dtype == np.float64
    losses = replay(model, portfolios.Linear([1.0, 10.0]))
    assert set(losses) == {-10.0, -32.0, -54.0}


# simulate_losses and exact_*, for both models -----------------------------------------


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize(
    "kwargs, error, message",
    [
        ({"seed": -1}, ValueError, "seed must be in"),
        ({"seed": 2**64}, ValueError, "seed must be in"),
        ({"seed": 1.5}, TypeError, "seed must be an integer"),
        ({"threads": 0}, ValueError, "threads must be at least 1"),
        ({"threads": 2.5}, TypeError, "threads must be an integer"),
        ({"horizon": 0}, ValueError, "horizon must be in"),
        ({"horizon": 2.0}, TypeError, "horizon must be an integer"),
    ],
)
@pytest.mark.parametrize("name", ["Linear", "Custom"])
def test_invalid_simulation_arguments(kind, name, kwargs, error, message):
    with pytest.raises(error, match=message):
        replay(build(kind), BOOKS[name], **kwargs)


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize(
    "portfolio",
    [
        portfolios.Linear(WEIGHTS[:2]),
        portfolios.Payoffs([0.0], "call", [1.0], factor=[0], dim=4),
        portfolios.Custom(lambda r: r[:, 0], 2),
    ],
    ids=lambda p: type(p).__name__,
)
def test_dimension_mismatch(kind, portfolio):
    with pytest.raises(ValueError, match=r"model has 3 risk factor\(s\)"):
        replay(build(kind), portfolio)


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("exact", [exact_var, exact_es])
@pytest.mark.parametrize("h", [1, 2])
def test_no_closed_form(kind, exact, h):
    with pytest.raises(NotImplementedError, match=rf"{exact.__name__}.*{kind}"):
        exact(build(kind), BOOK, 0.99, horizon=h)


@pytest.mark.parametrize("kind", KINDS)
def test_unsupported_portfolio(kind):
    with pytest.raises(NotImplementedError, match=f"simulate_losses.*{kind}.*DummyPortfolio"):
        replay(build(kind), DummyPortfolio())


@pytest.mark.parametrize("name", ["Quadratic", "BlackScholes", "Payoffs"])
def test_unsupported_model_is_still_not_implemented(name):
    with pytest.raises(NotImplementedError, match=f"simulate_losses.*DummyModel.*{name}"):
        simulate_losses(DummyModel(), BOOKS[name], 10, seed=0)
