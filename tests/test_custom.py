"""portfolios.Custom: vectorized Python payoffs, block invariance, validation."""

import dataclasses

import numpy as np
import pytest
from conftest import MU, SIGMA, DummyModel, make_model

from mcrisk import _simulation as sim
from mcrisk import exact_es, exact_var, models, portfolios, simulate_losses

W = np.array([1.0, -0.5, 2.0])
DELTA = np.array([1.0, -0.5, 2.0])
GAMMA = np.array([[4.0, 1.0, -2.0], [1.0, -3.0, 0.5], [-2.0, 0.5, 6.0]]) * 5.0
LIN = portfolios.Linear(W)
QUAD = portfolios.Quadratic(DELTA, GAMMA)
N = 70_000  # four whole chunks and a partial one


def linear_fn(r):
    return r @ W


def quad_fn(r):
    return r @ DELTA + 0.5 * np.einsum("ij,jk,ik->i", r, GAMMA, r)


def custom(fn=linear_fn):
    return portfolios.Custom(fn, 3)


@pytest.mark.parametrize("df", [None, 6.0])
@pytest.mark.parametrize("h", [1, 5])
def test_matches_linear_and_quadratic(df, h):
    model = make_model(df)
    for fn, ref in ((linear_fn, LIN), (quad_fn, QUAD)):
        got = simulate_losses(model, custom(fn), N, seed=3, horizon=h)
        want = simulate_losses(model, ref, N, seed=3, horizon=h)
        np.testing.assert_allclose(got, want, rtol=1e-10, atol=1e-10 * np.abs(want).max())


def test_block_invariance(monkeypatch):
    model = make_model(6.0)
    want = simulate_losses(model, custom(quad_fn), N, seed=5, horizon=3)
    monkeypatch.setattr(sim, "_BLOCK", sim._CHUNK)
    calls = []

    def fn(r):
        calls.append(len(r))
        return quad_fn(r)

    got = simulate_losses(model, custom(fn), N, seed=5, horizon=3)
    assert calls == [sim._CHUNK] * 4 + [N - 4 * sim._CHUNK]
    np.testing.assert_array_equal(got, want)
    monkeypatch.setattr(sim, "_BLOCK", 3 * sim._CHUNK)
    np.testing.assert_array_equal(
        simulate_losses(model, custom(quad_fn), N, seed=5, horizon=3), want
    )


def test_block_capped_for_large_dimension(monkeypatch):
    monkeypatch.setattr(sim, "_BLOCK_FLOATS", 2 * sim._CHUNK * 3)
    sizes = []

    def fn(r):
        sizes.append(len(r))
        return r @ W

    simulate_losses(make_model(), custom(fn), 5 * sim._CHUNK, seed=1)
    assert sizes == [2 * sim._CHUNK, 2 * sim._CHUNK, sim._CHUNK]


@pytest.mark.parametrize("df", [None, 6.0])
def test_thread_invariance(df):
    model = make_model(df)
    a = simulate_losses(model, custom(quad_fn), N, seed=9, threads=1, horizon=2)
    b = simulate_losses(model, custom(quad_fn), N, seed=9, threads=4, horizon=2)
    np.testing.assert_array_equal(a, b)


def test_small_n_and_seed_reproducibility():
    model = make_model()
    for n in (1, 7, 16_385):
        a = simulate_losses(model, custom(), n, seed=2)
        assert a.shape == (n,) and a.dtype == np.float64
        np.testing.assert_array_equal(a, simulate_losses(model, custom(), n, seed=2))
        np.testing.assert_allclose(a, simulate_losses(model, LIN, n, seed=2), atol=1e-12)
    assert not np.array_equal(
        simulate_losses(model, custom(), 50, seed=2), simulate_losses(model, custom(), 50, seed=3)
    )


def test_fn_gets_readonly_float64_blocks_and_cannot_mutate():
    seen = []

    def fn(r):
        seen.append((r.dtype, r.shape, r.flags.writeable))
        with pytest.raises(ValueError, match="read-only"):
            r[0, 0] = 1.0
        return r @ W

    got = simulate_losses(make_model(), custom(fn), 100, seed=4)
    assert seen == [(np.float64, (100, 3), False)]
    np.testing.assert_allclose(got, simulate_losses(make_model(), LIN, 100, seed=4))


@pytest.mark.parametrize(
    "out, message",
    [
        (lambda r: np.zeros(len(r) + 1), r"shape \(10,\), got \(11,\)"),
        (lambda r: np.zeros((len(r), 1)), r"shape \(10,\), got \(10, 1\)"),
        (lambda r: 1.0, r"shape \(10,\), got \(\)"),
        (lambda r: np.where(np.arange(len(r)) == 4, np.nan, 0.0), "nan for scenario 4"),
        (lambda r: np.where(np.arange(len(r)) == 6, -np.inf, 0.0), "-inf for scenario 6"),
        (lambda r: np.full(len(r), "a"), "real numbers"),
        (lambda r: np.zeros(len(r), dtype=complex), "real numbers"),
        (lambda r: np.array([object()] * len(r)), "real numbers"),
        (lambda r: None, "real numbers"),
        (lambda r: [1, 2, "x"], "Custom"),
    ],
)
def test_bad_outputs(out, message):
    with pytest.raises(ValueError, match=rf"Custom.*{message}|{message}.*Custom|{message}"):
        simulate_losses(make_model(), custom(out), 10, seed=0)


def test_error_names_scenario_across_blocks(monkeypatch):
    monkeypatch.setattr(sim, "_BLOCK", sim._CHUNK)

    def fn(r):
        out = r @ W
        if len(r) < sim._CHUNK:
            out[2] = np.inf
        return out

    with pytest.raises(ValueError, match=f"Custom.*scenario {2 * sim._CHUNK + 2}"):
        simulate_losses(make_model(), custom(fn), 2 * sim._CHUNK + 5, seed=0)


def test_accepts_array_likes_and_integers():
    model = make_model()
    got = simulate_losses(model, custom(lambda r: list(r @ W)), 20, seed=1)
    np.testing.assert_allclose(got, simulate_losses(model, LIN, 20, seed=1), atol=1e-12)
    zero = simulate_losses(model, custom(lambda r: np.zeros(len(r), dtype=np.int64)), 20, seed=1)
    assert zero.dtype == np.float64 and not zero.any()


def test_fn_exception_propagates():
    class Boom(RuntimeError):
        pass

    def fn(r):
        raise Boom("nope")

    with pytest.raises(Boom, match="nope"):
        simulate_losses(make_model(), custom(fn), 10, seed=0)


def test_construction_validation():
    with pytest.raises(TypeError, match="fn must be callable"):
        portfolios.Custom(3, 3)
    with pytest.raises(TypeError, match="dim"):
        portfolios.Custom(linear_fn, 2.5)
    with pytest.raises(TypeError, match="dim"):
        portfolios.Custom(linear_fn, "3")
    with pytest.raises(ValueError, match="dim"):
        portfolios.Custom(linear_fn, 0)
    p = custom()
    assert p.dim == 3 and isinstance(p, portfolios.Portfolio)
    with pytest.raises(dataclasses.FrozenInstanceError):
        p.dim = 4
    assert custom() != custom()  # identity equality


def test_dimension_mismatch():
    with pytest.raises(ValueError, match="risk factor"):
        simulate_losses(models.Normal(MU[:2], SIGMA[:2, :2]), custom(), 10, seed=0)


@pytest.mark.parametrize("fn", [exact_var, exact_es])
def test_exact_is_not_implemented(fn):
    with pytest.raises(NotImplementedError, match="Custom"):
        fn(make_model(), custom(), 0.99)


def test_unsupported_model_is_not_implemented():
    with pytest.raises(NotImplementedError, match="simulate_losses.*DummyModel.*Custom"):
        simulate_losses(DummyModel(), custom(), 10, seed=0)
