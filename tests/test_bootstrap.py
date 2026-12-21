"""models.Bootstrap against the exact law of circular fixed-length blocks, and its streams.

With T rows, a scenario is one of T**ceil(h / block) equally likely choices of block
starts, so the law of the losses can be listed in full for a small history.
"""

import itertools
import warnings
from collections import Counter

import numpy as np
import pytest
from conftest import BOOK, BOOKS, HISTORY, WEIGHTS, numpy_losses
from scipy import stats

from mcrisk import _core, models, portfolios, simulate_losses, var_es
from mcrisk import _simulation as sim

CHUNK = 2**14  # scenarios per RNG stream
N = 3 * CHUNK + 17  # three whole chunks and a partial one
P_MIN = 1e-4  # smallest p-value accepted by the chi-square tests (the seeds are fixed)
IDENTITY = portfolios.Linear([-1.0])  # one factor, loss R


def bootstrap(returns=HISTORY, **kwargs):
    return models.Bootstrap(returns, **kwargs)


def accumulated_returns(model, n, **kwargs):
    """The accumulated returns ``(n, d)`` drawn by ``simulate_losses``, one factor per run."""
    d = model.dim
    columns = [
        simulate_losses(model, portfolios.Custom(lambda r, j=j: -r[:, j], d), n, **kwargs)
        for j in range(d)
    ]
    return np.column_stack(columns)


# The exact law ------------------------------------------------------------------------


def paths(t, block, h):
    """The rows visited by each of the equally likely scenarios, as lists of ``h`` indices."""
    for starts in itertools.product(range(t), repeat=-(-h // block)):
        rows = []
        for start in starts:
            row = start
            for _ in range(block):
                rows.append(row)
                row = 0 if row == t - 1 else row + 1
        yield rows[:h]


def assert_follows(sample, law):
    """Chi-square test of ``sample`` against ``law``, a dict of outcome -> weight."""
    values, counts = np.unique(sample, return_counts=True)
    observed = dict(zip(values.tolist(), counts.tolist(), strict=True))
    assert set(observed) <= set(law), "an impossible outcome"
    weights = np.array(list(law.values()), dtype=float)
    result = stats.chisquare(
        [observed.get(x, 0) for x in law], weights / weights.sum() * len(sample)
    )
    assert result.pvalue > P_MIN


@pytest.mark.parametrize(
    "t, block, h",
    [
        (50, 1, 1),
        (50, 7, 1),
        (4, 1, 3),  # i.i.d. rows
        (5, 3, 2),  # h < block
        (6, 5, 3),
        (5, 3, 3),  # h = block
        (5, 2, 4),  # whole blocks
        (5, 3, 4),  # a truncated last block
        (5, 2, 5),
        (3, 2, 7),  # h > T
        (4, 4, 2),  # block = T
        (4, 4, 6),
        (2, 2, 3),
    ],
)
def test_law_of_the_accumulated_return(t, block, h):
    # Row i is (h + 1)**i: the digits of a sum in base h + 1 count the visits to each row.
    history = float(h + 1) ** np.arange(t) if h > 1 else np.arange(float(t))
    law = Counter(float(sum(history[i] for i in rows)) for rows in paths(t, block, h))
    model = bootstrap(history[:, None], block=block)
    assert_follows(simulate_losses(model, IDENTITY, 200_000, seed=1, horizon=h), law)


def test_whole_history_in_one_block_is_constant():
    model = bootstrap([[1.0], [10.0], [100.0]], block=3)
    for h, total in ((3, 111.0), (6, 222.0)):
        losses = simulate_losses(model, IDENTITY, 1000, seed=0, horizon=h)
        np.testing.assert_array_equal(losses, np.full(1000, total))


@pytest.mark.parametrize("name", ["Linear", "Quadratic"])
def test_var_and_es_match_the_exact_law(name):
    history, block, h, alpha = HISTORY[:6], 2, 5, 0.975
    total = np.array([history[rows].sum(axis=0) for rows in paths(6, block, h)])
    exact = np.sort(numpy_losses(BOOKS[name], total, h))
    # 210.6 of the 216 paths lie below the quantile, far enough from an integer.
    assert len(exact) == 216
    exact_var = exact[210]
    exact_es = exact_var + np.maximum(exact - exact_var, 0).mean() / (1 - alpha)
    losses = simulate_losses(
        bootstrap(history, block=block), BOOKS[name], 400_000, seed=2, horizon=h
    )
    v, es = var_es(losses, alpha, ci_level=0.999)
    assert v.value == pytest.approx(exact_var, rel=1e-9)
    assert es.ci[0] <= exact_es <= es.ci[1]


@pytest.mark.parametrize("name", ["Linear", "Quadratic", "Custom"])
def test_rows_stay_joint_across_factors(name):
    # Column 0 encodes the visited rows as above; it then determines the other columns.
    t, block, h = 5, 3, 4
    codes = float(h + 1) ** np.arange(t)
    history = np.column_stack([codes, codes[[2, 0, 4, 1, 3]], codes[[4, 2, 1, 3, 0]]])
    model = bootstrap(history, block=block)
    book = {
        "Linear": lambda w: portfolios.Linear(-w),
        "Quadratic": lambda w: portfolios.Quadratic(-w, np.zeros((3, 3))),
        "Custom": lambda w: portfolios.Custom(lambda r: -(r @ w), 3),
    }[name]
    r = np.column_stack(
        [simulate_losses(model, book(w), 2000, seed=3, horizon=h) for w in np.eye(3)]
    )
    visits = r[:, :1] // codes % (h + 1)
    np.testing.assert_array_equal(visits.sum(axis=1), h)
    np.testing.assert_array_equal(r, visits @ history)
    # A book of the three factors sees the same scenarios as the books of one.
    mixed = simulate_losses(model, book(np.array([1.0, 2.0, -3.0])), 2000, seed=3, horizon=h)
    np.testing.assert_array_equal(mixed, r @ [1.0, 2.0, -3.0])


# Streams ------------------------------------------------------------------------------


def assert_independent(a, b, t):
    """Chi-square test that the pairs ``(a, b)`` of rows are uniform on the ``t * t`` pairs."""
    assert_follows(a * t + b, dict.fromkeys(np.arange(float(t * t)).tolist(), 1))


@pytest.mark.parametrize("block", [1, 4])
def test_scenarios_are_independent(block):
    # With h = 1 the loss is the start row. A block carried over to the next scenario
    # keeps every single loss uniform, but makes neighbours consecutive rows.
    t = 5
    model = bootstrap(np.arange(float(t))[:, None], block=block)
    rows = simulate_losses(model, IDENTITY, 4 * CHUNK, seed=4)
    assert_independent(rows[::2], rows[1::2], t)
    chunks = rows.reshape(4, CHUNK)
    for i, j in itertools.combinations(range(4), 2):
        assert_independent(chunks[i], chunks[j], t)
    assert_independent(rows, simulate_losses(model, IDENTITY, 4 * CHUNK, seed=5), t)


def test_blocks_are_reset_between_multi_period_scenarios():
    # h = 2 is half a block: the first row of a scenario is independent of the last one's.
    t, h = 5, 2
    model = bootstrap(np.arange(float(t))[:, None], block=4)
    losses = simulate_losses(model, IDENTITY, 100_000, seed=6, horizon=h)
    start_of = {float(s + (s + 1) % t): s for s in range(t)}
    rows = np.array([start_of[x] for x in losses.tolist()])
    assert_independent(rows[::2], rows[1::2], t)


@pytest.mark.parametrize("name", BOOKS)
def test_results_do_not_depend_on_thread_count(name):
    model = bootstrap(block=3)
    one, four = (
        simulate_losses(model, BOOKS[name], N, seed=7, threads=k, horizon=5) for k in (1, 4)
    )
    assert one.shape == (N,)
    assert one.dtype == np.float64
    np.testing.assert_array_equal(one, four)


@pytest.mark.parametrize("name", ["Linear", "BlackScholes", "Custom"])
def test_a_shorter_run_is_a_prefix_of_a_longer_one(name):
    model = bootstrap(block=3)
    longest = simulate_losses(model, BOOKS[name], N, seed=8, horizon=5)
    for n in (1, 100, CHUNK, CHUNK + 1):
        shorter = simulate_losses(model, BOOKS[name], n, seed=8, horizon=5)
        np.testing.assert_array_equal(shorter, longest[:n])


def test_seed_controls_the_stream():
    model = bootstrap(block=2)
    runs = [simulate_losses(model, BOOK, 1000, seed=s) for s in (0, 1, 2**64 - 1, None, None)]
    for a, b in itertools.combinations(runs, 2):
        assert not np.array_equal(a, b)


def test_stream_is_pinned():
    # Sums of powers of 4 name the visited rows; the arithmetic is exact, so any change
    # comes from the RNG streams or the draw order.
    model = bootstrap(4.0 ** np.arange(8)[:, None], block=2)
    losses = simulate_losses(model, IDENTITY, CHUNK + 3, seed=11, horizon=3)
    assert losses[:4].tolist() == [81.0, 576.0, 4116.0, 36.0]
    assert losses[-3:].tolist() == [384.0, 5376.0, 20484.0]
    assert losses.sum() == 134595183.0


# The same scenarios for every portfolio -----------------------------------------------


@pytest.mark.parametrize("block, h", [(1, 1), (1, 5), (7, 3), (7, 20), (60, 70)])
def test_linear_zero_gamma_and_custom_agree(block, h):
    model = bootstrap(block=block)
    linear, quadratic, custom = (
        simulate_losses(model, book, N, seed=9, horizon=h)
        for book in (
            BOOK,
            portfolios.Quadratic(WEIGHTS, np.zeros((3, 3))),
            portfolios.Custom(lambda r: r @ WEIGHTS, 3),
        )
    )
    np.testing.assert_allclose(quadratic, linear, rtol=0, atol=1e-12)
    np.testing.assert_allclose(custom, linear, rtol=0, atol=1e-12)


@pytest.mark.parametrize("block, h", [(1, 1), (5, 4), (3, 10)])
@pytest.mark.parametrize("name", ["Quadratic", "BlackScholes", "Payoffs"])
def test_nonlinear_losses_match_numpy_on_the_same_returns(name, block, h):
    # The payoff is applied once, to the accumulated return; options lose h periods of life.
    model = bootstrap(block=block)
    total = accumulated_returns(model, 20_000, seed=10, horizon=h)
    losses = simulate_losses(model, BOOKS[name], 20_000, seed=10, horizon=h)
    expected = numpy_losses(BOOKS[name], total, h)
    np.testing.assert_allclose(losses, expected, rtol=1e-9, atol=1e-9)


def test_custom_does_not_depend_on_the_size_of_its_blocks(monkeypatch):
    model = bootstrap(block=3)
    sizes = []

    def fn(r):
        assert r.dtype == np.float64 and not r.flags.writeable
        sizes.append(len(r))
        return np.abs(r[:, 0]) + r[:, 1] * r[:, 2]

    book = portfolios.Custom(fn, 3)
    want = simulate_losses(model, book, N, seed=11, horizon=5)
    for chunks in (1, 2):
        monkeypatch.setattr(sim, "_BLOCK", chunks * CHUNK)
        sizes.clear()
        np.testing.assert_array_equal(simulate_losses(model, book, N, seed=11, horizon=5), want)
        assert sizes == ([CHUNK] * 3 + [17] if chunks == 1 else [2 * CHUNK, CHUNK + 17])


def test_no_warnings():
    # BOOKS hold short calls and negative gammas, which warn under a StudentT model.
    model = bootstrap(block=3)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for book, h in itertools.product(BOOKS.values(), (1, 5)):
            simulate_losses(model, book, 100, seed=0, horizon=h)


# Arguments ----------------------------------------------------------------------------


def test_block_is_a_keyword_that_defaults_to_one():
    assert bootstrap().block == 1
    with pytest.raises(TypeError, match="positional"):
        models.Bootstrap(HISTORY, 5)


@pytest.mark.parametrize("block", [3, np.int64(3), np.uint8(3)])
def test_block_is_stored_as_an_int(block):
    model = bootstrap(block=block)
    assert model.block == 3
    assert type(model.block) is int
    with pytest.raises(AttributeError):  # frozen
        model.block = 2


@pytest.mark.parametrize("block", [0, -1, len(HISTORY) + 1])
def test_block_out_of_range(block):
    with pytest.raises(ValueError, match=r"block must be in \[1, 60\]"):
        bootstrap(block=block)
    assert bootstrap(block=len(HISTORY)).block == len(HISTORY)


@pytest.mark.parametrize("block", [True, np.True_, 2.0, "2", None])
def test_block_must_be_an_integer(block):
    with pytest.raises(TypeError, match="block must be an integer"):
        bootstrap(block=block)


@pytest.mark.parametrize("n, error", [(0, ValueError), (-5, ValueError), (1e3, TypeError)])
@pytest.mark.parametrize("name", ["Linear", "Custom"])
def test_invalid_n(name, n, error):
    with pytest.raises(error, match="n must be"):
        simulate_losses(bootstrap(), BOOKS[name], n)


# The private engine -------------------------------------------------------------------


@pytest.mark.parametrize("block, h", [(1, 1), (4, 6)])
def test_core_returns_from_an_offset_continue_the_stream(block, h):
    full = _core.bootstrap_returns(HISTORY, block, N, 12, None, h)
    assert full.shape == (N, 3)
    for start, n in ((CHUNK, 100), (2 * CHUNK, N - 2 * CHUNK)):
        part = _core.bootstrap_returns(HISTORY, block, n, 12, None, h, start)
        np.testing.assert_array_equal(part, full[start : start + n])


LINEAR = ("linear", {"weights": WEIGHTS})
QUADRATIC = ("quadratic", {"delta": BOOKS["Quadratic"].delta, "gamma": BOOKS["Quadratic"].gamma})


@pytest.mark.parametrize("name, payoff", [("Linear", LINEAR), ("Quadratic", QUADRATIC)])
def test_core_payoff_on_the_same_draws(name, payoff):
    r = _core.bootstrap_returns(HISTORY, 4, N, 13, None, 6)
    direct = _core.bootstrap_losses(*payoff, HISTORY, 4, N, 13, None, 6)
    for threads in (1, 4):
        applied = _core.payoff_losses(*payoff, r, threads)
        np.testing.assert_allclose(applied, direct, rtol=0, atol=1e-12)
    np.testing.assert_allclose(direct, numpy_losses(BOOKS[name], r, 6), rtol=0, atol=1e-12)


def test_core_reads_any_memory_layout():
    fortran = np.asfortranarray(HISTORY)
    for call in (
        lambda a: _core.bootstrap_losses(*QUADRATIC, a, 4, 100, 14, None, 6),
        lambda a: _core.bootstrap_returns(a, 4, 100, 14, None, 6),
        lambda a: _core.payoff_losses(*QUADRATIC, a),
    ):
        np.testing.assert_array_equal(call(fortran), call(HISTORY))


def unaligned(array):
    """A copy of ``array`` whose data does not start on an 8-byte boundary."""
    buffer = np.zeros(array.nbytes + 9, "u1")
    offset = 1 + -buffer.ctypes.data % 8
    out = np.ndarray(array.shape, "f8", buffer=buffer.data, offset=offset)
    out[...] = array
    return out


PUTS = {
    k: np.array([v])
    for k, v in {"strike": 0.0, "quantity": 1.0, "premium": 0.0, "call": 0.0}.items()
}


@pytest.mark.parametrize(
    "call",
    [
        lambda: _core.bootstrap_losses(*LINEAR, HISTORY, 0, 10, 0),
        lambda: _core.bootstrap_losses(*LINEAR, HISTORY, 61, 10, 0),
        lambda: _core.bootstrap_losses(*LINEAR, HISTORY, 1, 10, 0, None, 0),
        lambda: _core.bootstrap_losses(*LINEAR, HISTORY[:0], 1, 10, 0),
        lambda: _core.bootstrap_losses(*LINEAR, np.zeros((5, 2)), 1, 10, 0),
        lambda: _core.bootstrap_losses("linear", {}, HISTORY, 1, 10, 0),
        lambda: _core.bootstrap_losses("nope", {"weights": WEIGHTS}, HISTORY, 1, 10, 0),
        lambda: _core.bootstrap_returns(HISTORY, 0, 10, 0),
        lambda: _core.bootstrap_returns(HISTORY, 61, 10, 0),
        lambda: _core.bootstrap_returns(HISTORY[:0], 1, 10, 0),
        lambda: _core.bootstrap_returns(HISTORY, 1, 10, 0, None, 0),
        lambda: _core.bootstrap_returns(HISTORY, 1, 10, 0, None, 1, 100),
        lambda: _core.payoff_losses(*LINEAR, np.zeros((5, 2))),
        lambda: _core.payoff_losses("linear", {}, HISTORY),
        lambda: _core.payoff_losses("nope", {"weights": WEIGHTS}, HISTORY),
        lambda: _core.bootstrap_losses(*LINEAR, HISTORY[:, :0], 1, 10, 0),
        lambda: _core.bootstrap_returns(HISTORY[:, :0], 1, 10, 0),
        lambda: _core.payoff_losses("linear", {"weights": np.zeros(0)}, np.zeros((5, 0))),
        lambda: _core.bootstrap_losses(*LINEAR, HISTORY, 1, 2**63, 0),
        lambda: _core.bootstrap_returns(HISTORY, 1, 2**63, 0),
        lambda: _core.payoff_losses("terminal", PUTS | {"factor": np.array([3.0])}, HISTORY),
        lambda: _core.bootstrap_returns(unaligned(HISTORY), 1, 10, 0),
        lambda: _core.payoff_losses("linear", {"weights": unaligned(WEIGHTS)}, HISTORY),
        lambda: _core.simulate_losses(*LINEAR, WEIGHTS, unaligned(np.eye(3)), None, 10, 0),
    ],
)
def test_core_raises_instead_of_panicking(call):
    with pytest.raises(ValueError):
        call()


def test_impossible_allocation_is_an_error():
    # 2**60 bytes: a size that a 64-bit address space cannot hold.
    with pytest.raises(MemoryError):
        simulate_losses(bootstrap(), BOOK, 2**57)
