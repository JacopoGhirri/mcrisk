"""BlackScholes and Payoffs portfolios: prices, theta, conventions, references, validation."""

import dataclasses

import numpy as np
import pytest
from conftest import with_entry
from reference import numpy_impl
from scipy import stats

from mcrisk import _core, exact_es, exact_var, models, portfolios, simulate_losses, var_es
from mcrisk._estimators import _tail

# Heavy-tailed options books are simulated on purpose here; see tests/test_tails.py.
pytestmark = pytest.mark.filterwarnings("ignore::mcrisk.TailRiskWarning")

# Three underlyings with daily-sized returns.
MU = np.array([0.0005, -0.0002, 0.0])
VOLS = np.array([0.02, 0.015, 0.03])
CORR = np.array([[1.0, 0.3, -0.2], [0.3, 1.0, 0.5], [-0.2, 0.5, 1.0]])
SIGMA = CORR * np.outer(VOLS, VOLS)
DF = 6.0

SPOT = np.array([100.0, 50.0, 80.0])
STRIKE = np.array([95.0, 55.0, 80.0])
VOL = np.array([0.25, 0.3, 0.4])
RATE = np.array([0.03, 0.01, 0.0])
EXPIRY = np.array([0.5, 0.25, 0.1])
KIND = ["call", "put", "call"]
QTY = np.array([200.0, 300.0, -150.0])


def model(df=None):
    return models.Normal(MU, SIGMA) if df is None else models.StudentT(MU, SIGMA, df)


def book(**overrides):
    args = dict(
        spot=SPOT, strike=STRIKE, vol=VOL, rate=RATE, expiry=EXPIRY, kind=KIND, quantity=QTY
    )
    args.update(overrides)
    return portfolios.BlackScholes(**args)


def tiny_model(d):
    """A model with (almost) no randomness, to isolate the deterministic revaluation."""
    return models.Normal(np.zeros(d), 1e-40 * np.eye(d))


def price(is_call, s, k, vol, rate, tau):
    return float(numpy_impl.bs_price(is_call, s, k, vol, rate, tau))


def test_reference_price_known_value():
    # Hull: S=42, K=40, r=10%, vol=20%, T=0.5.
    assert price(True, 42.0, 40.0, 0.2, 0.1, 0.5) == pytest.approx(4.759422392871532, abs=1e-12)
    assert price(False, 42.0, 40.0, 0.2, 0.1, 0.5) == pytest.approx(0.808599372900087, abs=1e-12)


@pytest.mark.parametrize("horizon", [1, 5])
def test_zero_shock_loss_is_minus_theta(horizon):
    b = book(period=1 / 252)
    losses = simulate_losses(tiny_model(3), b, 100, seed=1, horizon=horizon)
    tau = EXPIRY - horizon / 252
    expected = 0.0
    for i in range(3):
        v1 = price(KIND[i] == "call", SPOT[i], STRIKE[i], VOL[i], RATE[i], max(tau[i], 0.0))
        v0 = price(KIND[i] == "call", SPOT[i], STRIKE[i], VOL[i], RATE[i], EXPIRY[i])
        expected -= QTY[i] * (v1 - v0)
    np.testing.assert_allclose(losses, expected, rtol=1e-9, atol=1e-9)


def test_put_call_parity_through_the_engine():
    # Long a call and short a put on one factor: V_c - V_p = S - K exp(-r tau), so the
    # zero-shock P&L is -K (exp(-r tau_h) - exp(-r tau_0)).
    s, k, r, vol, t0 = 100.0, 90.0, 0.04, 0.3, 0.75
    period, h = 0.01, 3
    b = portfolios.BlackScholes(
        [s, s], [k, k], vol, r, t0, ["call", "put"], [1.0, -1.0], [0, 0], dim=1, period=period
    )
    losses = simulate_losses(tiny_model(1), b, 10, seed=0, horizon=h)
    pnl = -k * (np.exp(-r * (t0 - h * period)) - np.exp(-r * t0))
    np.testing.assert_allclose(losses, -pnl, rtol=1e-9, atol=1e-9)


def test_intrinsic_value_when_expired_before_the_horizon():
    # expiry 0.01 < 5 / 252: both options are at their intrinsic values at the horizon.
    b = portfolios.BlackScholes(
        [100.0, 100.0], [95.0, 105.0], 0.3, 0.02, 0.01, ["call", "put"], [1.0, 2.0], period=1 / 252
    )
    m = tiny_model(2)
    losses = simulate_losses(m, b, 5, seed=0, horizon=5)
    v0 = [price(True, 100, 95, 0.3, 0.02, 0.01), price(False, 100, 105, 0.3, 0.02, 0.01)]
    pnl = (5.0 - v0[0]) + 2.0 * (5.0 - v0[1])
    np.testing.assert_allclose(losses, -pnl, rtol=1e-9, atol=1e-9)


def test_deep_in_and_out_of_the_money():
    s, r, t0 = 100.0, 0.02, 0.5
    tiny = tiny_model(1)
    # Deep OTM call is worth nothing, now and later.
    otm = portfolios.BlackScholes([s], [1e6], [0.2], [r], [t0], "call", [1.0], period=1e-9)
    assert abs(simulate_losses(tiny, otm, 3, seed=0)).max() < 1e-12
    # Deep ITM call: V = S - K exp(-r tau), so the loss follows the return one-for-one
    # (log returns: S exp(x) - S) up to the tiny theta.
    itm = portfolios.BlackScholes([s], [1e-3], [0.2], [r], [t0], "call", [1.0], period=1e-9)
    m = models.Normal([0.0], [[1e-4]])
    losses = simulate_losses(m, itm, 1000, seed=1)
    x = _core.simulate_returns(np.zeros(1), np.array([[1e-2]]), None, 1000, 1, None, 1)[:, 0]
    np.testing.assert_allclose(losses, -s * np.expm1(x), rtol=1e-6, atol=1e-6)


def test_agrees_with_delta_gamma_for_small_moves():
    # One call; log return x: V(S e^x) ~ V + (S Delta) x + (S^2 Gamma + S Delta) x^2 / 2.
    s, k, vol, r, t0, q = 100.0, 100.0, 0.25, 0.03, 0.5, 400.0
    sd = np.sqrt(vol**2 * t0)
    d1 = (np.log(s / k) + (r + 0.5 * vol**2) * t0) / sd
    delta = q * s * stats.norm.cdf(d1)
    gamma = q * (s * s * stats.norm.pdf(d1) / (s * sd) + s * stats.norm.cdf(d1) * 1.0)
    m = models.Normal([0.0], [[1e-6]])  # 0.1% moves
    full = portfolios.BlackScholes([s], [k], [vol], [r], [t0], "call", [q], period=1e-12)
    approx = portfolios.Quadratic([delta], [[gamma]])
    a = simulate_losses(m, full, 20_000, seed=2)
    b = simulate_losses(m, approx, 20_000, seed=2)
    assert np.abs(a - b).max() < 1e-4 * np.abs(b).max()


@pytest.mark.parametrize("returns", ["log", "simple", "absolute"])
@pytest.mark.parametrize("df", [None, DF])
@pytest.mark.parametrize("h", [1, 4])
def test_losses_match_numpy_on_the_same_returns(returns, df, h):
    # Compare elementwise on the engine's own accumulated returns. (A Normal model with
    # horizon > 1 draws once from N(h mu, h Sigma), so use the stepwise reference there.)
    if df is None and h > 1:
        pytest.skip("the Gaussian shortcut draws once: covered by the interval test")
    m = model(df)
    b = book(returns=returns, factor=[2, 0, 1], dim=3)
    r = _core.simulate_returns(m.mean if df is None else m.loc, m.chol, df, 20_000, 3, None, h)
    ours = simulate_losses(m, b, 20_000, seed=3, horizon=h)
    ref = numpy_impl.black_scholes_losses(b, r, h)
    np.testing.assert_allclose(ours, ref, rtol=1e-9, atol=1e-7)


@pytest.mark.parametrize("returns", ["log", "simple", "absolute"])
@pytest.mark.parametrize("df", [None, DF])
@pytest.mark.parametrize("h", [1, 3])
def test_intervals_contain_numpy_reference(returns, df, h):
    m = model(df)
    b = book(returns=returns)
    ours = simulate_losses(m, b, 1_000_000, seed=4, horizon=h)
    big = numpy_impl.simulate_black_scholes_losses(b, MU, m.chol, df, 4_000_000, 5, horizon=h)
    ref = _tail(big, 0.99, 0.99, tail_stats=numpy_impl.tail_stats)
    v, es = var_es(ours, 0.99, ci_level=0.99)
    assert v.ci[0] <= ref.var().value <= v.ci[1]
    assert es.ci[0] <= ref.es().value <= es.ci[1]


@pytest.mark.parametrize("returns, move", [("simple", -1.5), ("absolute", -150.0)])
def test_floors_at_zero_for_non_log_conventions(returns, move):
    # The spot would go negative: it is floored at 0, where the put is worth K exp(-r tau).
    b = portfolios.BlackScholes([100.0], [100.0], 0.2, 0.01, 0.5, "put", [1.0], returns=returns)
    down = models.Normal([move], [[1e-16]])
    (loss,) = simulate_losses(down, b, 1, seed=0)
    v0 = price(False, 100, 100, 0.2, 0.01, 0.5)
    v1 = 100.0 * np.exp(-0.01 * (0.5 - 1 / 252))
    assert loss == pytest.approx(-(v1 - v0), abs=1e-9)


def test_thread_count_does_not_change_results():
    for df in (None, DF):
        for portfolio in (book(), portfolios.Payoffs(STRIKE * 0.0, KIND, QTY)):
            runs = [
                simulate_losses(model(df), portfolio, 100_000, seed=6, threads=t, horizon=3)
                for t in (1, 4)
            ]
            np.testing.assert_array_equal(*runs)


@pytest.mark.parametrize("exact", [exact_var, exact_es])
@pytest.mark.parametrize("portfolio", [book(), portfolios.Payoffs(STRIKE * 0.0, KIND, QTY)])
def test_no_closed_form(exact, portfolio):
    with pytest.raises(NotImplementedError, match=type(portfolio).__name__):
        exact(model(), portfolio, 0.99)


def test_overflow_is_an_error():
    # Wide returns can take the spot to SPOT_MAX, and quantity * SPOT_MAX overflows.
    wild = models.Normal(np.zeros(3), 1e4 * np.eye(3))
    simulate_losses(wild, book(), 10, seed=0)
    with pytest.raises(ValueError, match="the loss scale overflowed"):
        simulate_losses(wild, book(quantity=QTY * 1e60), 10, seed=0)


@pytest.mark.parametrize("returns", ["log", "simple", "absolute"])
def test_wide_returns_cap_the_spot(returns):
    # Returns in percent units (vol 2000%): S0 exp(R) overflows, but the engine
    # caps the spot at SPOT_MAX, so the bound and the losses stay finite.
    wild = models.Normal(np.zeros(3), 400.0 * np.eye(3))
    losses = simulate_losses(wild, book(returns=returns), 10_000, seed=0)
    assert np.isfinite(losses).all()
    assert np.abs(losses).max() <= np.abs(QTY).sum() * 2 * _core.SPOT_MAX


def test_long_horizon_log_book_is_not_an_overflow():
    # terms = 40 * 0.03 * 1024 > 709: exp(terms) overflows in the bound only.
    losses = simulate_losses(model(), book(), 1000, seed=0, horizon=2**20)
    assert np.isfinite(losses).all()


@pytest.mark.parametrize("kind", ["call", "put"])
def test_far_tail_student_t_losses_are_finite(kind):
    # df=1.5 draws reach log returns of 700+ in a few million scenarios; an index
    # level spot and a large quantity used to give inf (call) or NaN (put) losses.
    heavy = models.StudentT(np.zeros(1), np.eye(1), 1.5)
    b = portfolios.BlackScholes([4e4], [4e4], 0.2, 0.0, 0.25, kind, [1e3])
    losses = simulate_losses(heavy, b, 200_000, seed=1)
    assert np.isfinite(losses).all()
    var_es(losses, 0.99)


def test_dimension_mismatch_and_factor_map():
    with pytest.raises(ValueError, match="risk factor"):
        simulate_losses(models.Normal(MU[:2], SIGMA[:2, :2]), book(), 10, seed=0)
    # Two positions on factor 1 of a three-factor model; factors 0 and 2 unused.
    b = portfolios.BlackScholes(
        [50.0, 50.0], [55.0, 45.0], 0.3, 0.01, 0.25, ["put", "call"], [10.0, 20.0], [1, 1], dim=3
    )
    assert b.dim == 3
    losses = simulate_losses(model(), b, 1000, seed=0)
    assert np.isfinite(losses).all()


# Payoffs ------------------------------------------------------------------------------

PAYOFFS = portfolios.Payoffs([0.01, -0.02, 0.0], ["call", "put", "call"], [5.0, -3.0, 2.0], 0.1)


@pytest.mark.parametrize("df", [None, DF])
def test_payoffs_match_numpy_on_the_same_returns(df):
    m = model(df)
    r = _core.simulate_returns(m.mean if df is None else m.loc, m.chol, df, 20_000, 3, None, 1)
    ours = simulate_losses(m, PAYOFFS, 20_000, seed=3)
    np.testing.assert_allclose(ours, numpy_impl.terminal_losses(PAYOFFS, r), rtol=0, atol=1e-12)
    pnl = (
        5.0 * (np.maximum(r[:, 0] - 0.01, 0) - 0.1)
        - 3.0 * (np.maximum(-(r[:, 1] + 0.02), 0) - 0.1)
        + 2.0 * (np.maximum(r[:, 2], 0) - 0.1)
    )
    np.testing.assert_allclose(ours, -pnl, rtol=0, atol=1e-12)


@pytest.mark.parametrize("df", [None, DF])
@pytest.mark.parametrize("h", [1, 3])
def test_payoffs_intervals_contain_numpy_reference(df, h):
    m = model(df)
    ours = simulate_losses(m, PAYOFFS, 1_000_000, seed=4, horizon=h)
    big = numpy_impl.simulate_terminal_losses(PAYOFFS, MU, m.chol, df, 4_000_000, 5, horizon=h)
    ref = _tail(big, 0.99, 0.99, tail_stats=numpy_impl.tail_stats)
    v, es = var_es(ours, 0.99, ci_level=0.99)
    assert v.ci[0] <= ref.var().value <= v.ci[1]
    assert es.ci[0] <= ref.es().value <= es.ci[1]


def test_payoffs_gaussian_mean_matches_formula():
    # One call on R ~ N(h mu, h s^2): E max(R - K, 0) = (m - K) Phi(z) + s phi(z).
    h, mu, sd, k, prem = 4, 0.001, 0.02, 0.005, 0.002
    p = portfolios.Payoffs([k], "call", [1.0], prem)
    m = models.Normal([mu], [[sd**2]])
    losses = simulate_losses(m, p, 4_000_000, seed=8, horizon=h)
    mean, s = h * mu, sd * np.sqrt(h)
    z = (mean - k) / s
    expected = -((mean - k) * stats.norm.cdf(z) + s * stats.norm.pdf(z) - prem)
    assert losses.mean() == pytest.approx(expected, abs=6 * losses.std() / np.sqrt(losses.size))


# Validation ---------------------------------------------------------------------------


def test_black_scholes_attributes_and_immutability():
    b = book()
    assert b.dim == 3 and isinstance(b, portfolios.Portfolio)
    assert b.kind == tuple(KIND) and b.period == 1 / 252 and b.returns == "log"
    np.testing.assert_array_equal(b.factor, [0, 1, 2])
    with pytest.raises(ValueError, match="read-only"):
        b.spot[0] = 1.0
    with pytest.raises(dataclasses.FrozenInstanceError):
        b.returns = "simple"
    scalar = book(vol=0.2, rate=0.01, expiry=0.5)
    np.testing.assert_array_equal(scalar.vol, [0.2] * 3)


@pytest.mark.parametrize("mapping", [{}, {"factor": [0, 1, 2], "dim": 3}], ids=["default", "given"])
def test_factor_is_read_only(mapping):
    for portfolio in (book(**mapping), portfolios.Payoffs(np.zeros(3), "call", QTY, **mapping)):
        with pytest.raises(ValueError, match="read-only"):
            portfolio.factor[0] = 1


@pytest.mark.parametrize(
    "overrides, error, message",
    [
        ({"spot": with_entry(SPOT, 1, 0.0)}, ValueError, r"spot must be positive, got spot\[1\]"),
        ({"strike": with_entry(STRIKE, 0, -1.0)}, ValueError, "strike must be positive"),
        ({"vol": with_entry(VOL, 2, 0.0)}, ValueError, "vol must be positive"),
        ({"expiry": 0.0}, ValueError, "expiry must be positive"),
        ({"rate": with_entry(RATE, 0, np.nan)}, ValueError, r"rate\[0\] = nan"),
        ({"quantity": with_entry(QTY, 0, np.inf)}, ValueError, r"quantity\[0\] = inf"),
        ({"quantity": QTY[:2]}, ValueError, "one entry per position"),
        ({"kind": ["call", "put", "straddle"]}, ValueError, r"kind\[2\]"),
        ({"kind": ["call", "put"]}, ValueError, "one entry per position"),
        ({"kind": ["call", "put", 3]}, TypeError, r"kind\[2\]"),
        ({"kind": 5}, TypeError, "kind must be"),
        ({"returns": "pct"}, ValueError, "returns must be one of"),
        ({"period": 0.0}, ValueError, "period must be positive"),
        ({"period": float("inf")}, ValueError, "period must be positive"),
        ({"period": "1"}, TypeError, "period must be a real number"),
        ({"spot": SPOT.astype(str)}, TypeError, "spot must hold real numbers"),
        ({"spot": []}, ValueError, "at least one position"),
        ({"factor": [0, 1, 3], "dim": 3}, ValueError, r"factor\[2\] = 3"),
        ({"factor": [0, 1, -1], "dim": 3}, ValueError, r"factor\[2\] = -1"),
        ({"factor": [0, 1, 2]}, ValueError, "dim .* is required"),
        ({"factor": [0.0, 1.0, 2.0], "dim": 3}, TypeError, "factor must hold integers"),
        ({"factor": [0, 1], "dim": 3}, ValueError, "one entry per position"),
        ({"dim": 4}, ValueError, "without factor, dim must equal"),
    ],
)
def test_black_scholes_invalid(overrides, error, message):
    with pytest.raises(error, match=message):
        book(**overrides)


@pytest.mark.parametrize(
    "args, error, message",
    [
        (([0.0, 1.0], ["call", "x"], [1.0, 1.0]), ValueError, r"kind\[1\]"),
        (([0.0, np.nan], "call", [1.0, 1.0]), ValueError, r"strike\[1\] = nan"),
        (([0.0, 1.0], "call", [1.0]), ValueError, "one entry per position"),
        (([0.0, 1.0], "call", [1.0, 1.0], [0.0, np.inf]), ValueError, r"premium\[1\] = inf"),
        (([0.0, 1.0], "call", [1.0, 1.0], 0.0, [0, 5]), ValueError, "dim .* is required"),
        (([[0.0]], "call", [1.0]), ValueError, "strike must be 1-D"),
    ],
)
def test_payoffs_invalid(args, error, message):
    with pytest.raises(error, match=message):
        portfolios.Payoffs(*args)


def test_payoffs_factor_map_and_dim():
    p = portfolios.Payoffs([0.0, 0.0], "put", [1.0, 1.0], factor=[2, 2], dim=3)
    assert p.dim == 3 and p.premium.tolist() == [0.0, 0.0] and p.kind == ("put", "put")
    with pytest.raises(ValueError, match=r"factor\[1\] = 3"):
        portfolios.Payoffs([0.0, 0.0], "put", [1.0, 1.0], factor=[2, 3], dim=3)
