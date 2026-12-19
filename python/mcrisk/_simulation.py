"""Monte Carlo simulation of portfolio losses, run by the Rust core."""

import math

import numpy as np

from mcrisk import _core
from mcrisk._dispatch import check_pair, engine_spec
from mcrisk._tails import warn_if_heavy_tailed
from mcrisk._validation import finite, integer
from mcrisk._validation import horizon as _horizon
from mcrisk.models import Model, Normal, StudentT
from mcrisk.portfolios import Custom, Portfolio

# A bound on |z| for standard normal draws: P(|z| > 40) is below 1e-340.
_MAX_NORMAL = 40.0


def _resolve_seed(seed) -> int:
    if seed is None:
        return int(np.random.SeedSequence().generate_state(1, np.uint64)[0])
    return integer("seed", seed, low=0, high=2**64 - 1)


def _payoff_bound(spec, terms: np.ndarray) -> float:
    """A bound on |loss| for non-linear payoffs, given bounds ``terms`` on |R_j|."""
    q = spec.payload
    if spec.kind == "quadratic":
        # |delta . R + R' gamma R / 2| <= |delta| . t + t' |gamma| t / 2.
        return np.abs(q["delta"]) @ terms + 0.5 * terms @ np.abs(q["gamma"]) @ terms
    t = terms[q["factor"].astype(np.intp)]
    qty = np.abs(q["quantity"])
    if spec.kind == "terminal":
        return float(qty @ (t + np.abs(q["strike"]) + np.abs(q["premium"])))
    # Black-Scholes: a call is worth at most S and a put at most K exp(|r| T), up to
    # 2 K exp(|r| T) in all; S is bounded by the largest spot the convention allows,
    # and the engine never moves it above max(SPOT_MAX, spot).
    code = float(q["returns"][0])
    if code == 0.0:
        spot_max = q["spot"] * np.exp(t)  # inf on overflow, capped below
    elif code == 1.0:
        spot_max = q["spot"] * (1.0 + t)
    else:
        spot_max = q["spot"] + t
    spot_max = np.minimum(spot_max, np.maximum(_core.SPOT_MAX, q["spot"]))
    carry = q["strike"] * np.exp(np.abs(q["rate"]) * q["expiry"])
    return float(qty @ (spot_max + q["spot"] + 2.0 * carry))


# Scenarios per call of a Custom function: a multiple of the engine's chunk (2**14)
# so that blocks concatenate to the unblocked stream, capped to about 2**22 floats.
_CHUNK = 1 << 14
_BLOCK = 1 << 16
_BLOCK_FLOATS = 1 << 22


def _custom_losses(model, portfolio, n, seed, threads, horizon) -> np.ndarray:
    """Losses of a ``Custom`` portfolio: ``fn`` on blocks of simulated returns."""
    d = model.dim
    if isinstance(model, Normal):
        loc, df = model.mean, None
        # A sum of h i.i.d. N(mean, cov) periods is N(h mean, h cov): one draw.
        with np.errstate(over="ignore", invalid="ignore"):
            loc, chol, steps = horizon * loc, math.sqrt(horizon) * model.chol, 1
        if not (np.isfinite(loc).all() and np.isfinite(chol).all()):
            raise ValueError("the horizon-scaled mean or covariance overflows")
    elif isinstance(model, StudentT):
        loc, chol, df, steps = model.loc, model.chol, model.df, horizon
    else:
        raise NotImplementedError(
            f"simulate_losses does not support a {type(model).__name__} model "
            f"with a {type(portfolio).__name__} portfolio"
        )
    block = max(_CHUNK, min(_BLOCK, _BLOCK_FLOATS // d) // _CHUNK * _CHUNK)
    losses = np.empty(n)
    for start in range(0, n, block):
        m = min(block, n - start)
        r = _core.simulate_returns(loc, chol, df, m, seed, threads, steps, start)
        r.flags.writeable = False
        pnl = portfolio.fn(r)
        losses[start : start + m] = -_custom_pnl(pnl, m, start)
    return losses


def _custom_pnl(pnl, m: int, start: int) -> np.ndarray:
    """``pnl`` as a float64 ``(m,)`` array, or ``ValueError`` naming the first problem."""
    where = f"scenarios {start} to {start + m - 1}"
    try:
        a = np.asarray(pnl)
    except Exception as exc:
        raise ValueError(f"Custom fn must return an array of P&L ({where}): {exc}") from exc
    if a.dtype.kind not in "iuf":
        raise ValueError(f"Custom fn must return real numbers, got dtype {a.dtype} ({where})")
    if a.shape != (m,):
        raise ValueError(f"Custom fn must return shape ({m},), got {a.shape} ({where})")
    a = a.astype(np.float64)
    bad = ~np.isfinite(a)
    if bad.any():
        i = int(np.argmax(bad))
        raise ValueError(f"Custom fn returned {a[i]} for scenario {start + i}")
    return a


def simulate_losses(
    model: Model,
    portfolio: Portfolio,
    n: int,
    *,
    seed: int | None = None,
    threads: int | None = None,
    horizon: int = 1,
) -> np.ndarray:
    """Simulate ``n`` losses of ``portfolio`` under ``model``, over ``horizon`` periods.

    Returns a float64 array of shape ``(n,)``; positive values are losses.

    With ``horizon=h > 1``, each scenario draws ``h`` independent periods from
    ``model`` and the loss is ``-weights . (R_1 + ... + R_h)``. This treats
    ``R`` as additive per-period P&L per unit position: positions are held
    fixed over the horizon and returns do not compound. Non-linear portfolios
    (``Quadratic``, ``BlackScholes``, ``Payoffs``, ``Custom``) are evaluated once on the
    accumulated return ``R_1 + ... + R_h``, with the same fixed-position assumption.
    For a ``StudentT`` model each period has its own mixing variable, so the periods are
    independent and the multi-period loss is not Student-t. A ``BlackScholes``
    book is revalued ``horizon * period`` years from now.

    Args:
        model: Distribution of the risk-factor returns over one period.
        portfolio: Maps returns to a loss; same dimension as ``model``.
        n: Number of scenarios.
        seed: An integer in ``[0, 2**64)`` for reproducible results, or ``None``
            for fresh randomness on every call. A given seed gives identical
            results whatever the thread count.
        threads: Worker threads; ``None`` uses all cores.
        horizon: Number of periods the loss accumulates over, e.g. 5 for a
            weekly or 22 for a monthly loss with a daily model.

    Raises:
        TypeError: ``model`` or ``portfolio`` is not an mcrisk model or
            portfolio, or ``n``, ``seed``, ``threads`` or ``horizon`` is not an
            integer.
        ValueError: the dimensions differ; ``n < 1``; ``seed`` is out of range;
            ``threads < 1``; ``horizon`` is outside ``[1, 2**53]``; the loss
            scale overflows; or a ``Custom`` function returns an invalid P&L
            (wrong shape, non-real or non-finite).
        NotImplementedError: the pair of model and portfolio is not supported.

    Warns:
        TailRiskWarning: under a ``StudentT`` model the loss tail is so heavy
            that Expected Shortfall is infinite (tail index at most 1) or has
            infinite variance (at most 2). VaR is not affected. See
            :class:`mcrisk.TailRiskWarning`.
    """
    check_pair(model, portfolio)
    n = integer("n", n, low=1)
    seed = _resolve_seed(seed)
    if threads is not None:
        threads = integer("threads", threads, low=1)
    horizon = _horizon(horizon)
    warn_if_heavy_tailed(model, portfolio)
    if isinstance(portfolio, Custom):
        return _custom_losses(model, portfolio, n, seed, threads, horizon)
    spec = engine_spec(model, portfolio, "simulate_losses", horizon)
    loc, chol, steps = spec.loc, spec.chol, horizon
    gaussian_shortcut = spec.df is None and horizon > 1
    # The engine evaluates the payoff on terms |R_j| <= |loc_h_j| + _MAX_NORMAL *
    # sum|chol_h row j| for Gaussian draws (_MAX_NORMAL: see above). Take the
    # one-draw shortcut only if the payoff cannot overflow on those bounds. A linear
    # book whose bound overflows (the summed terms can, though the loss scale is
    # finite) steps through the periods instead; for a non-linear one the bound is
    # the loss scale, and its overflow is an error.
    with np.errstate(over="ignore", invalid="ignore"):
        loc_h, chol_h = horizon * loc, math.sqrt(horizon) * chol
        terms = np.abs(loc_h) + _MAX_NORMAL * np.abs(chol_h).sum(axis=1)
        p = spec.linear
        if p is not None:
            # Linear: the closed-form scale; the bound is on the summed terms.
            finite("the loss scale", horizon * p.m, math.sqrt(horizon) * p.s)
            bound = np.abs(p.weights) @ terms
        else:
            bound = _payoff_bound(spec, terms)
            finite("the loss scale", bound)
    if gaussian_shortcut and math.isfinite(bound):
        # A sum of h i.i.d. N(mean, cov) periods is N(h mean, h cov): one draw.
        loc, chol, steps = loc_h, chol_h, 1
    return _core.simulate_losses(
        spec.kind, spec.payload, loc, chol, spec.df, n, seed, threads, steps
    )
