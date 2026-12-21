"""Monte Carlo simulation of portfolio losses, run by the Rust core."""

import math
import warnings
from collections.abc import Callable

import numpy as np

from mcrisk import _core
from mcrisk._dispatch import PayoffSpec, check_pair, elliptical_model, engine_spec, payoff_spec
from mcrisk._tails import warn_if_heavy_tailed
from mcrisk._validation import finite, integer
from mcrisk._validation import horizon as _horizon
from mcrisk.models import Bootstrap, Historical, Model
from mcrisk.portfolios import Custom, Portfolio

# A bound on |z| for standard normal draws: P(|z| > 40) is below 1e-340.
_MAX_NORMAL = 40.0


def _resolve_seed(seed) -> int:
    if seed is None:
        return int(np.random.SeedSequence().generate_state(1, np.uint64)[0])
    return integer("seed", seed, low=0, high=2**64 - 1)


def _payoff_bound(payoff: PayoffSpec, terms: np.ndarray) -> float:
    """A bound on |loss|, given bounds ``terms`` on |R_j|; inf or NaN if it overflows."""
    q = payoff.payload
    if payoff.kind == "linear":
        return np.abs(q["weights"]) @ terms
    if payoff.kind == "quadratic":
        # |delta . R + R' gamma R / 2| <= |delta| . t + t' |gamma| t / 2.
        return np.abs(q["delta"]) @ terms + 0.5 * terms @ np.abs(q["gamma"]) @ terms
    t = terms[q["factor"].astype(np.intp)]
    qty = np.abs(q["quantity"])
    if payoff.kind == "terminal":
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


def _custom_losses(
    portfolio: Custom, n: int, returns: Callable[[int, int], np.ndarray]
) -> np.ndarray:
    """Losses of a ``Custom`` portfolio: ``fn`` on blocks of accumulated returns.

    ``returns(start, m)`` gives those of the scenarios ``start`` to ``start + m - 1``,
    shape ``(m, d)``; ``start`` is a multiple of ``_CHUNK``.
    """
    block = max(_CHUNK, min(_BLOCK, _BLOCK_FLOATS // portfolio.dim) // _CHUNK * _CHUNK)
    losses = np.empty(n)
    for start in range(0, n, block):
        m = min(block, n - start)
        r = returns(start, m)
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


def _elliptical_losses(model, portfolio, n, seed, threads, horizon) -> np.ndarray:
    """Losses under a ``Normal`` or ``StudentT`` model, for any portfolio but ``Custom``."""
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
        bound = _payoff_bound(spec.payoff, terms)
        if p is None:
            finite("the loss scale", bound)
    if gaussian_shortcut and math.isfinite(bound):
        # A sum of h i.i.d. N(mean, cov) periods is N(h mean, h cov): one draw.
        loc, chol, steps = loc_h, chol_h, 1
    return _core.simulate_losses(
        spec.payoff.kind, spec.payoff.payload, loc, chol, spec.df, n, seed, threads, steps
    )


def _elliptical_custom_losses(model, portfolio, n, seed, threads, horizon) -> np.ndarray:
    """Losses of a ``Custom`` portfolio under a ``Normal`` or ``StudentT`` model."""
    loc, chol, df = elliptical_model(model, portfolio, "simulate_losses")
    steps = horizon
    if df is None:
        # A sum of h i.i.d. N(mean, cov) periods is N(h mean, h cov): one draw.
        with np.errstate(over="ignore", invalid="ignore"):
            loc, chol, steps = horizon * loc, math.sqrt(horizon) * chol, 1
        if not (np.isfinite(loc).all() and np.isfinite(chol).all()):
            raise ValueError("the horizon-scaled mean or covariance overflows")
    return _custom_losses(
        portfolio,
        n,
        lambda start, m: _core.simulate_returns(loc, chol, df, m, seed, threads, steps, start),
    )


def _max_abs(array: np.ndarray) -> np.ndarray:
    """Largest absolute value of each column; NaN if the column has one."""
    return np.maximum(array.max(axis=0), -array.min(axis=0))


def _empirical_payoff(model, portfolio, horizon, terms: np.ndarray) -> PayoffSpec:
    """The payoff of ``portfolio``, checked not to overflow for ``|R_j| <= terms[j]``."""
    payoff = payoff_spec(model, portfolio, "simulate_losses", horizon)
    with np.errstate(over="ignore", invalid="ignore"):
        bound = _payoff_bound(payoff, terms)
    finite("the loss scale", bound)
    return payoff


def _finite_losses(losses: np.ndarray) -> np.ndarray:
    """``losses``, or ``ValueError`` if one overflowed.

    The bound on the payoff is attained by the data, so close to the largest float
    rounding and the intermediate results of the engine can still overflow.
    """
    finite("the loss scale", losses.min(), losses.max())
    return losses


def _historical_losses(model, portfolio, n, threads, horizon) -> np.ndarray:
    """Losses on the windows of ``horizon`` consecutive rows of the history, in time order."""
    periods = len(model.returns)
    if horizon > periods:
        raise ValueError(
            f"horizon must be at most the {periods} periods of the Historical model, got {horizon}"
        )
    windows = periods - horizon + 1
    if n is not None and n != windows:
        raise ValueError(
            f"n must be omitted or {windows}, the number of scenarios of this Historical "
            f"model for horizon={horizon}, got {n}"
        )
    # Each window is summed on its own: a running sum would carry the rounding error
    # (or the overflow) of one window over to the next ones. The view takes no memory.
    view = np.lib.stride_tricks.sliding_window_view(model.returns, horizon, axis=0)
    with np.errstate(over="ignore", invalid="ignore"):
        total = view.sum(axis=-1)
    terms = _max_abs(total)
    finite("the accumulated return", *terms)
    losses = None
    if not isinstance(portfolio, Custom):
        payoff = _empirical_payoff(model, portfolio, horizon, terms)
        losses = _finite_losses(_core.payoff_losses(payoff.kind, payoff.payload, total, threads))
    if horizon > 1:  # after every check, but before a Custom function runs
        warnings.warn(
            f"a Historical model with horizon={horizon} uses overlapping windows of its history: "
            "the losses are dependent, so the confidence intervals of var and es are usually "
            "too narrow",
            RuntimeWarning,
            stacklevel=3,
        )
    if losses is None:
        losses = _custom_losses(portfolio, windows, lambda start, m: total[start : start + m])
    return losses


def _bootstrap_losses(model, portfolio, n, seed, threads, horizon) -> np.ndarray:
    """Losses on ``n`` random paths of ``horizon`` rows of the history."""
    history, block = model.returns, model.block
    # A row can fill the whole path. The last factor covers the rounding of the sum.
    with np.errstate(over="ignore"):
        terms = horizon * _max_abs(history) * (1 + (horizon - 1) * np.finfo(np.float64).eps)
    finite("the accumulated return", *terms)
    if isinstance(portfolio, Custom):
        return _custom_losses(
            portfolio,
            n,
            lambda start, m: _core.bootstrap_returns(
                history, block, m, seed, threads, horizon, start
            ),
        )
    payoff = _empirical_payoff(model, portfolio, horizon, terms)
    return _finite_losses(
        _core.bootstrap_losses(
            payoff.kind, payoff.payload, history, block, n, seed, threads, horizon
        )
    )


def simulate_losses(
    model: Model,
    portfolio: Portfolio,
    n: int | None = None,
    *,
    seed: int | None = None,
    threads: int | None = None,
    horizon: int = 1,
) -> np.ndarray:
    """Simulate ``n`` losses of ``portfolio`` under ``model``, over ``horizon`` periods.

    Returns a float64 array of shape ``(n,)``; positive values are losses.

    With ``horizon=h > 1``, each scenario is a path of ``h`` periods of ``model``
    and the loss is ``-weights . (R_1 + ... + R_h)``. This treats
    ``R`` as additive per-period P&L per unit position: positions are held
    fixed over the horizon and returns do not compound. Non-linear portfolios
    (``Quadratic``, ``BlackScholes``, ``Payoffs``, ``Custom``) are evaluated once on the
    accumulated return ``R_1 + ... + R_h``, with the same fixed-position assumption.
    A ``BlackScholes`` book is revalued ``horizon * period`` years from now.

    The model decides how the periods of a scenario are drawn:

    - ``Normal``, ``StudentT``: independently. For a ``StudentT`` model each period
      has its own mixing variable, so the multi-period loss is not Student-t.
    - ``Bootstrap``: as blocks of consecutive rows of its history, from random starts.
    - ``Historical``: nothing is random. The scenarios are the ``T - h + 1`` windows
      of ``h`` consecutive rows of its ``T``-row history, in time order.

    Args:
        model: Distribution of the risk-factor returns over one period.
        portfolio: Maps returns to a loss; same dimension as ``model``.
        n: Number of scenarios. Required, except for a ``Historical`` model: its
            history sets the number, so omit ``n`` or pass exactly ``T - horizon + 1``.
        seed: An integer in ``[0, 2**64)`` for reproducible results, or ``None``
            for fresh randomness on every call. A given seed gives identical
            results whatever the thread count. No effect for a ``Historical`` model.
        threads: Worker threads; ``None`` uses all cores.
        horizon: Number of periods the loss accumulates over, e.g. 5 for a
            weekly or 22 for a monthly loss with a daily model.

    Raises:
        TypeError: ``model`` or ``portfolio`` is not an mcrisk model or
            portfolio; ``n``, ``seed``, ``threads`` or ``horizon`` is not an
            integer; or ``n`` is omitted for a model other than ``Historical``.
        ValueError: the dimensions differ; ``n < 1``; ``seed`` is out of range;
            ``threads < 1``; ``horizon`` is outside ``[1, 2**53]``; for a
            ``Historical`` model, ``horizon`` exceeds the number of rows or ``n``
            is not the number of windows; the accumulated return or the loss
            scale overflows; or a ``Custom`` function returns an invalid P&L
            (wrong shape, non-real or non-finite).
        NotImplementedError: the pair of model and portfolio is not supported.

    Warns:
        TailRiskWarning: under a ``StudentT`` model the loss tail is so heavy
            that Expected Shortfall is infinite (tail index at most 1) or has
            infinite variance (at most 2). VaR is not affected. See
            :class:`mcrisk.TailRiskWarning`.
        RuntimeWarning: a ``Historical`` model with ``horizon > 1``: overlapping
            windows give dependent losses, so the confidence intervals of
            ``var`` and ``es`` are usually too narrow.
    """
    check_pair(model, portfolio)
    if n is not None:
        n = integer("n", n, low=1)
    elif not isinstance(model, Historical):
        raise TypeError(
            f"n, the number of scenarios, is required for a {type(model).__name__} model"
        )
    seed = _resolve_seed(seed)
    if threads is not None:
        threads = integer("threads", threads, low=1)
    horizon = _horizon(horizon)
    warn_if_heavy_tailed(model, portfolio)
    if isinstance(model, Historical):
        return _historical_losses(model, portfolio, n, threads, horizon)
    if isinstance(model, Bootstrap):
        return _bootstrap_losses(model, portfolio, n, seed, threads, horizon)
    if isinstance(portfolio, Custom):
        return _elliptical_custom_losses(model, portfolio, n, seed, threads, horizon)
    return _elliptical_losses(model, portfolio, n, seed, threads, horizon)
