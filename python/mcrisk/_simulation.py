"""Monte Carlo simulation of portfolio losses, run by the Rust core."""

import math

import numpy as np

from mcrisk import _core
from mcrisk._dispatch import check_pair, engine_spec
from mcrisk._validation import finite, integer
from mcrisk._validation import horizon as _horizon
from mcrisk.models import Model
from mcrisk.portfolios import Portfolio

# A bound on |z| for standard normal draws: P(|z| > 40) is below 1e-340.
_MAX_NORMAL = 40.0


def _resolve_seed(seed) -> int:
    if seed is None:
        return int(np.random.SeedSequence().generate_state(1, np.uint64)[0])
    return integer("seed", seed, low=0, high=2**64 - 1)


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
    (``Quadratic``) are evaluated once on the accumulated return
    ``R_1 + ... + R_h``, with the same fixed-position assumption. For a ``StudentT``
    model each period has its own mixing variable, so the periods are
    independent and the multi-period loss is not Student-t.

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
            ``threads < 1``; ``horizon`` is outside ``[1, 2**53]``; or the loss
            scale overflows.
        NotImplementedError: the pair of model and portfolio is not supported.
    """
    check_pair(model, portfolio)
    n = integer("n", n, low=1)
    seed = _resolve_seed(seed)
    if threads is not None:
        threads = integer("threads", threads, low=1)
    horizon = _horizon(horizon)
    spec = engine_spec(model, portfolio, "simulate_losses")
    loc, chol, steps = spec.loc, spec.chol, horizon
    gaussian_shortcut = spec.df is None and horizon > 1
    # The engine evaluates the payoff on terms |R_j| <= |loc_h_j| + _MAX_NORMAL *
    # sum|chol_h row j| for Gaussian draws (_MAX_NORMAL: see above). Take the
    # one-draw shortcut only if the payoff cannot overflow on those bounds, and
    # otherwise step through the periods.
    with np.errstate(over="ignore", invalid="ignore"):
        loc_h, chol_h = horizon * loc, math.sqrt(horizon) * chol
        terms = np.abs(loc_h) + _MAX_NORMAL * np.abs(chol_h).sum(axis=1)
        p = spec.linear
        if p is not None:
            # Linear: the closed-form scale; the bound is on the summed terms.
            finite("the loss scale", horizon * p.m, math.sqrt(horizon) * p.s)
            bound = np.abs(p.weights) @ terms
        else:
            # Quadratic: |delta . R + R' gamma R / 2| <= |delta| . t + t' |gamma| t / 2.
            q = spec.payload
            bound = np.abs(q["delta"]) @ terms + 0.5 * terms @ np.abs(q["gamma"]) @ terms
            finite("the loss scale", bound)
    if gaussian_shortcut and math.isfinite(bound):
        # A sum of h i.i.d. N(mean, cov) periods is N(h mean, h cov): one draw.
        loc, chol, steps = loc_h, chol_h, 1
    return _core.simulate_losses(
        spec.kind, spec.payload, loc, chol, spec.df, n, seed, threads, steps
    )
