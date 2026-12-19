"""Monte Carlo simulation of portfolio losses, run by the Rust core."""

import numpy as np

from mcrisk import _core
from mcrisk._dispatch import check_pair, elliptical_linear
from mcrisk._validation import integer
from mcrisk.models import Model
from mcrisk.portfolios import Portfolio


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
) -> np.ndarray:
    """Simulate ``n`` losses of ``portfolio`` under ``model``.

    Returns a float64 array of shape ``(n,)``; positive values are losses.

    Args:
        model: Distribution of the risk-factor returns.
        portfolio: Maps returns to a loss; same dimension as ``model``.
        n: Number of scenarios.
        seed: An integer in ``[0, 2**64)`` for reproducible results, or ``None``
            for fresh randomness on every call. A given seed gives identical
            results whatever the thread count.
        threads: Worker threads; ``None`` uses all cores.

    Raises:
        TypeError: ``model`` or ``portfolio`` is not an mcrisk model or
            portfolio, or ``n``, ``seed`` or ``threads`` is not an integer.
        ValueError: the dimensions differ; ``n < 1``; ``seed`` is out of range;
            ``threads < 1``; or the loss scale overflows.
        NotImplementedError: the pair of model and portfolio is not supported.
    """
    check_pair(model, portfolio)
    n = integer("n", n, low=1)
    seed = _resolve_seed(seed)
    if threads is not None:
        threads = integer("threads", threads, low=1)
    p = elliptical_linear(model, portfolio, "simulate_losses")
    return _core.simulate_losses(p.weights, p.loc, p.chol, p.df, n, seed, threads)
