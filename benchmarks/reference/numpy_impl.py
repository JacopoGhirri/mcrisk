"""Vectorized NumPy reference implementation: the baseline for benchmarks."""

import numpy as np


def simulate_losses(weights, mu, chol, df, n, seed, threads=None, horizon=1):
    """``threads`` is ignored: NumPy's generator is single-threaded (BLAS may not be).

    Over ``horizon`` periods, the losses of independent periods are summed.
    """
    rng = np.random.default_rng(seed)
    losses = np.zeros(n)
    for _ in range(horizon):
        returns = rng.standard_normal((n, mu.size)) @ chol.T
        if df is not None:
            returns *= np.sqrt(df / rng.chisquare(df, n))[:, None]
        returns += mu
        losses -= returns @ weights
    return losses


def tail_stats(losses, k_lo, k, k_hi):
    q_lo, q, q_hi = np.partition(losses, [k_lo, k, k_hi])[[k_lo, k, k_hi]]
    excess = np.maximum(losses - q, 0.0)
    return float(q_lo), float(q), float(q_hi), float(excess.mean()), float(excess.var(ddof=1))
