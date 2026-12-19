"""Vectorized NumPy reference implementation: the baseline for benchmarks."""

import numpy as np


def simulate_losses(weights, mu, chol, df, n, seed, threads=None):
    """``threads`` is ignored: NumPy's generator is single-threaded (BLAS may not be)."""
    rng = np.random.default_rng(seed)
    returns = rng.standard_normal((n, mu.size)) @ chol.T
    if df is not None:
        returns *= np.sqrt(df / rng.chisquare(df, n))[:, None]
    returns += mu
    return -(returns @ weights)


def tail_stats(losses, k_lo, k, k_hi):
    q_lo, q, q_hi = np.partition(losses, [k_lo, k, k_hi])[[k_lo, k, k_hi]]
    excess = np.maximum(losses - q, 0.0)
    return float(q_lo), float(q), float(q_hi), float(excess.mean()), float(excess.var(ddof=1))
