"""Numba reference implementation: the same per-scenario loop as the Rust core, JIT-compiled.

Random numbers come from NumPy ``Generator`` objects used inside ``@njit``
(PCG64 + ziggurat, the same algorithms as NumPy), one independent generator
per block, spawned from ``SeedSequence(seed)``. Generators are not thread-safe,
so each block owns one; results do not depend on the thread count.
"""

import numba as nb
import numpy as np
from numba.typed import List

CHUNK = 1 << 16  # scenarios per generator


@nb.njit(parallel=True, cache=True)
def _simulate(weights, mu, chol, df, n, horizon, rngs):
    d = mu.size
    losses = np.empty(n)
    for c in nb.prange(len(rngs)):
        rng = rngs[np.int64(c)]  # prange indices are unsigned; typed List wants int64
        z = np.empty(d)
        for i in range(c * CHUNK, min((c + 1) * CHUNK, n)):
            pnl = 0.0
            for _ in range(horizon):
                for k in range(d):
                    z[k] = rng.standard_normal()
                s = np.sqrt(df / rng.chisquare(df)) if df > 0 else 1.0
                for j in range(d):
                    lz = 0.0
                    for k in range(j + 1):
                        lz += chol[j, k] * z[k]
                    pnl += weights[j] * (mu[j] + s * lz)
            losses[i] = -pnl
    return losses


@nb.njit(cache=True)
def _tail_stats(losses, k_lo, k, k_hi):
    ranks = np.array([k_lo, k, k_hi])
    q_lo, q, q_hi = np.partition(losses, ranks)[ranks]
    excess = np.maximum(losses - q, 0.0)
    mean = excess.mean()
    var = ((excess - mean) ** 2).sum() / (losses.size - 1)
    return q_lo, q, q_hi, mean, var


def simulate_losses(weights, mu, chol, df, n, seed, threads=None, horizon=1):
    blocks = np.random.SeedSequence(seed).spawn(-(-n // CHUNK))
    rngs = List([np.random.default_rng(block) for block in blocks])
    # Numba cannot exceed the thread count it started with (one per core by
    # default); capping is safe because results do not depend on threads.
    max_threads = nb.config.NUMBA_NUM_THREADS
    previous = nb.get_num_threads()
    nb.set_num_threads(min(threads or max_threads, max_threads))
    try:
        df = 0.0 if df is None else float(df)
        return _simulate(weights, mu, chol, df, n, horizon, rngs)
    finally:
        nb.set_num_threads(previous)


def tail_stats(losses, k_lo, k, k_hi):
    return tuple(float(x) for x in _tail_stats(losses, k_lo, k, k_hi))
