"""Numba reference implementation: the same per-scenario loop as the Rust core, JIT-compiled.

Random numbers come from NumPy ``Generator`` objects used inside ``@njit``
(PCG64 + ziggurat, the same algorithms as NumPy), one independent generator
per block, spawned from ``SeedSequence(seed)``. Generators are not thread-safe,
so each block owns one; results do not depend on the thread count.
"""

import math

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
def _accumulate(rng, z, mu, chol, df, horizon, total):
    """Sum ``horizon`` independent periods of returns into ``total``."""
    d = mu.size
    total[:] = 0.0
    for _ in range(horizon):
        for k in range(d):
            z[k] = rng.standard_normal()
        s = np.sqrt(df / rng.chisquare(df)) if df > 0 else 1.0
        for j in range(d):
            lz = 0.0
            for k in range(j + 1):
                lz += chol[j, k] * z[k]
            total[j] += mu[j] + s * lz


@nb.njit(parallel=True, cache=True)
def _simulate_quadratic(delta, gamma, mu, chol, df, n, horizon, rngs):
    d = mu.size
    losses = np.empty(n)
    for c in nb.prange(len(rngs)):
        rng = rngs[np.int64(c)]
        z = np.empty(d)
        total = np.empty(d)
        for i in range(c * CHUNK, min((c + 1) * CHUNK, n)):
            _accumulate(rng, z, mu, chol, df, horizon, total)
            pnl = 0.0
            for j in range(d):
                row = 0.0
                for k in range(d):
                    row += gamma[j, k] * total[k]
                pnl += total[j] * (delta[j] + 0.5 * row)
            losses[i] = -pnl
    return losses


@nb.njit(cache=True)
def _price(sign, spot, strike, vol, rate, tau):
    """Black-Scholes price (``sign`` 1 call, -1 put); intrinsic value when ``tau <= 0``."""
    if tau <= 0.0:
        return max(sign * (spot - strike), 0.0)
    sd = vol * math.sqrt(tau)
    d1 = (math.log(spot / strike) + (rate + 0.5 * vol * vol) * tau) / sd
    d2 = d1 - sd
    n1 = 0.5 * math.erfc(-sign * d1 / math.sqrt(2.0))
    n2 = 0.5 * math.erfc(-sign * d2 / math.sqrt(2.0))
    return sign * (spot * n1 - strike * math.exp(-rate * tau) * n2)


@nb.njit(parallel=True, cache=True)
def _simulate_black_scholes(
    sign, spot, strike, vol, rate, expiry, quantity, factor, tau_h, mu, chol, df, n, horizon, rngs
):
    d = mu.size
    v0 = np.empty(spot.size)
    for p in range(spot.size):
        v0[p] = _price(sign[p], spot[p], strike[p], vol[p], rate[p], expiry[p])
    losses = np.empty(n)
    for c in nb.prange(len(rngs)):
        rng = rngs[np.int64(c)]
        z = np.empty(d)
        total = np.empty(d)
        for i in range(c * CHUNK, min((c + 1) * CHUNK, n)):
            _accumulate(rng, z, mu, chol, df, horizon, total)
            pnl = 0.0
            for p in range(spot.size):
                s = spot[p] * math.exp(total[factor[p]])  # log returns
                pnl += quantity[p] * (_price(sign[p], s, strike[p], vol[p], rate[p], tau_h) - v0[p])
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


def _with_threads(threads, run):
    max_threads = nb.config.NUMBA_NUM_THREADS
    previous = nb.get_num_threads()
    nb.set_num_threads(min(threads or max_threads, max_threads))
    try:
        return run()
    finally:
        nb.set_num_threads(previous)


def simulate_quadratic_losses(delta, gamma, mu, chol, df, n, seed, threads=None, horizon=1):
    blocks = np.random.SeedSequence(seed).spawn(-(-n // CHUNK))
    rngs = List([np.random.default_rng(block) for block in blocks])
    df = 0.0 if df is None else float(df)
    return _with_threads(
        threads, lambda: _simulate_quadratic(delta, gamma, mu, chol, df, n, horizon, rngs)
    )


def simulate_black_scholes_losses(book, mu, chol, df, n, seed, threads=None, horizon=1):
    """Log-return books only (what the benchmark uses)."""
    assert book.returns == "log"
    blocks = np.random.SeedSequence(seed).spawn(-(-n // CHUNK))
    rngs = List([np.random.default_rng(block) for block in blocks])
    df = 0.0 if df is None else float(df)
    sign = np.array([1.0 if k == "call" else -1.0 for k in book.kind])
    tau_h = max(float(book.expiry.min()) - horizon * book.period, 0.0)
    assert (book.expiry == book.expiry[0]).all()  # one expiry, as in the benchmark
    factor = np.asarray(book.factor, dtype=np.int64)
    return _with_threads(
        threads,
        lambda: _simulate_black_scholes(
            sign,
            book.spot,
            book.strike,
            book.vol,
            book.rate,
            book.expiry,
            book.quantity,
            factor,
            tau_h,
            mu,
            chol,
            df,
            n,
            horizon,
            rngs,
        ),
    )


def tail_stats(losses, k_lo, k, k_hi):
    return tuple(float(x) for x in _tail_stats(losses, k_lo, k, k_hi))
