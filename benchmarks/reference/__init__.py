"""Reference implementations of the Rust core in NumPy and Numba, for benchmarks.

Each module exposes the same two functions as ``mcrisk._core``:

- ``simulate_losses(weights, mu, chol, df, n, seed, threads) -> ndarray``
- ``tail_stats(losses, k_lo, k, k_hi) -> (q_lo, q, q_hi, excess_mean, excess_var)``

They are not part of the mcrisk package.
"""
