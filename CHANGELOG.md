# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/).

## [Unreleased]

### Changed

- Invalid arguments are rejected up front, with a message naming the argument
  and the value received. Wrong kinds of argument now raise `TypeError` rather
  than `ValueError` or a backend-specific error: non-integer `n`, `seed` or
  `threads` (including `True` and integral floats such as `1e6`), arrays of
  complex, bool or string values, and non-real `alpha`, `level` or `df`.
- `var_es` raises `ValueError` when no loss lies beyond the VaR
  (`n * (1 - alpha) < 1`), and issues a `RuntimeWarning` when
  `n * (1 - alpha) < 100`, below which the confidence intervals are unreliable.
- `Portfolio` stores read-only float64 copies of its arrays, a symmetrized
  `sigma` and a float `df`.
- The symmetry check on `sigma` is relative to its largest entry (tolerance
  1e-8). It is stricter than before, and no longer accepts any matrix with small
  entries.
- Selecting the `"numba"` backend without numba installed raises an
  `ImportError` that names the `mcrisk[numba]` extra.

### Fixed

- NaN or infinite values in `weights`, `mu`, `sigma` or `losses` raise
  `ValueError` instead of producing NaN results. NaN losses previously gave
  different estimates on different backends.
- `Portfolio` rejects `df=inf`, which made the closed-form ES NaN, an empty
  portfolio, and inputs whose loss scale overflows.
- `Portfolio.exact_var_es` checks that `alpha` is in (0, 1); it returned inf or
  NaN otherwise.
- Changing an input array after creating a `Portfolio` no longer changes the
  portfolio.
- The VaR rank was one too high when `n * alpha` rounded just above an integer
  in floating point (for example `10000 * 0.56`).
- `var_es` raises `ValueError` instead of returning an infinite ES or interval
  when the losses are large enough to overflow.

## [0.1.0] - 2026-12-16

First release.

### Added

- `Portfolio`: linear portfolio with multivariate Gaussian or Student-t returns,
  with closed-form VaR and ES (`exact_var_es`).
- `simulate_losses`: parallel Monte Carlo simulation in Rust, reproducible for
  any thread count.
- `var_es`: VaR and ES estimates with asymptotic confidence intervals, computed
  in O(n).
- NumPy and Numba backends with the same API, for benchmarking.
- Benchmark script and results comparing the Rust, NumPy and Numba backends.
