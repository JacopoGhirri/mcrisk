# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/).

## [0.1.0] - Unreleased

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
