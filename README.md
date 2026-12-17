# mcrisk

[![PyPI](https://img.shields.io/pypi/v/mcrisk.svg)](https://pypi.org/project/mcrisk/)
[![CI](https://github.com/JacopoGhirri/mcrisk/actions/workflows/ci.yml/badge.svg)](https://github.com/JacopoGhirri/mcrisk/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](https://github.com/JacopoGhirri/mcrisk/blob/main/LICENSE)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)

**Fast Monte Carlo Value-at-Risk and Expected Shortfall, powered by Rust.**

mcrisk simulates portfolio losses under Gaussian or Student-t asset returns and
estimates VaR and Expected Shortfall with confidence intervals. The engine is
written in Rust and runs on all cores. Each estimate can be checked against its
closed-form value.

- **Fast**: 2.8× faster than vectorized NumPy on one thread, 11× on eight
  ([benchmarks](#benchmarks)).
- **Reproducible**: a given seed gives identical results whatever the thread count.
- **Validated**: tests cover the closed forms, interval coverage and agreement
  between backends.
- **Comparable**: NumPy and Numba backends share the same API, for benchmarking.

> **Status:** early release (0.x). The API may change between minor versions.

## Installation

```sh
pip install mcrisk
pip install "mcrisk[numba]"  # with the optional Numba backend
```

Prebuilt wheels cover Linux (x86_64, aarch64), macOS (Intel, Apple Silicon) and
Windows (x64), for CPython 3.11 and later. On other platforms pip builds mcrisk
from source, which needs a [Rust toolchain](https://rustup.rs) (1.85+). The
same applies to the development version:

```sh
pip install "mcrisk @ git+https://github.com/JacopoGhirri/mcrisk"
```

## Quickstart

```python
import numpy as np
import mcrisk

portfolio = mcrisk.Portfolio(
    weights=[1.0, -0.5, 2.0],  # positions
    mu=[0.01, 0.02, -0.005],  # expected returns
    sigma=np.diag([0.04, 0.01, 0.09]),  # dispersion matrix
    df=5,  # Student-t; omit for Gaussian returns
)

losses = mcrisk.simulate_losses(portfolio, 1_000_000, seed=42)
estimate = mcrisk.var_es(losses, alpha=0.99, level=0.95)

print(estimate.var, estimate.var_ci)  # VaR and its 95% confidence interval
print(estimate.es, estimate.es_ci)  # Expected Shortfall and its interval
print(portfolio.exact_var_es(0.99))  # closed-form (VaR, ES), for comparison
```

## API

| | |
|---|---|
| `Portfolio(weights, mu, sigma, df=None)` | Linear portfolio; Gaussian returns, or Student-t when `df` is given. |
| `Portfolio.exact_var_es(alpha)` | Closed-form `(VaR, ES)` at confidence level `alpha`. |
| `simulate_losses(portfolio, n, *, seed=0, threads=None, backend="rust")` | `n` simulated losses as a NumPy array; `threads=None` uses all cores. |
| `var_es(losses, alpha=0.99, level=0.95, *, backend="rust")` | `RiskEstimate` with `var`, `var_ci`, `es` and `es_ci`. |

`backend` is `"rust"` (default), `"numpy"` or `"numba"`. The `"numba"` backend
needs the `numba` extra.

Inputs are checked before any work starts. NaN or infinite values, non-real
arrays (complex, bool, strings), non-integer counts and seeds, and out-of-range
parameters raise `TypeError` or `ValueError` naming the argument, rather than
yielding NaN results. `Portfolio` stores read-only copies of its arrays.

## Methodology

**Model.** Asset returns are `R = μ + s·Az` with `z ~ N(0, I)` and `AAᵀ = Σ`
(Cholesky factor). For Gaussian returns `s = 1`. For multivariate Student-t
returns `s = √(ν/W)` with `W ~ χ²(ν)`, so `Σ` is the shape matrix
(covariance `ν/(ν−2)·Σ`), as in `scipy.stats.multivariate_t`. The portfolio
loss is `L = −wᵀR`. Each scenario simulates the full vector of asset returns,
so the engine carries over to non-linear portfolios.

**Closed form.** `L = m + s·X` with `m = −wᵀμ`, `s = √(wᵀΣw)`, and `X` standard
normal or standard Student-t with `ν` degrees of freedom:

| | VaR | ES |
|---|---|---|
| Gaussian | `m + s·Φ⁻¹(α)` | `m + s·φ(Φ⁻¹(α)) / (1−α)` |
| Student-t | `m + s·q`, with `q = t⁻¹_ν(α)` | `m + s·f_ν(q)·(ν + q²) / ((ν−1)(1−α))` |

**Estimators and confidence intervals.**

- **VaR** is the empirical quantile `L₍⌈nα⌉₎`. Its interval comes from order
  statistics and holds for any distribution: the number of losses below the true
  VaR is `Binomial(n, α)` (normal approximation).
- **ES** is `VaR + mean(max(L − VaR, 0)) / (1−α)` (Rockafellar–Uryasev). Its
  interval is a normal approximation to that mean; an error in the VaR estimate
  barely affects ES. This needs a finite tail variance (Student-t: `ν > 2`).

Both intervals are asymptotic: keep `n(1−α)` in the hundreds or more.
`var_es` warns below 100 and raises when no loss lies beyond the VaR. Both
estimates take O(n) time (selection rather than a full sort).

**Random numbers.** The Rust backend gives each block of 16,384 scenarios its
own ChaCha8 stream. The Numba backend gives each block a NumPy `Generator` spawned
from `SeedSequence`. Both give results that do not depend on the thread count.

## Benchmarks

5,000,000 scenarios, 10 assets, α = 0.99, on an AMD Ryzen 5 7520U
(4 cores / 8 threads, 15 W laptop), Linux. Times are medians over 500
interleaved rounds:

| Backend | Threads | Gaussian simulation | Student-t simulation | VaR + ES estimate |
|---|---:|---:|---:|---:|
| **Rust** | 1 | **415 ms** | **522 ms** | **61 ms** |
| Numba | 1 | 627 ms | 793 ms | 164 ms |
| NumPy | 1* | 1178 ms | 1421 ms | 109 ms |
| **Rust** | 8 | **107 ms** | **124 ms** | **63 ms** |
| Numba | 8 | 141 ms | 176 ms | 156 ms |

\* NumPy's random generator is single-threaded; its matrix products may use
multithreaded BLAS.

The full results, with interquartile ranges and accuracy checks against the
closed form, are in [`benchmarks/RESULTS.md`](https://github.com/JacopoGhirri/mcrisk/blob/main/benchmarks/RESULTS.md).
To reproduce them:

```sh
python benchmarks/bench.py --n 5000000 --repeat 500
```

## Limitations

- Linear portfolios only, with Gaussian or Student-t returns.
- Confidence intervals are asymptotic (see above).
- Losses are held in memory: 8 bytes per scenario.

## Contributing

Development setup, tests and the release process are described in
[CONTRIBUTING.md](https://github.com/JacopoGhirri/mcrisk/blob/main/CONTRIBUTING.md).
Changes are listed in the [changelog](https://github.com/JacopoGhirri/mcrisk/blob/main/CHANGELOG.md).

## License

[MIT](https://github.com/JacopoGhirri/mcrisk/blob/main/LICENSE)
