# mcrisk

[![PyPI](https://img.shields.io/pypi/v/mcrisk.svg)](https://pypi.org/project/mcrisk/)
[![CI](https://github.com/JacopoGhirri/mcrisk/actions/workflows/ci.yml/badge.svg)](https://github.com/JacopoGhirri/mcrisk/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](https://github.com/JacopoGhirri/mcrisk/blob/main/LICENSE)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)

**Fast Monte Carlo Value-at-Risk and Expected Shortfall, powered by Rust.**

mcrisk simulates portfolio losses and estimates VaR and Expected Shortfall with
confidence intervals. Risk-factor returns can be Gaussian, Student-t, or taken
from a history of returns by historical simulation or bootstrap. The portfolio
can be linear, a delta-gamma expansion, a book of Black-Scholes options, terminal
payoffs or your own vectorized Python function. The engine is written in Rust and
runs on all cores. For a linear portfolio under Gaussian or Student-t returns,
one-period estimates can be checked against their closed-form value.

- **Fast**: 2.5× faster than vectorized NumPy on one thread for a linear
  portfolio, 8.9× on eight ([benchmarks](#benchmarks)).
- **Reproducible**: a given seed gives identical results whatever the thread count.
- **Validated**: tests cover the closed forms, interval coverage and agreement
  with independent NumPy and Numba reference implementations.

> **Status:** early release (0.x). The API was reworked in 0.2 toward a stable
> 1.0 (see [Stability](#stability)); the
> [changelog](https://github.com/JacopoGhirri/mcrisk/blob/main/CHANGELOG.md)
> shows how to migrate from 0.1.

**Documentation: <https://jacopoghirri.github.io/mcrisk/>**

## Installation

```sh
pip install mcrisk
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
import mcrisk as mr
from mcrisk import models, portfolios

model = models.StudentT(  # or models.Normal(mean, cov) for Gaussian returns
    loc=[0.01, 0.02, -0.005],  # expected returns
    shape=np.diag([0.04, 0.01, 0.09]),  # dispersion matrix
    df=5,
)
book = portfolios.Linear(weights=[1.0, -0.5, 2.0])  # positions

losses = mr.simulate_losses(model, book, 1_000_000, seed=42)
var, es = mr.var_es(losses, 0.99)  # 95% confidence intervals by default

print(var.value, var.ci)  # VaR and its confidence interval
print(es.value, es.ci)  # Expected Shortfall and its interval
print(mr.exact_var(model, book, 0.99), mr.exact_es(model, book, 0.99))  # closed form

weekly = mr.simulate_losses(model, book, 1_000_000, seed=42, horizon=5)  # 5-day losses
print(mr.var(weekly, 0.99).value)
```

Non-linear portfolios use the same calls. Here, a book of one call and one put
(on risk factors 0 and 1), revalued with Black-Scholes after 10 days:

```python
options = portfolios.BlackScholes(
    spot=[100.0, 50.0],
    strike=[105.0, 48.0],
    vol=[0.25, 0.30],
    rate=0.02,
    expiry=0.5,  # years to maturity
    kind=["call", "put"],
    quantity=[10, -20],  # negative is short
)  # log returns by default; one period is 1/252 year
daily = models.Normal(mean=[0.0, 0.0], cov=np.diag([0.015**2, 0.02**2]))

losses = mr.simulate_losses(daily, options, 1_000_000, seed=42, horizon=10)
print(mr.var(losses, 0.99).value)  # no closed form: Monte Carlo only
```

A model can also be a history of returns, replayed as it is or resampled:

```python
history = np.random.default_rng(0).standard_t(4, size=(2500, 3)) * 0.01  # your daily returns

losses = mr.simulate_losses(models.Historical(history), book)  # one loss per row, no n
print(mr.var(losses, 0.95).value)

resampled = models.Bootstrap(history, block=5)  # blocks of 5 consecutive days
losses = mr.simulate_losses(resampled, book, 1_000_000, seed=42, horizon=10)
print(mr.var(losses, 0.99).value)
```

## Model and portfolio

A **model** is the joint distribution of the `d` risk-factor returns `R` over
one period (e.g. a day). A **portfolio** maps `R` to a loss. Losses are minus
the P&L, so positive values are losses. The two are passed separately, so either
can change without touching the other.

With a `horizon` of `h` periods, each scenario is a path of `h` periods and the
portfolio is applied to their accumulated return `R₁ + … + R_h`. For a linear
portfolio this is the same as summing the per-period losses; non-linear payoffs
are evaluated once, on the accumulated return. Positions are held fixed. The
periods are independent for `Normal` and `StudentT`; `Historical` and `Bootstrap`
use consecutive rows of their history (see [Horizons](#horizons)).

## API

**`mcrisk.models`**

| | |
|---|---|
| `Normal(mean, cov)` | Multivariate Gaussian returns, `R ~ N(mean, cov)`. |
| `StudentT(loc, shape, df)` | Multivariate Student-t returns, as in `scipy.stats.multivariate_t`; finite `df > 1`. |
| `Historical(returns)` | Historical simulation: each row of the `(T, d)` array `returns`, oldest first, is one scenario. Nothing is random. |
| `Bootstrap(returns, *, block=1)` | Circular block bootstrap: scenarios made of blocks of `block` consecutive rows of `returns`, drawn at random. `block=1` draws single rows independently. |
| `Model` | Base class of the models, for `isinstance` checks and type hints. |

**`mcrisk.portfolios`**

| | |
|---|---|
| `Linear(weights)` | Linear portfolio: loss `−weights · R`. |
| `Quadratic(delta, gamma)` | Delta-gamma portfolio: P&L `δ·R + ½ RᵀΓR`, loss minus that; `gamma` symmetric `(d, d)`. Simulation only. |
| `BlackScholes(spot, strike, vol, rate, expiry, kind, quantity, factor=None, *, returns="log", period=1/252, dim=None)` | Book of European calls/puts revalued with Black-Scholes at the horizon (theta included). Simulation only. |
| `Payoffs(strike, kind, quantity, premium=0, factor=None, *, dim=None)` | Terminal call/put payoffs `q·(max(±(R−K), 0) − premium)` on the accumulated return, no pricing model. Simulation only. |
| `Custom(fn, dim)` | Your own vectorized `fn(R)`: `(m, d)` accumulated returns to `(m,)` P&L, loss minus that. Simulation only; runs in Python. |
| `Portfolio` | Base class of the portfolios, for `isinstance` checks and type hints. |

**`mcrisk`**

| | |
|---|---|
| `simulate_losses(model, portfolio, n=None, *, seed=None, threads=None, horizon=1)` | `n` simulated losses as a float64 array, over `horizon` periods. `n` is required, except for `Historical`: its `T` rows give `T − horizon + 1` losses, so omit `n` or pass that number. `seed=None` draws fresh randomness; an integer in `[0, 2**64)` reproduces results. `threads=None` uses all cores. |
| `var(losses, alpha, *, ci_level=0.95)` | VaR estimate at level `alpha`, as an `Estimate`. |
| `es(losses, alpha, *, ci_level=0.95)` | Expected Shortfall estimate, as an `Estimate`. |
| `var_es(losses, alpha, *, ci_level=0.95)` | `(var, es)` from a single selection pass. |
| `TailRiskWarning` | `UserWarning` raised by `simulate_losses` when a `StudentT` model gives losses whose Expected Shortfall is infinite or has infinite variance (e.g. a net short call on log returns); VaR is not affected. See [Non-linear portfolios](https://jacopoghirri.github.io/mcrisk/methodology/non-linear/). |
| `Estimate` | Frozen record with `value`, `ci` (low, high), `alpha`, `ci_level` and `n`. `float(estimate)` gives `value`. |
| `exact_var(model, portfolio, alpha, *, horizon=1)` | Closed-form VaR, as a float. |
| `exact_es(model, portfolio, alpha, *, horizon=1)` | Closed-form Expected Shortfall, as a float. |
| `sqrt_time(risk, horizon)` | Square-root-of-time scaling of a one-period VaR or ES (a float or an `Estimate`): `√horizon · risk`. An approximation; see [Horizons](#horizons). |

Closed forms exist only for some pairs of model and portfolio: a `Normal` or
`StudentT` model with a `Linear` portfolio, and for `horizon > 1` only the
`Normal` model. `exact_var` and `exact_es` raise `NotImplementedError` for any
other case, in particular for every non-linear portfolio and for the `Historical`
and `Bootstrap` models. Simulation (`simulate_losses`, then `var` or `es`) is the
general path; the closed forms are reference values for checking it.

Inputs are checked before any work starts. NaN or infinite values, non-real
arrays (complex, bool, strings), non-integer counts and seeds, out-of-range
parameters and mismatched dimensions raise `TypeError` or `ValueError` naming
the argument, rather than yielding NaN results. Models and portfolios are
immutable and store read-only copies of their arrays.

## Stability

The public API is the names in `mcrisk.__all__` and in the `__all__` of
`mcrisk.models` and `mcrisk.portfolios`. Modules and names starting with an
underscore are private and may change in any release. Arguments after the first
ones are keyword-only. Versions follow [semantic versioning](https://semver.org/).
The current API is intended to carry into 1.0 unchanged: new features (models,
portfolios, risk measures, keyword arguments with defaults) are added without
changing existing names or signatures.

## Methodology

**Parametric models.** Risk-factor returns are `R = μ + s·Az` with `z ~ N(0, I)`
and `AAᵀ = Σ` (Cholesky factor). For `Normal(mean, cov)`, `μ = mean`, `Σ = cov`
and `s = 1`. For `StudentT(loc, shape, df)`, `μ = loc`, `Σ = shape` and
`s = √(ν/W)` with `ν = df` and `W ~ χ²(ν)`, so the covariance is `ν/(ν−2)·Σ`, as in
`scipy.stats.multivariate_t`. Each scenario simulates the full vector of
returns, which the portfolio then maps to a loss. A `Linear(weights)` portfolio
has loss `L = −wᵀR` with `w = weights`.

**Historical simulation.** `Historical(returns)` applies the portfolio to each of
the `T` rows, in time order. With `horizon=h` the scenarios are the `T − h + 1`
overlapping windows of `h` consecutive rows, each with its accumulated return.
There is no Monte Carlo error, and no scenario outside the data: a one-period
loss is never worse than the worst in the history. The number of losses is that
of the history, so at α = 0.99 `var` and `es` warn below 10,000 of them. Their
intervals treat the losses as independent draws. Overlapping windows are not
independent, which usually makes the intervals too narrow, severely so for a long
horizon; `simulate_losses` issues a `RuntimeWarning` for `h > 1`.

**Bootstrap.** `Bootstrap(returns, block=b)` builds a scenario from blocks of `b`
consecutive rows. Each block starts at a uniformly drawn row, continues from the
last row to the first if needed, and the last block is cut to fit the horizon.
Rows are kept whole, which preserves the dependence between risk factors. Serial
dependence, such as volatility clustering, survives only within a block, and not
at all with `b = 1`. For a given seed, all blocks of at least `h` rows give the
same losses. The intervals of `var` and `es` cover the Monte Carlo error only, not
the uncertainty that comes from a short history, which no number of scenarios
reduces.

For both models, the rows must be equally spaced in time, one per model period,
and follow the return convention of the portfolio (log returns for the default
`BlackScholes`). Numerical examples are in
[Historical and bootstrap](https://jacopoghirri.github.io/mcrisk/methodology/historical-bootstrap/).

**Non-linear portfolios.** All of them map the horizon-accumulated return `R`
to a P&L and have loss equal to minus that. Each is simulation only, so
`exact_var` and `exact_es` raise `NotImplementedError`.

- `Quadratic(delta, gamma)`: P&L `δᵀR + ½ RᵀΓR`, a second-order expansion costing
  `O(d²)` per scenario.
- `BlackScholes`: position `i` holds `quantity[i]` European options on risk
  factor `factor[i]` (by default position `i` is on factor `i`; with `factor`,
  several positions can share a factor and `dim`, the number of risk factors of
  the model, is required). The loss is `−Σ qᵢ (V_h,i − V_0,i)`, with `V_0` the
  Black-Scholes price now and `V_h` the price at the horizon: a full
  revaluation, not a Taylor expansion. A position with no time left is worth its
  intrinsic value. Volatility and rate are constants (no volatility or rate
  risk). `period` is the year fraction of one model period (default `1/252`),
  and `max(expiry − h·period, 0)` years remain at the horizon, so theta is
  included.
- `Payoffs`: no pricing model; pays `q·(max(±(R − K), 0) − premium)` on the
  accumulated return, with the same `factor`/`dim` rule.
- `Custom(fn, dim)`: `fn(R)` takes an `(m, d)` float64 array of accumulated
  returns and returns the `(m,)` P&L. The Rust engine simulates the returns in
  blocks of up to about 2^16 scenarios and `fn` is called on each block, so
  results are the same for any block size and thread count, and reproducible for
  a seed if `fn` is deterministic. Outputs are checked (shape, real, finite).
  `fn` runs in Python and holds the GIL, so the speed is that of `fn`: vectorize
  it with NumPy rather than looping over rows.

**Return conventions.** For `BlackScholes`, `returns` sets how the accumulated
return `R` moves the spot: `S₀·exp(R)` for `"log"` (the default, exact
since log returns add over periods), `S₀·(1 + R)` for `"simple"` and
`S₀ + R` for `"absolute"`, the last two floored at 0. With `"simple"`,
summing the periods is an approximation; with `"absolute"` it is exact for price
changes, up to the floor. `Quadratic`, `Payoffs` and `Custom` take `R` as given.
Inputs so large that losses are likely to overflow are rejected with `ValueError`
([details](https://jacopoghirri.github.io/mcrisk/api/simulation/#overflow)). The assumptions
and a comparison of delta-gamma with full revaluation are in
[Non-linear portfolios](https://jacopoghirri.github.io/mcrisk/methodology/non-linear/).

**Closed form.** `L = m + s·X` with `m = −wᵀμ`, `s = √(wᵀΣw)`, and `X` standard
normal or standard Student-t with `ν` degrees of freedom:

| | VaR | ES |
|---|---|---|
| Gaussian | `m + s·Φ⁻¹(α)` | `m + s·φ(Φ⁻¹(α)) / (1−α)` |
| Student-t | `m + s·q`, with `q = t⁻¹_ν(α)` | `m + s·f_ν(q)·(ν + q²) / ((ν−1)(1−α))` |

**Estimators and confidence intervals.**

- **VaR** is the empirical quantile `L₍⌈nα⌉₎`. Its interval comes from order
  statistics and holds for independent losses of any distribution: the number of
  losses below the true VaR is `Binomial(n, α)` (normal approximation).
- **ES** is `VaR + mean(max(L − VaR, 0)) / (1−α)` (Rockafellar–Uryasev). Its
  interval is a normal approximation to that mean; an error in the VaR estimate
  barely affects ES. This needs a finite tail variance (Student-t: `ν > 2`).

Both intervals are asymptotic: keep `n(1−α)` in the hundreds or more. The
estimators warn below 100 and raise when no loss lies beyond the VaR. Both
estimates take O(n) time (selection rather than a full sort).

<a id="horizons"></a>

**Horizons.** With `horizon=h`, each scenario is a path of `h` periods and the
portfolio is applied to the accumulated return `R₁ + … + R_h`. For a `Linear`
portfolio the loss is `L = −wᵀ(R₁ + … + R_h)`, the sum of the per-period
losses. This assumes that `R` is additive (price changes, or returns on a fixed
notional) and that positions stay fixed: nothing compounds and nothing is
rebalanced. Non-linear payoffs are applied once to the accumulated return, never
summed per period.

`Historical` takes the path from a window of its history and `Bootstrap` from
random blocks, as described above. For `Normal` and `StudentT` the periods are
i.i.d. For a `Normal` model the accumulated return is `N(hμ, hΣ)`, so mcrisk
draws it in one step, and a linear loss is `L ~ N(h·m, h·s²)`, which is exact.
For a `StudentT` model, each period has its own `W`, and the sum of the periods
is **not** Student-t for `h > 1`: its tails stay as heavy as one period's while
its body moves toward the Gaussian. So `exact_var` and `exact_es` raise
`NotImplementedError` and Monte Carlo gives the answer. At `ν = 5` and α = 0.99,
square-root-of-time scaling overstates the true VaR by 7% at `h = 5` and 10% at
`h = 22`. `sqrt_time` is exact only for zero-mean i.i.d. Gaussian P&L; a mean
grows like `h`, not `√h`, and it does not apply to non-linear portfolios. The
proof and its numerical checks are in
[Multi-period losses](https://jacopoghirri.github.io/mcrisk/methodology/multi-period/).

**Random numbers.** The engine gives each chunk of 16,384 scenarios its own
ChaCha8 stream, so results do not depend on the thread count. `Bootstrap` draws
one start row per block from these streams; `Historical` uses no random numbers,
so `seed` has no effect on it. With `seed=None`, the seed is drawn from
`numpy.random.SeedSequence()`.

## Benchmarks

5,000,000 scenarios, 10 assets, α = 0.99, on an AMD Ryzen 5 7520U
(4 cores / 8 threads, 15 W laptop), Linux. Times are medians over 500
interleaved rounds:

| Implementation | Threads | Gaussian simulation | Student-t simulation | VaR + ES estimate |
|---|---:|---:|---:|---:|
| **Rust** | 1 | **482 ms** | **592 ms** | **67 ms** |
| Numba | 1 | 653 ms | 819 ms | 167 ms |
| NumPy | 1* | 1207 ms | 1462 ms | 116 ms |
| **Rust** | 8 | **136 ms** | **157 ms** | **69 ms** |
| Numba | 8 | 160 ms | 196 ms | 162 ms |

\* NumPy's random generator is single-threaded; its matrix products may use
multithreaded BLAS.

Rust is mcrisk itself. The NumPy and Numba rows are reference implementations
of the same algorithms, in
[`benchmarks/reference/`](https://github.com/JacopoGhirri/mcrisk/tree/main/benchmarks/reference);
they are not part of the package. The full results, with interquartile ranges
and accuracy checks against the closed form, are in
[`benchmarks/RESULTS.md`](https://github.com/JacopoGhirri/mcrisk/blob/main/benchmarks/RESULTS.md).
To reproduce them (needs `numba`):

```sh
python benchmarks/bench.py --n 5000000 --repeat 500
```

Non-linear portfolios, same machine and sizes (Gaussian returns, 30 rounds;
10 random delta-gamma factors, and 10 Black-Scholes options on 10 factors):

| Portfolio | Implementation | Threads | Simulation |
|---|---|---:|---:|
| Quadratic | **Rust** | 1 | **711 ms** |
| Quadratic | Numba | 1 | 1036 ms |
| Quadratic | NumPy | 1* | 2591 ms |
| Quadratic | **Rust** | 8 | **225 ms** |
| Quadratic | Numba | 8 | 297 ms |
| BlackScholes | **Rust** | 1 | **4758 ms** |
| BlackScholes | Numba | 1 | 7227 ms |
| BlackScholes | NumPy | 1* | 12647 ms |
| BlackScholes | **Rust** | 8 | **972 ms** |
| BlackScholes | Numba | 8 | 1762 ms |

Rust is 3.6× (Quadratic) and 2.7× (BlackScholes) faster than NumPy on one
thread; see [`benchmarks/RESULTS.md`](https://github.com/JacopoGhirri/mcrisk/blob/main/benchmarks/RESULTS.md)
for Student-t and the VaR and ES estimation times. A `Custom` portfolio runs at
the speed of your Python function. To reproduce these results:

```sh
python benchmarks/bench.py --portfolio quadratic --n 5000000 --repeat 30
python benchmarks/bench.py --portfolio black_scholes --n 5000000 --repeat 30
```

## Limitations

- Positions are fixed over the horizon (no rebalancing).
- Gaussian and Student-t periods are i.i.d.: no volatility clustering.
- `Historical` and `Bootstrap` do not weight the rows by age or rescale them to
  current volatility.
- Options are European, with constant volatility and rate: no volatility or rate
  risk, no early exercise. Delta-gamma is a local expansion and degrades for
  large moves.
- Portfolios can be user-defined only through `Custom` (a Python callable,
  simulation only, at the speed of the callable); subclassing `Model` or
  `Portfolio` is not supported.
- Confidence intervals are asymptotic and assume independent losses (see above).
- Losses are held in memory: 8 bytes per scenario.

## Contributing

Development setup, tests, design notes and the release process are described in
[CONTRIBUTING.md](https://github.com/JacopoGhirri/mcrisk/blob/main/CONTRIBUTING.md).
Changes are listed in the [changelog](https://github.com/JacopoGhirri/mcrisk/blob/main/CHANGELOG.md).

## License

[MIT](https://github.com/JacopoGhirri/mcrisk/blob/main/LICENSE)
