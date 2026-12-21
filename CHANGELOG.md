# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/).

## [1.0.0] - 2026-12-21

First stable release. From here on, a breaking change to the public API needs a new
major version. Code written for 0.3.0 works unchanged.

### Added

- Models based on a history of returns `(T, d)`, for `simulate_losses` with any
  portfolio. `exact_var` and `exact_es` raise `NotImplementedError` for them.
  - `models.Historical(returns)`: historical simulation. Each row is one
    scenario, in time order and without randomness; with `horizon=h`, each of the
    `T - h + 1` overlapping windows of `h` rows. `simulate_losses` then issues a
    `RuntimeWarning` for `h > 1`, because the losses are dependent and the
    confidence intervals of `var` and `es` do not account for it.
  - `models.Bootstrap(returns, *, block=1)`: circular block bootstrap, with
    blocks of fixed length. `block=1` draws rows independently.
- `n` is optional in `simulate_losses` for a `Historical` model, whose history
  sets the number of losses. The other models still require it.
- Documentation site: <https://jacopoghirri.github.io/mcrisk/>.

### Changed

- Internal: private `_core` functions raise on impossible sizes and misaligned
  arrays instead of aborting. Seeded output of the existing models is unchanged.

### Fixed

- `var`, `es` and `var_es` no longer warn that fewer than 100 losses are expected beyond
  the VaR when exactly 100 are, e.g. for 1000 losses at `alpha=0.9`: a rounding error.
- The default `factor` array of `BlackScholes` and `Payoffs` is read-only, like their
  other arrays. It could be modified in place when `factor` was omitted.

## [0.3.0] - 2026-12-19

### Added

- `TailRiskWarning`: `simulate_losses` warns when, under a `StudentT` model, the
  loss tail makes Expected Shortfall infinite (a net short call on log returns,
  tail index 0) or of infinite variance (tail index at most 2, e.g. a short-gamma
  `Quadratic` book with `df <= 4`). VaR is not affected. `Normal` models and
  `Custom` portfolios never warn.
- Non-linear portfolios, for `simulate_losses`. `exact_var` and `exact_es` raise
  `NotImplementedError` for all of them.
  - `portfolios.Quadratic(delta, gamma)`: a delta-gamma portfolio with P&L
    `delta . R + R' gamma R / 2`.
  - `portfolios.BlackScholes(spot, strike, vol, rate, expiry, kind, quantity,
    factor=None, *, returns="log", period=1/252, dim=None)`: a book of European
    calls and puts, fully revalued at the horizon (remaining expiry
    `expiry - horizon * period`, so theta is included; intrinsic value once
    expired), with `returns` in `"log"`, `"simple"` or `"absolute"`. The
    simulated spot is capped at `max(1e250, spot)`, so far-tail draws give
    finite losses.
  - `portfolios.Payoffs(strike, kind, quantity, premium=0, factor=None, *,
    dim=None)`: terminal call/put payoffs on the accumulated return.
  - `portfolios.Custom(fn, dim)`: a portfolio given by a vectorized Python
    function `fn(R)` of the horizon-accumulated returns `(m, d)` returning the
    P&L `(m,)`. It is called on blocks of simulated returns, so results are
    independent of block size and thread count; outputs are validated. It runs
    in Python under the GIL.
  - With `horizon > 1`, a non-linear payoff is evaluated once on the accumulated
    return `R_1 + ... + R_h`, not summed per period.
- Multi-day horizons: a `horizon=1` keyword on `simulate_losses`, `exact_var`
  and `exact_es`. With `horizon=h`, each loss is computed on `h` independent
  periods, with positions held fixed. `exact_var` and `exact_es` support
  `horizon > 1` for `Normal` models (`N(h·mean, h·cov)`) and raise
  `NotImplementedError` for `StudentT`, whose multi-period sum is not Student-t;
  simulate it instead. `horizon=1` gives exactly the same losses as before for a
  given seed.
- `sqrt_time(risk, horizon)`: square-root-of-time scaling of a one-period VaR or
  ES, given as a float or an `Estimate`. It is an approximation, exact only for
  zero-mean i.i.d. Gaussian P&L.
- Benchmarks of `Quadratic` and `BlackScholes` against NumPy and Numba
  (`benchmarks/bench.py --portfolio`), and notes on non-linear portfolios in
  `docs/methodology/non-linear.md`.

### Changed

- Internal: the Rust engine separates the return model from the payoff; the
  private `_core.simulate_losses` takes a tagged payoff and
  `_core.simulate_returns` gains a `start` offset (a multiple of 2^14
  scenarios). Seeded output is unchanged.

### Fixed

- `exact_var` and `exact_es` no longer return NaN for a valid but nearly
  singular `cov` or `shape` with a book along its smallest eigenvector. The loss
  scale is now computed from the Cholesky factor, so it is never negative.

## [0.2.0] - 2026-12-19

The API is reworked so that the planned features (historical and bootstrap
simulation, multi-day horizons, new distributions, non-linear portfolios, new
risk measures, backtesting) can be added without further breaking changes. This
is a clean break: the 0.1 names are gone, with no compatibility layer. See
[Migrating from 0.1](#migrating-from-01).

### Changed (breaking)

- `Portfolio(weights, mu, sigma, df)` is split into a model of risk-factor
  returns, `models.Normal(mean, cov)` or `models.StudentT(loc, shape, df)`, and
  a portfolio, `portfolios.Linear(weights)`. Parameter names follow
  `scipy.stats.multivariate_normal` and `scipy.stats.multivariate_t`.
- `simulate_losses(model, portfolio, n, *, seed=None, threads=None)` takes the
  model and the portfolio separately and checks that their dimensions match.
- `seed` defaults to `None`, which draws fresh randomness on every call, as in
  NumPy and SciPy; it was `0`. Seeds may be any integer in `[0, 2**64)` (was
  `[0, 2**32)`); a given seed gives the same losses as in 0.1.
- `simulate_losses` accepts `n >= 1` (was 2).
- `var_es(losses, alpha=0.99, level=0.95)`, which returned a `RiskEstimate`, is
  replaced by `var`, `es` and `var_es(losses, alpha, *, ci_level=0.95)`. They
  return `Estimate` objects (`value`, `ci`, `alpha`, `ci_level`, `n`;
  `float(estimate)` gives `value`); `var_es` returns the pair `(var, es)`.
  `alpha` has no default, and `level` is renamed `ci_level` and keyword-only.
- `Portfolio.exact_var_es(alpha)` is replaced by `exact_var(model, portfolio,
  alpha)` and `exact_es(model, portfolio, alpha)`. They raise
  `NotImplementedError` for pairs of model and portfolio without a closed form.
- Model and portfolio classes live in the `mcrisk.models` and
  `mcrisk.portfolios` submodules, with base classes `Model` and `Portfolio`;
  functions and `Estimate` stay at the top level. The public API is the names
  in `mcrisk.__all__` and in the `__all__` of these two submodules.

### Removed

- The `backend` argument, the NumPy and Numba backends and the `mcrisk[numba]`
  extra. Rust is the only engine. The NumPy and Numba code is kept in
  `benchmarks/reference/` for benchmarks and is not installed.
- `Portfolio` and `RiskEstimate`.

### Changed

- Invalid arguments are rejected up front, with a message naming the argument
  and the value received. Wrong kinds of argument now raise `TypeError` rather
  than `ValueError` or an engine-specific error: non-integer `n`, `seed` or
  `threads` (including `True` and integral floats such as `1e6`), arrays of
  complex, bool or string values, and non-real `alpha`, `ci_level` or `df`.
- `var`, `es` and `var_es` raise `ValueError` when no loss lies beyond the VaR
  (`n * (1 - alpha) < 1`), and issue a `RuntimeWarning` when
  `n * (1 - alpha) < 100`, below which the confidence intervals are unreliable.
- Models and portfolios store read-only float64 copies of their arrays, a
  symmetrized `cov` or `shape` and a float `df`.
- The symmetry check on `cov` and `shape` is relative to the largest entry
  (tolerance 1e-8). It is stricter than before, and no longer accepts any
  matrix with small entries.

### Fixed

- NaN or infinite values in model or portfolio arrays or in `losses` raise
  `ValueError` instead of producing NaN results.
- `StudentT` rejects `df=inf`, which made the closed-form ES NaN; use `Normal`.
  Empty models and portfolios are rejected, and so are inputs whose loss scale
  overflows.
- `exact_var` and `exact_es` check that `alpha` is in (0, 1); 0.1's
  `exact_var_es` returned inf or NaN otherwise.
- Changing an input array after creating a model or portfolio no longer changes
  it.
- The VaR rank was one too high when `n * alpha` rounded just above an integer
  in floating point (for example `10000 * 0.56`).
- `es` and `var_es` raise `ValueError` instead of returning an infinite ES or
  interval when the losses are large enough to overflow.

### Migrating from 0.1

```python
# 0.1
import mcrisk

portfolio = mcrisk.Portfolio(weights, mu, sigma, df=5)  # df=None: Gaussian
losses = mcrisk.simulate_losses(portfolio, n, seed=0, backend="rust")
est = mcrisk.var_es(losses, alpha=0.99, level=0.95)
est.var, est.var_ci, est.es, est.es_ci
portfolio.exact_var_es(0.99)  # (VaR, ES)

# 0.2
import mcrisk as mr
from mcrisk import models, portfolios

model = models.StudentT(loc=mu, shape=sigma, df=5)  # Gaussian: models.Normal(mean=mu, cov=sigma)
book = portfolios.Linear(weights)
losses = mr.simulate_losses(model, book, n, seed=0)  # pass a seed: the default is now random
var, es = mr.var_es(losses, 0.99, ci_level=0.95)
var.value, var.ci, es.value, es.ci
mr.exact_var(model, book, 0.99), mr.exact_es(model, book, 0.99)
```

`backend=` has no replacement; drop it. Install `mcrisk` instead of
`mcrisk[numba]`.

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
