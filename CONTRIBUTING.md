# Contributing

## Setup

You need [uv](https://docs.astral.sh/uv/) and a [Rust toolchain](https://rustup.rs) (1.85+).

```sh
uv sync                            # create .venv, build the extension, install dev tools
uv run maturin develop --release   # rebuild after changing Rust code
```

## Checks

CI runs all of these on every push and pull request:

```sh
uv run pytest                                  # Python tests, incl. reference cross-check
cargo test                                     # Rust core tests (no Python needed)
cargo fmt --check
cargo clippy --all-targets --features python -- -D warnings
uv run ruff check . && uv run ruff format --check .
```

## Project layout

```
src/
  simulate.rs      parallel simulation (rayon, one ChaCha8 stream per block)
  estimate.rs      order statistics and excess moments for VaR / ES
  python.rs        PyO3 bindings, compiled only with the `python` feature
python/mcrisk/
  __init__.py      top-level public API (`__all__`)
  models.py        public: return models (Normal, StudentT)
  portfolios.py    public: portfolios (Linear, Quadratic, BlackScholes, Payoffs, Custom)
  _dispatch.py     the supported (model, portfolio) pairs
  _simulation.py   simulate_losses
  _estimators.py   Estimate, var, es, var_es: statistics and intervals
  _exact.py        closed-form VaR / ES
  _horizon.py      sqrt_time (square-root-of-time scaling)
  _validation.py   argument checks shared by the public API
tests/             pytest suite; student_t_sum.py is the exact multi-period
                   Student-t reference used by the tests
docs/documentation_notes/   temporary design notes (multi-day horizons, non-linear portfolios)
benchmarks/
  bench.py         benchmark script; results in RESULTS.md
  reference/       NumPy and Numba reference implementations of the Rust core
```

The statistics live in one place, `_estimators.py`. The Rust core only does the
heavy lifting, through two functions (`_core.pyi`): `simulate_losses(...)` and
`tail_stats(...)`. The reference implementations in `benchmarks/reference/`
provide the same two functions; the benchmarks and a cross-check test run them
through the same statistics. They are not part of the package.

`_dispatch.py` is the one place that knows which (model, portfolio) pairs are
supported. The simulation and the closed forms go through it, and any other pair
raises `NotImplementedError`.

## API design

The public API is the names in `mcrisk.__all__` and in the `__all__` of
`mcrisk.models` and `mcrisk.portfolios`; everything starting with an underscore
is private. Classes are grouped by role in submodules, functions sit at the top
level, and each name has one canonical path. Arguments after the first ones are
keyword-only. Wrong kinds of argument raise `TypeError` and bad values
`ValueError`, naming the argument (`_validation.py`). Subclassing `Model` or
`Portfolio` outside mcrisk is not supported.

The API is meant to reach 1.0 unchanged, so new features must be additions: new
classes, functions, submodules, or keyword-only arguments with defaults. The
planned ones fit as follows:

- **Historical simulation and bootstrap:** new models, `Historical(returns)` and
  `Bootstrap(returns, block=...)`.
- **New distributions:** new `Model` subclasses.
- **Multi-day horizons** (implemented): a `horizon=1` keyword on
  `simulate_losses`, `exact_var` and `exact_es`, summing i.i.d. periods of
  additive P&L with fixed positions. `exact_*` accept `horizon > 1` only where
  the multi-day loss has an implemented closed form, today an i.i.d. `Normal`
  with a `Linear` portfolio (`N(h·mean, h·cov)`); elsewhere (`StudentT`,
  historical, non-linear) they raise `NotImplementedError` and Monte Carlo is
  the answer. Square-root-of-time scaling is an approximation: it is offered
  separately, as `sqrt_time`, and is never returned as exact. New models must
  say how they extend over several periods. The Student-t case is in
  `docs/documentation_notes/multiday.md`.
- **Non-linear portfolios:** new `Portfolio` subclasses (`DeltaGamma`,
  `Revaluation(fn)`), plus `simulate_returns(model, n, ...)`.
- **New risk measures:** new functions that take losses and return an `Estimate`.
- **Other confidence intervals** (e.g. bootstrap): a `ci_method=` keyword.
- **Backtesting:** a `mcrisk.backtest` submodule.

Each new model or portfolio also needs an entry in `_dispatch.py`.

## Versioning

The version is set once, in `Cargo.toml`; `pyproject.toml` reads it from there.
Versions follow semantic versioning; after 1.0, a breaking change to the public
API needs a new major version. Update `CHANGELOG.md` with every user-facing change.

## Releasing

`.github/workflows/release.yml` builds wheels and a source distribution:

- **Wheels:** Linux x86_64 and aarch64, macOS x86_64 and arm64, and Windows x64.
  These are abi3 wheels, so one wheel per platform covers CPython 3.11 and later.
- **Run it manually** from the Actions tab to check that every platform builds.
  The wheels are attached to the run as artifacts.
- **Publishing a GitHub release** also uploads the files to PyPI. This uses a
  [trusted publisher](https://docs.pypi.org/trusted-publishers/) (workflow
  `release.yml`, environment `pypi`), so no API token is stored anywhere.

To release:

1. Bump the version in `Cargo.toml` and date the release in `CHANGELOG.md`.
2. Merge to `main` and wait for CI to pass.
3. Optionally, run the release workflow manually to check that every platform builds.
4. Publish a GitHub release tagged `vX.Y.Z`. The workflow builds and uploads to PyPI.

A version number can be uploaded to PyPI only once. A broken release is
fixed by publishing a new version.
