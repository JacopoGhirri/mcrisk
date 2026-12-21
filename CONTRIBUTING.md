# Contributing

## Setup

You need [uv](https://docs.astral.sh/uv/) and a [Rust toolchain](https://rustup.rs) (1.85+).

```sh
uv sync                            # create .venv, build the extension, install dev tools
uv run maturin develop --release   # rebuild after changing Rust code
```

## Checks

CI runs all of these on every pull request and every push to `main`:

```sh
uv run pytest                                  # Python tests, incl. reference cross-check
cargo test                                     # Rust core tests (no Python needed)
cargo fmt --check
cargo clippy --all-targets --features python -- -D warnings
uv run ruff check . && uv run ruff format --check .
```

## Coding style

Code layout (line breaks, indentation, quotes) is set by `cargo fmt` and `ruff format`,
and CI rejects code that doesn't match. Before committing, run:

```sh
cargo fmt
uv run ruff check --fix . && uv run ruff format .
```

### Python

- **Ruff** formats and lints, with the settings in `pyproject.toml`: lines of up to
  100 characters, Python 3.11 syntax, and the rule sets `E` and `F` (pycodestyle,
  Pyflakes), `I` (import order), `UP` (pyupgrade), `B` (bugbear) and `NPY` (NumPy).
- **Docstrings** follow the
  [Google style](https://google.github.io/styleguide/pyguide.html#38-comments-and-docstrings):
  a one-line summary, then prose, then `Args:`, `Returns:`, `Raises:`, `Warns:` or
  `Attributes:` as needed. The markup inside is reStructuredText: double backticks for
  code, and roles such as ``:func:`var` `` for links.
  - Types go in the signature, not in the docstring; `Args:` gives the meaning, shape
    and range of each argument.
  - Public classes document their constructor arguments in the class docstring.
  - For a private function one line is usually enough; add more only for reasoning
    that is not obvious.
  - Ruff does not check docstrings, so reviewers do.
- **Type hints** are expected on the public API, which ships them (`py.typed`), and on
  the compiled functions, in `_core.pyi`. Private helpers may leave out obvious ones.
  CI runs no type checker.

### Rust

- **rustfmt** with its default settings, and **Clippy** with warnings as errors.
- Doc comments (`///`, and `//!` at the top of each module) state shapes, units and
  preconditions, and link to items with ``[`Item`]``.
- A doc comment on a `#[pyfunction]` becomes the `__doc__` of the Python function; use
  `//` for notes meant only for Rust readers.
- `#[allow(...)]` needs a reason. The ones in `python.rs` are for
  `too_many_arguments`: each argument of a binding is an argument in Python.

### Both

- Comments explain why, not what: a numerical bound, an order of operations, a
  performance choice.
- Error messages name the argument and what was received
  (`alpha must be in (0, 1), got 1.5`). Tests match on them.
- Test names state the behavior they check (`test_confidence_intervals_contain_closed_form`).

## Documentation

The site at <https://jacopoghirri.github.io/mcrisk/> is built with MkDocs from `docs/` and
`mkdocs.yml`. It is plain Markdown, so neither mcrisk nor Rust is needed to preview it:

```sh
uv run --only-group docs mkdocs serve            # live preview
uv run --only-group docs mkdocs build --strict   # as in CI: broken links are errors
```

`.github/workflows/docs.yml` builds it on every pull request and deploys it on every push
to `main`. The API reference in `docs/api/` is written by hand: update it with the docstrings.
`tests/test_docs.py` runs every `python` block of the site and checks that each public name
has an entry listing all of its parameters. It does not check the outputs shown in comments.

## Project layout

```
src/
  simulate.rs      parallel simulation (rayon, one ChaCha8 stream per chunk of scenarios)
  sampler.rs       return models and the samplers that draw their paths
  payoff.rs        payoffs: the loss for the accumulated return
  option.rs        Black-Scholes pricing and the option and terminal books
  estimate.rs      order statistics and excess moments for VaR / ES
  python.rs        PyO3 bindings, compiled only with the `python` feature
python/mcrisk/
  __init__.py      top-level public API (`__all__`)
  models.py        public: return models (Normal, StudentT, Historical, Bootstrap)
  portfolios.py    public: portfolios (Linear, Quadratic, BlackScholes, Payoffs, Custom)
  _dispatch.py     the supported (model, portfolio) pairs, as arguments of the engine
  _simulation.py   simulate_losses
  _bounds.py       overflow bounds on the payoff, checked before the engine runs
  _estimators.py   Estimate, var, es, var_es: statistics and intervals
  _exact.py        closed-form VaR / ES
  _horizon.py      sqrt_time (square-root-of-time scaling)
  _tails.py        TailRiskWarning and the tail index of the loss
  _validation.py   argument checks shared by the public API
tests/             pytest suite; student_t_sum.py is the exact multi-period
                   Student-t reference used by the tests; conftest.py has a book of
                   each kind and their losses in NumPy, without the engine
docs/              documentation site (guide, methodology, API reference)
benchmarks/
  bench.py         benchmark script; results in RESULTS.md
  reference/       NumPy and Numba reference implementations of the Rust core
```

The statistics live in one place, `_estimators.py`. The Rust core only does the
heavy lifting, through these private functions (`_core.pyi`):

- `simulate_losses`, `bootstrap_losses`: losses under a Gaussian or Student-t
  model, and under a bootstrap of a history;
- `simulate_returns`, `bootstrap_returns`: the accumulated returns of the same
  draws, for `Custom` portfolios;
- `payoff_losses`: a payoff applied to given accumulated returns, for `Historical`;
- `tail_stats`: the order statistics and excess moments behind VaR and ES.

The reference implementations in `benchmarks/reference/` provide
`simulate_losses`, its `Quadratic` and `BlackScholes` counterparts, and
`tail_stats`; the benchmarks and a cross-check test run them
through the same statistics. They are not part of the package.

`_dispatch.py` turns a model and a portfolio into arguments of the engine, and
raises `NotImplementedError` for pairs that are not supported. `simulate_losses`
picks the engine function from the type of the model.

## API design

The public API is the names in `mcrisk.__all__` and in the `__all__` of
`mcrisk.models` and `mcrisk.portfolios`; everything starting with an underscore
is private. Classes are grouped by role in submodules, functions sit at the top
level, and each name has one canonical path. Arguments after the first ones are
keyword-only. Wrong kinds of argument raise `TypeError` and bad values
`ValueError`, naming the argument (`_validation.py`). Subclassing `Model` or
`Portfolio` outside mcrisk is not supported.

The API is stable within a major version, so new features must be additions: new
classes, functions, submodules, or keyword-only arguments with defaults. The
planned ones fit as follows:

- **Historical simulation and bootstrap** (implemented): the models
  `Historical(returns)` and `Bootstrap(returns, block=...)`, for every portfolio.
  Over several periods, `Historical` uses the overlapping windows of its history
  and `Bootstrap` circular blocks of fixed length. `exact_*` raise
  `NotImplementedError`. The stationary bootstrap and weighted or filtered
  historical simulation are not implemented. The reasons and the limits of the
  confidence intervals are in `docs/methodology/historical-bootstrap.md`.
- **New distributions:** new `Model` subclasses.
- **Multi-day horizons** (implemented): a `horizon=1` keyword on
  `simulate_losses`, `exact_var` and `exact_es`, summing periods of additive P&L
  with fixed positions, i.i.d. for `Normal` and `StudentT`. `exact_*` accept
  `horizon > 1` only where the multi-day loss has an implemented closed form,
  today an i.i.d. `Normal` with a `Linear` portfolio (`N(h·mean, h·cov)`);
  elsewhere (`StudentT`, historical, non-linear) they raise `NotImplementedError`
  and simulation is the answer. Square-root-of-time scaling is an approximation: it is offered
  separately, as `sqrt_time`, and is never returned as exact. New models must
  say how they extend over several periods. The Student-t case is in
  `docs/methodology/multi-period.md`.
- **Non-linear portfolios** (implemented): the `Portfolio` subclasses
  `Quadratic`, `BlackScholes`, `Payoffs` and `Custom`, for simulation only. See
  `docs/methodology/non-linear.md`.
- **New risk measures:** new functions that take losses and return an `Estimate`.
- **Other confidence intervals** (e.g. bootstrap): a `ci_method=` keyword.
- **Backtesting:** a `mcrisk.backtest` submodule.

Each new portfolio also needs an entry in `_dispatch.py`, and each new model one
there or a branch of its own in `simulate_losses`.

## Versioning

The version is set once, in `Cargo.toml`; `pyproject.toml` reads it from there.
Versions follow semantic versioning: a breaking change to the public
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

1. Bump the version in `Cargo.toml` and `Cargo.lock`, and date the release in `CHANGELOG.md`.
2. Merge to `main` and wait for CI to pass.
3. Optionally, run the release workflow manually to check that every platform builds.
4. Publish a GitHub release tagged `vX.Y.Z`. The workflow builds and uploads to PyPI.

A version number can be uploaded to PyPI only once. A broken release is
fixed by publishing a new version.
