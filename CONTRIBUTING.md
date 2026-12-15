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
uv run pytest                                  # Python tests, all backends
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
  portfolio.py     Portfolio model, validation, closed-form VaR / ES
  risk.py          public API: validation, statistics, backend dispatch
  _numpy.py        NumPy backend
  _numba.py        Numba backend
tests/             pytest suite
benchmarks/        benchmark script and results
```

The statistics live in one place, `risk.py`. A backend only implements two
functions with the same signatures as the Rust module (`_core.pyi`):
`simulate_losses(...)` and `tail_stats(...)`.

## Versioning

The version is set once, in `Cargo.toml`; `pyproject.toml` reads it from there.
Update `CHANGELOG.md` with every user-facing change.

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
