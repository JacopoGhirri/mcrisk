"""Benchmark simulation and VaR/ES estimation across backends.

Each round runs every (model, backend, threads) case once, in a shuffled order,
so thermal and turbo drift affects all cases alike. Round 0 is a warm-up (JIT
compilation, page faults). Times are reported as median and interquartile range.

As a sanity check, each estimate's error against the closed form is shown in
standard errors (z = (estimate - exact) / SE): |z| is below 2 in ~95% of runs,
so |z| > 3 means a bug. The non-linear portfolios have no closed form; there
the table shows the VaR and ES estimates instead, which must agree across
backends within their confidence intervals.

    python benchmarks/bench.py --n 5000000 --repeat 500
    python benchmarks/bench.py --portfolio quadratic --n 5000000 --repeat 100
    python benchmarks/bench.py --portfolio black_scholes --n 5000000 --repeat 100
"""

import argparse
import os
import random
import sys
import time
from statistics import NormalDist

import numpy as np
from reference import numba_impl, numpy_impl

import mcrisk
from mcrisk import _core, models, portfolios
from mcrisk._estimators import _tail

MODELS = (None, 5.0)  # Student-t df; None = Gaussian
# (backend, threads); None = all cores. NumPy has no thread control (BLAS may thread).
CONFIGS = [("rust", 1), ("numba", 1), ("numpy", None), ("rust", None), ("numba", None)]
BACKENDS = {"rust": _core, "numba": numba_impl, "numpy": numpy_impl}


def random_case(assets: int, df: float | None, kind: str = "linear"):
    """A random (model, portfolio) pair; the linear case is unchanged since 0.1."""
    rng = np.random.default_rng(42)
    a = rng.standard_normal((assets, assets))
    sigma = 0.01 * (a @ a.T / assets + np.eye(assets))
    book = portfolios.Linear(rng.uniform(-1, 1, assets))  # drawn before mu, as in 0.1
    mu = rng.normal(0, 0.01, assets)
    if kind == "quadratic":
        g = rng.standard_normal((assets, assets))
        book = portfolios.Quadratic(rng.uniform(-1, 1, assets), (g + g.T) / 2)
    elif kind == "black_scholes":  # one option per asset, a mix of calls and puts
        spot = rng.uniform(80, 120, assets)
        book = portfolios.BlackScholes(
            spot=spot,
            strike=spot * rng.uniform(0.9, 1.1, assets),
            vol=0.2,
            rate=0.02,
            expiry=0.5,
            kind=["call" if i % 2 == 0 else "put" for i in range(assets)],
            quantity=rng.uniform(-1, 1, assets),
        )
    model = models.Normal(mu, sigma) if df is None else models.StudentT(mu, sigma, df)
    return model, book


def simulate(backend: str, model, book, n: int, threads: int | None) -> np.ndarray:
    """The Rust case goes through the public API; the others call the reference code."""
    if backend == "rust":
        return mcrisk.simulate_losses(model, book, n, seed=0, threads=threads)
    loc = model.mean if isinstance(model, models.Normal) else model.loc
    df = getattr(model, "df", None)
    impl = BACKENDS[backend]
    if isinstance(book, portfolios.Quadratic):
        return impl.simulate_quadratic_losses(
            book.delta, book.gamma, loc, model.chol, df, n, 0, threads
        )
    if isinstance(book, portfolios.BlackScholes):
        return impl.simulate_black_scholes_losses(book, loc, model.chol, df, n, 0, threads)
    return impl.simulate_losses(book.weights, loc, model.chol, df, n, 0, threads)


def z_score(estimate: float, ci: tuple[float, float], exact: float, level: float) -> float:
    standard_error = (ci[1] - ci[0]) / (2 * NormalDist().inv_cdf((1 + level) / 2))
    return (estimate - exact) / standard_error


def summary_ms(seconds: list[float]) -> str:
    q1, median, q3 = 1e3 * np.percentile(seconds, [25, 50, 75])
    return f"{median:.1f} ({q1:.1f}–{q3:.1f})"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n", type=int, default=2_000_000, help="scenarios")
    parser.add_argument("--assets", type=int, default=10)
    parser.add_argument("--alpha", type=float, default=0.99)
    parser.add_argument(
        "--portfolio", choices=["linear", "quadratic", "black_scholes"], default="linear"
    )
    parser.add_argument("--repeat", type=int, default=20, help="timed rounds")
    args = parser.parse_args()

    pairs = {df: random_case(args.assets, df, args.portfolio) for df in MODELS}
    cases = [(df, backend, threads) for df in MODELS for backend, threads in CONFIGS]
    sim_times = {case: [] for case in cases}
    est_times = {case: [] for case in cases}
    z_scores = {}
    shuffler = random.Random(0)

    for round_ in range(args.repeat + 1):
        shuffler.shuffle(cases)
        for case in cases:
            df, backend, threads = case
            start = time.perf_counter()
            model, book = pairs[df]
            losses = simulate(backend, model, book, args.n, threads)
            middle = time.perf_counter()
            tail = _tail(losses, args.alpha, 0.95, tail_stats=BACKENDS[backend].tail_stats)
            var, es = tail.var(), tail.es()
            end = time.perf_counter()
            if round_ == 0 and args.portfolio != "linear":
                z_scores[case] = (var.value, es.value)
            elif round_ == 0:
                z_scores[case] = (
                    z_score(var.value, var.ci, mcrisk.exact_var(model, book, args.alpha), 0.95),
                    z_score(es.value, es.ci, mcrisk.exact_es(model, book, args.alpha), 0.95),
                )
            else:
                sim_times[case].append(middle - start)
                est_times[case].append(end - middle)
        if round_ % 25 == 0:
            print(f"round {round_}/{args.repeat}", file=sys.stderr, flush=True)

    print(
        f"n={args.n:,}  assets={args.assets}  alpha={args.alpha}  cores={os.cpu_count()}  "
        f"rounds={args.repeat}; times: median (interquartile range)\n"
    )
    check = ("VaR", "ES") if args.portfolio != "linear" else ("VaR z", "ES z")
    print(
        "| model | backend | threads | simulate (ms) | var_es (ms) | M scen/s "
        f"| {check[0]} | {check[1]} |"
    )
    print("|---|---|---|---:|---:|---:|---:|---:|")
    for case in sorted(cases, key=lambda c: (MODELS.index(c[0]), CONFIGS.index(c[1:]))):
        df, backend, threads = case
        print(
            f"| {'gaussian' if df is None else f't({df:g})'} | {backend} "
            f"| {'-' if backend == 'numpy' else threads or os.cpu_count()} "
            f"| {summary_ms(sim_times[case])} | {summary_ms(est_times[case])} "
            f"| {args.n / np.median(sim_times[case]) / 1e6:.1f} "
            f"| {z_scores[case][0]:{'.4f' if args.portfolio != 'linear' else '+.2f'}} "
            f"| {z_scores[case][1]:{'.4f' if args.portfolio != 'linear' else '+.2f'}} |"
        )


if __name__ == "__main__":
    main()
