"""Benchmark simulation and VaR/ES estimation across backends.

Each round runs every (model, backend, threads) case once, in a shuffled order,
so thermal and turbo drift affects all cases alike. Round 0 is a warm-up (JIT
compilation, page faults). Times are reported as median and interquartile range.

As a sanity check, each estimate's error against the closed form is shown in
standard errors (z = (estimate - exact) / SE): |z| is below 2 in ~95% of runs,
so |z| > 3 means a bug.

    python benchmarks/bench.py --n 5000000 --repeat 500
"""

import argparse
import os
import random
import sys
import time
from statistics import NormalDist

import numpy as np

from mcrisk import Portfolio, simulate_losses, var_es

MODELS = (None, 5.0)  # Student-t df; None = Gaussian
# (backend, threads); None = all cores. NumPy has no thread control (BLAS may thread).
CONFIGS = [("rust", 1), ("numba", 1), ("numpy", None), ("rust", None), ("numba", None)]


def random_portfolio(assets: int, df: float | None) -> Portfolio:
    rng = np.random.default_rng(42)
    a = rng.standard_normal((assets, assets))
    sigma = 0.01 * (a @ a.T / assets + np.eye(assets))
    return Portfolio(rng.uniform(-1, 1, assets), rng.normal(0, 0.01, assets), sigma, df)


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
    parser.add_argument("--repeat", type=int, default=20, help="timed rounds")
    args = parser.parse_args()

    portfolios = {df: random_portfolio(args.assets, df) for df in MODELS}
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
            losses = simulate_losses(portfolios[df], args.n, threads=threads, backend=backend)
            middle = time.perf_counter()
            est = var_es(losses, args.alpha, backend=backend)
            end = time.perf_counter()
            if round_ == 0:
                exact_var, exact_es = portfolios[df].exact_var_es(args.alpha)
                z_scores[case] = (
                    z_score(est.var, est.var_ci, exact_var, est.level),
                    z_score(est.es, est.es_ci, exact_es, est.level),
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
    print("| model | backend | threads | simulate (ms) | var_es (ms) | M scen/s | VaR z | ES z |")
    print("|---|---|---|---:|---:|---:|---:|---:|")
    for case in sorted(cases, key=lambda c: (MODELS.index(c[0]), CONFIGS.index(c[1:]))):
        df, backend, threads = case
        print(
            f"| {'gaussian' if df is None else f't({df:g})'} | {backend} "
            f"| {'-' if backend == 'numpy' else threads or os.cpu_count()} "
            f"| {summary_ms(sim_times[case])} | {summary_ms(est_times[case])} "
            f"| {args.n / np.median(sim_times[case]) / 1e6:.1f} "
            f"| {z_scores[case][0]:+.2f} | {z_scores[case][1]:+.2f} |"
        )


if __name__ == "__main__":
    main()
