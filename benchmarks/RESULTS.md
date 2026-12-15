# Benchmark results

Output of `python benchmarks/bench.py --n 5000000 --repeat 500` (mcrisk 0.1.0).

**Machine:** AMD Ryzen 5 7520U (4 cores / 8 threads, 15 W laptop), Linux (WSL2),
Python 3.14, NumPy 2.5, Numba 0.68.

**Method:** each round runs every case once, in a shuffled order, so thermal and
turbo drift affects all cases alike. Round 0 is a warm-up and is not timed.
Times are the median (interquartile range) over 500 rounds.

**Accuracy check:** `z = (estimate − exact) / standard error`, from a single
seeded run per case. |z| is below 2 in about 95% of runs; |z| > 3 would point
to a bug. The NumPy Gaussian VaR at z = −3.06 comes from one unlucky stream
(seed 0): over seeds 0–11, its z-scores average −0.12.

| model | backend | threads | simulate (ms) | var_es (ms) | M scen/s | VaR z | ES z |
|---|---|---|---:|---:|---:|---:|---:|
| gaussian | rust | 1 | 414.8 (407.2–426.0) | 61.3 (59.5–64.3) | 12.1 | +0.67 | +0.43 |
| gaussian | numba | 1 | 626.8 (618.2–640.9) | 163.9 (152.9–176.7) | 8.0 | -1.66 | -0.91 |
| gaussian | numpy | - | 1178.2 (1109.7–1288.2) | 108.8 (98.4–125.0) | 4.2 | -3.06 | -1.93 |
| gaussian | rust | 8 | 106.5 (99.4–116.6) | 62.7 (60.7–65.2) | 47.0 | +0.67 | +0.43 |
| gaussian | numba | 8 | 141.1 (124.8–156.7) | 156.3 (151.1–166.6) | 35.4 | -1.66 | -0.91 |
| t(5) | rust | 1 | 522.1 (513.3–538.3) | 63.2 (61.3–66.1) | 9.6 | +1.98 | +1.39 |
| t(5) | numba | 1 | 792.5 (781.8–811.4) | 150.3 (139.6–165.4) | 6.3 | -1.59 | -0.49 |
| t(5) | numpy | - | 1421.0 (1353.2–1549.4) | 109.8 (97.2–125.1) | 3.5 | -1.56 | -1.40 |
| t(5) | rust | 8 | 123.7 (116.1–137.6) | 64.6 (62.5–67.2) | 40.4 | +1.98 | +1.39 |
| t(5) | numba | 8 | 176.1 (154.4–193.2) | 144.3 (138.5–157.1) | 28.4 | -1.59 | -0.49 |
