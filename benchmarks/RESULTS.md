# Benchmark results

Output of `python benchmarks/bench.py --n 5000000 --repeat 500` (mcrisk 0.1.0). The non-linear sections below were measured on the
development version after 0.2.0.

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

## Non-linear portfolios

Output of `python benchmarks/bench.py --portfolio quadratic --n 5000000 --repeat 30`
and `--portfolio black_scholes` (same method and machine as above: WSL2 on the
Ryzen 5 7520U, Python 3.14.4, NumPy 2.5.5, Numba 0.68.1; 8 threads is every
hardware thread). Only 30 timed rounds, because the NumPy Black-Scholes case
takes about 12 s per call. The portfolios (random, seeded) are:

- `Quadratic`: 10 risk factors, random `delta` in [−1, 1] and a random
  symmetric `gamma`; the `O(d²)` form is evaluated per scenario.
- `BlackScholes`: 10 options, one per risk factor, alternating calls and puts,
  spot in [80, 120], strike within ±10% of spot, volatility 0.2, rate 0.02,
  expiry 0.5 year, log returns, horizon 1.

Neither has a closed form, so instead of z-scores the table shows each backend's
VaR and ES: they must agree within the confidence interval. They do for
Gaussian returns in both tables. With Student-t returns the Black-Scholes ES is
unreliable (36.7 against 34.3 to 34.4 for the other backends). This is sampling
noise, not a disagreement between the backends: `S₀·exp(R)` with a heavy-tailed
`R` has an infinite mean, so the ES of this book (it holds short calls) does not
converge. Over 12 seeds at 2M scenarios Rust gives ES 34.29 (sd 0.10), and
NumPy over 6 seeds 34.38 (sd 0.17). The 36.7 is a single sample, seed 0 at 5M
scenarios, whose largest loss is about 1.2e5 against a VaR of 25. VaR agrees
(24.95 to 25.03). `simulate_losses` now warns about this case (`TailRiskWarning`).
Quadratic losses have a finite mean for `ν = 5`.

### Quadratic

| model | backend | threads | simulate (ms) | var_es (ms) | M scen/s | VaR | ES |
|---|---|---|---:|---:|---:|---:|---:|
| gaussian | rust | 1 | 730.5 (701.8–761.9) | 67.5 (65.7–69.9) | 6.8 | 0.7402 | 0.8756 |
| gaussian | numba | 1 | 1045.1 (1023.7–1087.3) | 191.1 (179.7–198.1) | 4.8 | 0.7408 | 0.8759 |
| gaussian | numpy | - | 2698.8 (2536.2–2907.8) | 111.3 (105.5–139.9) | 1.9 | 0.7415 | 0.8770 |
| gaussian | rust | 8 | 226.9 (213.9–233.2) | 69.7 (67.8–72.9) | 22.0 | 0.7402 | 0.8756 |
| gaussian | numba | 8 | 292.8 (285.1–319.1) | 174.9 (170.9–192.4) | 17.1 | 0.7408 | 0.8759 |
| t(5) | rust | 1 | 820.6 (806.3–850.2) | 68.9 (67.4–72.9) | 6.1 | 1.3862 | 2.2180 |
| t(5) | numba | 1 | 1204.6 (1190.7–1238.1) | 170.9 (166.3–183.7) | 4.2 | 1.3879 | 2.2233 |
| t(5) | numpy | - | 2928.2 (2782.8–3168.3) | 104.7 (100.1–119.1) | 1.7 | 1.3822 | 2.2149 |
| t(5) | rust | 8 | 252.2 (237.4–260.9) | 72.2 (70.0–78.5) | 19.8 | 1.3862 | 2.2180 |
| t(5) | numba | 8 | 334.3 (321.7–352.8) | 160.9 (152.2–181.7) | 15.0 | 1.3879 | 2.2233 |

### BlackScholes

| model | backend | threads | simulate (ms) | var_es (ms) | M scen/s | VaR | ES |
|---|---|---|---:|---:|---:|---:|---:|
| gaussian | rust | 1 | 3818.3 (3743.9–3866.1) | 72.6 (67.8–84.9) | 1.3 | 17.2629 | 20.4629 |
| gaussian | numba | 1 | 7329.8 (7133.8–7488.2) | 198.2 (191.3–207.8) | 0.7 | 17.2495 | 20.4788 |
| gaussian | numpy | - | 12400.3 (11699.1–12675.2) | 122.8 (107.2–137.5) | 0.4 | 17.2490 | 20.4862 |
| gaussian | rust | 8 | 901.4 (800.0–936.2) | 73.2 (68.8–84.5) | 5.5 | 17.2629 | 20.4629 |
| gaussian | numba | 8 | 1836.3 (1561.0–1968.4) | 193.2 (183.3–210.4) | 2.7 | 17.2495 | 20.4788 |
| t(5) | rust | 1 | 4042.3 (3996.4–4168.5) | 70.4 (67.8–74.0) | 1.2 | 24.9839 | 36.6982 |
| t(5) | numba | 1 | 7562.7 (7277.0–7655.5) | 200.7 (190.6–230.5) | 0.7 | 25.0348 | 34.2781 |
| t(5) | numpy | - | 12881.8 (12615.2–13236.7) | 134.0 (115.4–143.5) | 0.4 | 24.9539 | 34.4445 |
| t(5) | rust | 8 | 977.3 (912.1–1010.5) | 73.4 (70.6–87.0) | 5.1 | 24.9839 | 36.6982 |
| t(5) | numba | 8 | 1832.0 (1615.8–1956.6) | 197.1 (180.6–225.1) | 2.7 | 25.0348 | 34.2781 |

Speed-ups of Rust over the reference implementations, from the medians above
(simulation time only, Gaussian returns; Student-t gives similar ratios):

| Portfolio | Rust 1 thread vs NumPy | Rust 1 thread vs Numba | Rust 8 threads vs NumPy | Rust 8 threads vs Numba (8 threads) |
|---|---:|---:|---:|---:|
| Linear | 2.8× | 1.5× | 11× | 1.3× |
| Quadratic | 3.7× | 1.4× | 11.9× | 1.3× |
| BlackScholes | 3.2× | 1.9× | 13.8× | 2.0× |

Rust's 8-thread speed-up over its own single thread is 4.2× for BlackScholes and
3.2× for Quadratic, on 4 physical cores.
