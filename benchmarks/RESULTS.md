# Benchmark results

Output of `python benchmarks/bench.py --n 5000000 --repeat 500` (mcrisk 0.3.0). The non-linear sections below were measured on the same
version.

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
| gaussian | rust | 1 | 482.4 (478.1–489.3) | 66.9 (65.8–68.3) | 10.4 | +0.67 | +0.43 |
| gaussian | numba | 1 | 652.5 (647.4–661.7) | 167.0 (159.2–176.4) | 7.7 | -1.66 | -0.91 |
| gaussian | numpy | - | 1207.0 (1158.2–1262.5) | 115.6 (108.5–122.4) | 4.1 | -3.06 | -1.93 |
| gaussian | rust | 8 | 135.5 (132.9–138.7) | 68.5 (67.4–70.1) | 36.9 | +0.67 | +0.43 |
| gaussian | numba | 8 | 159.5 (154.9–165.6) | 161.7 (157.9–170.8) | 31.4 | -1.66 | -0.91 |
| t(5) | rust | 1 | 592.1 (586.8–601.3) | 68.5 (67.5–70.1) | 8.4 | +1.98 | +1.39 |
| t(5) | numba | 1 | 818.5 (811.1–832.5) | 156.7 (148.3–164.6) | 6.1 | -1.59 | -0.49 |
| t(5) | numpy | - | 1461.7 (1415.4–1528.2) | 113.2 (106.5–120.7) | 3.4 | -1.56 | -1.40 |
| t(5) | rust | 8 | 157.3 (154.5–160.4) | 70.3 (69.2–71.8) | 31.8 | +1.98 | +1.39 |
| t(5) | numba | 8 | 196.1 (190.6–202.6) | 148.8 (145.6–157.9) | 25.5 | -1.59 | -0.49 |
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
| gaussian | rust | 1 | 710.8 (695.5–735.4) | 67.9 (66.4–74.2) | 7.0 | 0.7402 | 0.8756 |
| gaussian | numba | 1 | 1035.6 (1020.8–1066.3) | 184.7 (175.0–205.4) | 4.8 | 0.7408 | 0.8759 |
| gaussian | numpy | - | 2590.6 (2453.3–2782.5) | 107.1 (104.0–110.6) | 1.9 | 0.7415 | 0.8770 |
| gaussian | rust | 8 | 224.7 (213.5–237.0) | 69.8 (67.7–74.8) | 22.3 | 0.7402 | 0.8756 |
| gaussian | numba | 8 | 296.5 (288.4–310.7) | 176.6 (173.3–188.7) | 16.9 | 0.7408 | 0.8759 |
| t(5) | rust | 1 | 815.4 (806.4–825.6) | 68.2 (66.8–70.6) | 6.1 | 1.3862 | 2.2180 |
| t(5) | numba | 1 | 1208.4 (1190.4–1237.9) | 168.4 (161.9–181.0) | 4.1 | 1.3879 | 2.2233 |
| t(5) | numpy | - | 2863.0 (2720.1–3054.5) | 104.0 (101.1–112.9) | 1.7 | 1.3822 | 2.2149 |
| t(5) | rust | 8 | 254.9 (237.5–260.9) | 71.1 (69.3–73.6) | 19.6 | 1.3862 | 2.2180 |
| t(5) | numba | 8 | 331.0 (301.0–344.0) | 158.0 (152.1–174.8) | 15.1 | 1.3879 | 2.2233 |

### BlackScholes

| model | backend | threads | simulate (ms) | var_es (ms) | M scen/s | VaR | ES |
|---|---|---|---:|---:|---:|---:|---:|
| gaussian | rust | 1 | 4758.2 (4660.2–5037.7) | 73.5 (68.4–85.5) | 1.1 | 17.2629 | 20.4629 |
| gaussian | numba | 1 | 7226.7 (7172.4–7442.9) | 198.2 (192.6–210.2) | 0.7 | 17.2495 | 20.4788 |
| gaussian | numpy | - | 12647.2 (12090.6–13785.9) | 125.7 (108.6–141.4) | 0.4 | 17.2490 | 20.4862 |
| gaussian | rust | 8 | 972.1 (926.6–1064.8) | 72.1 (67.9–89.2) | 5.1 | 17.2629 | 20.4629 |
| gaussian | numba | 8 | 1761.6 (1478.8–1901.3) | 190.3 (184.1–201.0) | 2.8 | 17.2495 | 20.4788 |
| t(5) | rust | 1 | 4969.6 (4868.3–5117.2) | 71.6 (68.4–78.6) | 1.0 | 24.9839 | 36.6982 |
| t(5) | numba | 1 | 7460.2 (7373.4–7701.4) | 193.9 (191.7–217.3) | 0.7 | 25.0348 | 34.2781 |
| t(5) | numpy | - | 13208.4 (12524.9–13788.1) | 128.7 (119.2–143.7) | 0.4 | 24.9539 | 34.4445 |
| t(5) | rust | 8 | 1010.8 (946.2–1163.9) | 71.1 (68.9–81.0) | 4.9 | 24.9839 | 36.6982 |
| t(5) | numba | 8 | 1812.9 (1679.0–1986.5) | 190.4 (182.7–222.1) | 2.8 | 25.0348 | 34.2781 |

Speed-ups of Rust over the reference implementations, from the medians above
(simulation time only, Gaussian returns; Student-t gives similar ratios):

| Portfolio | Rust 1 thread vs NumPy | Rust 1 thread vs Numba | Rust 8 threads vs NumPy | Rust 8 threads vs Numba (8 threads) |
|---|---:|---:|---:|---:|
| Linear | 2.5× | 1.4× | 8.9× | 1.2× |
| Quadratic | 3.6× | 1.5× | 11.5× | 1.3× |
| BlackScholes | 2.7× | 1.5× | 13.0× | 1.8× |

Rust's 8-thread speed-up over its own single thread is 4.9× for BlackScholes and
3.2× for Quadratic, on 4 physical cores.
