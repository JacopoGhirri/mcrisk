# Benchmarks

Simulation time for 5,000,000 scenarios with 10 risk factors and Gaussian returns, in
milliseconds (median), measured with mcrisk 0.3.0:

| Portfolio | mcrisk, 1 thread | Numba, 1 thread | NumPy | mcrisk, 8 threads | Numba, 8 threads |
|---|---:|---:|---:|---:|---:|
| `Linear` | **482** | 653 | 1207 | **136** | 160 |
| `Quadratic` | **711** | 1036 | 2591 | **225** | 297 |
| `BlackScholes` | **4758** | 7227 | 12647 | **972** | 1762 |

Speed-up of mcrisk over the reference implementations:

| Portfolio | 1 thread vs NumPy | 1 thread vs Numba | 8 threads vs NumPy | 8 threads vs Numba (8 threads) |
|---|---:|---:|---:|---:|
| `Linear` | 2.5× | 1.4× | 8.9× | 1.2× |
| `Quadratic` | 3.6× | 1.5× | 11.5× | 1.3× |
| `BlackScholes` | 2.7× | 1.5× | 13.0× | 1.8× |

Student-t returns give similar ratios. Estimating VaR and ES from 5,000,000 losses takes
about 70 ms with mcrisk, about 115 ms with NumPy and about 160 ms with Numba.
A `Custom` portfolio runs at the speed of your Python function.

## Method

- **Machine**: AMD Ryzen 5 7520U (4 cores, 8 threads, 15 W laptop), Linux under WSL2,
  Python 3.14.
- **Rounds**: each round runs every case once, in shuffled order, so that thermal drift
  affects all cases alike. `Linear` has 500 timed rounds, the others 30.
- **References**: the NumPy and Numba rows are implementations of the same algorithms, in
  [`benchmarks/reference/`](https://github.com/JacopoGhirri/mcrisk/tree/main/benchmarks/reference).
  They are not part of the package. NumPy's random generator uses one thread; its matrix
  products may use a multithreaded BLAS.

Results depend on the machine. The full tables, with interquartile ranges, Student-t
returns and accuracy checks, are in
[`benchmarks/RESULTS.md`](https://github.com/JacopoGhirri/mcrisk/blob/main/benchmarks/RESULTS.md).

## Reproduce

From a clone of the repository, with the development dependencies installed:

```sh
python benchmarks/bench.py --n 5000000 --repeat 500
python benchmarks/bench.py --portfolio quadratic --n 5000000 --repeat 30
python benchmarks/bench.py --portfolio black_scholes --n 5000000 --repeat 30
```
