---
hide:
  - navigation
---

# mcrisk

**Fast Monte Carlo Value-at-Risk and Expected Shortfall, powered by Rust.**

mcrisk simulates portfolio losses and estimates Value-at-Risk (VaR) and Expected
Shortfall (ES) with confidence intervals. The engine is written in Rust and runs on
all cores; the interface is Python and NumPy.

```python
import numpy as np
import mcrisk as mr
from mcrisk import models, portfolios

model = models.StudentT(loc=[0.0, 0.0], shape=np.diag([0.0001, 0.0004]), df=5)
book = portfolios.Linear(weights=[100.0, -50.0])

losses = mr.simulate_losses(model, book, 1_000_000, seed=42)
var, es = mr.var_es(losses, 0.99)
print(f"VaR {var.value:.2f}, 95% interval {var.ci[0]:.2f} to {var.ci[1]:.2f}")
print(f"ES  {es.value:.2f}, 95% interval {es.ci[0]:.2f} to {es.ci[1]:.2f}")
```

```text
VaR 4.76, 95% interval 4.74 to 4.79
ES  6.32, 95% interval 6.27 to 6.37
```

## How it fits together

A calculation has three steps, and each can change without touching the others:

1. A **[model](guide/models.md)** describes the returns of the risk factors over one
   period: Gaussian, Student-t, or taken from a history of returns.
2. A **[portfolio](guide/portfolios.md)** turns those returns into a loss: linear,
   delta-gamma, Black-Scholes options, terminal payoffs, or your own function.
3. [`simulate_losses`](api/simulation.md) draws the losses, over one or
   [several periods](guide/horizons.md), and [`var`, `es` and `var_es`](guide/estimation.md)
   estimate the risk with a confidence interval.

Losses are minus the P&L: **positive values are losses**, everywhere in mcrisk.

## Why mcrisk

- **Fast**: 2.5 times faster than vectorized NumPy on one thread for a linear
  portfolio, 8.9 times on eight threads ([benchmarks](benchmarks.md)).
- **Reproducible**: a given seed gives identical results whatever the thread count.
- **Checked**: for a linear portfolio under Gaussian or Student-t returns, one-period estimates can be
  compared with their [closed form](api/exact.md). The test suite also covers
  interval coverage and agreement with independent NumPy and Numba implementations.
- **Strict about inputs**: NaN values, wrong shapes and out-of-range parameters raise
  an error naming the argument, instead of giving NaN results.

## Where to go next

- [Getting started](getting-started.md): install mcrisk and run a first calculation.
- **User guide**: [models](guide/models.md), [portfolios](guide/portfolios.md),
  [horizons](guide/horizons.md), [estimates and intervals](guide/estimation.md).
- **Methodology**: the [estimators](methodology/simulation-and-estimators.md),
  [multi-period losses](methodology/multi-period.md),
  [non-linear portfolios](methodology/non-linear.md) and
  [historical models](methodology/historical-bootstrap.md).
- [API reference](api/index.md): every public class and function.

## Limitations

- Positions are fixed over the horizon: no rebalancing.
- Gaussian and Student-t periods are independent and identically distributed: no
  volatility clustering.
- `Historical` and `Bootstrap` do not weight rows by age or rescale them to current
  volatility.
- Options are European, with constant volatility and rate: no volatility or rate risk.
- Confidence intervals are asymptotic, assume independent losses, and cover sampling
  error only, not the choice of model.
- Losses are held in memory: 8 bytes per scenario.

mcrisk is an early release (0.x), published under the
[MIT license](https://github.com/JacopoGhirri/mcrisk/blob/main/LICENSE).
