# Getting started

## Installation

```sh
pip install mcrisk
```

mcrisk needs Python 3.11 or later; NumPy and SciPy are installed with it. Prebuilt wheels
cover Linux with glibc (x86_64, aarch64), macOS (Intel, Apple Silicon) and Windows (x64). On other
platforms pip builds mcrisk from source, which needs a
[Rust toolchain](https://rustup.rs) (1.85 or later).

This site documents the development version. Features marked "Added after 0.3.0" are not
in release 0.3.0. If your installed version lacks them, install from the repository, which
also needs the Rust toolchain:

```sh
pip install "mcrisk @ git+https://github.com/JacopoGhirri/mcrisk"
```

## A first calculation

Take three risk factors with Student-t daily returns, and a fixed position in each.

```python
import numpy as np
import mcrisk as mr
from mcrisk import models, portfolios

model = models.StudentT(
    loc=[0.0005, 0.0003, 0.0],  # expected daily returns
    shape=np.diag([0.01, 0.015, 0.02]) ** 2,  # dispersion matrix
    df=5,  # degrees of freedom: smaller means heavier tails
)
book = portfolios.Linear(weights=[1000.0, -500.0, 2000.0])  # value held; negative is short

losses = mr.simulate_losses(model, book, 1_000_000, seed=42)
print(losses.shape)  # (1000000,)
```

`losses` is a NumPy array with one loss per scenario. Positive values are losses, in the
currency of the weights. Estimate the 99% VaR and ES from it:

```python
var, es = mr.var_es(losses, 0.99)
print(round(var.value, 2), [round(x, 2) for x in var.ci])  # 140.66 [139.93, 141.44]
print(round(es.value, 2), [round(x, 2) for x in es.ci])  # 186.09 [184.7, 187.49]
```

Each result is an [`Estimate`](api/estimation.md#mcrisk.Estimate), with the point estimate in
`value` and its confidence interval (95% by default) in `ci`.

## Check it against the closed form

Over one period, a linear portfolio under Gaussian or Student-t returns has an exact answer:

```python
print(round(mr.exact_var(model, book, 0.99), 2))  # 140.67
print(round(mr.exact_es(model, book, 0.99), 2))  # 186.24
```

Other combinations have no closed form in mcrisk, and simulation is the way to go.

## Look further ahead

`horizon` sets the number of periods over which the loss accumulates. With a daily model,
`horizon=5` gives weekly losses:

```python
weekly = mr.simulate_losses(model, book, 1_000_000, seed=42, horizon=5)
print(round(mr.var(weekly, 0.99).value, 2))  # 293.06
```

## Change the portfolio

The same calls work for options. This book holds 10 calls and is short 20 puts, on two
underlyings, revalued with Black-Scholes after 10 trading days:

```python
options = portfolios.BlackScholes(
    spot=[100.0, 50.0],
    strike=[105.0, 48.0],
    vol=[0.25, 0.30],  # annualized
    rate=0.02,
    expiry=0.5,  # years
    kind=["call", "put"],
    quantity=[10, -20],
)
daily = models.Normal(mean=[0.0, 0.0], cov=np.diag([0.015, 0.02]) ** 2)  # log returns

losses = mr.simulate_losses(daily, options, 1_000_000, seed=42, horizon=10)
print(round(mr.var(losses, 0.99).value, 2))  # 77.17
```

## Change the model

A history of returns can replace the distribution, either replayed row by row or
resampled. Rows are periods, oldest first; columns are risk factors.

!!! note "Added after 0.3.0"
    `Historical` and `Bootstrap` need the [development version](#installation) if your
    installed release does not have them.

```python
rng = np.random.default_rng(0)
history = rng.standard_t(4, size=(2500, 3)) * 0.01  # replace with your own returns

replayed = mr.simulate_losses(models.Historical(history), book)  # one loss per row
print(len(replayed), round(mr.var(replayed, 0.95).value, 2))  # 2500 48.76

resampled = models.Bootstrap(history, block=5)  # blocks of 5 consecutive days
losses = mr.simulate_losses(resampled, book, 1_000_000, seed=42, horizon=10)
print(round(mr.var(losses, 0.99).value, 2))  # 243.52
```

## Next steps

- [Choose a model](guide/models.md) and [a portfolio](guide/portfolios.md).
- [Read the estimates and their intervals](guide/estimation.md), including how many
  scenarios to use.
- [Work with longer horizons](guide/horizons.md).
