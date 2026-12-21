# Horizons

A model describes returns over one period, for example a day. To get the loss over several periods,
pass `horizon` to [`simulate_losses`](../api/simulation.md#mcrisk.simulate_losses):

```python
import warnings

import numpy as np
import mcrisk as mr
from mcrisk import models, portfolios

daily = models.Normal(mean=[0.0005, 0.0002], cov=[[1e-4, 2e-5], [2e-5, 4e-4]])
book = portfolios.Linear([1_000_000, 500_000])

ten_day = mr.simulate_losses(daily, book, 1_000_000, seed=42, horizon=10)
print(round(mr.var(ten_day, 0.99).value))  # 103016
```

The horizon is a number of model periods. With daily returns, `horizon=5` is a trading week; with
weekly returns, it is five weeks.

## What is accumulated

Each scenario is a path of \( h \) periods. mcrisk adds their returns and applies the portfolio once,
to the sum:

\[
L = -\mathrm{P\&L}(R_1 + R_2 + \dots + R_h).
\]

This rests on two assumptions:

- **Positions are fixed.** Nothing is rebalanced or hedged during the horizon.
- **Returns add up.** Nothing compounds. This is right for price changes, for returns on a constant
  notional, and for log returns when the portfolio takes log returns, as `BlackScholes` does by
  default. For compounded percentage returns it is an approximation.

For a [`Linear`](../api/portfolios.md#mcrisk.portfolios.Linear) portfolio the result is the sum of
the per-period losses. For a non-linear portfolio it is not: the payoff depends on where the risk
factors end, not on the path.

## What each model does

| Model | Periods of a scenario | `Linear` portfolio over \( h > 1 \) periods |
|---|---|---|
| `Normal` | Independent | Gaussian loss: closed form available |
| `StudentT` | Independent | Loss not Student-t: simulation only |
| `Historical` | Consecutive rows of the history | One loss per overlapping window |
| `Bootstrap` | Random blocks of consecutive rows | Simulation only |

### Normal

The sum of \( h \) independent \( N(\mu, \Sigma) \) returns is \( N(h\mu, h\Sigma) \). mcrisk draws it
in one step, so a long horizon costs no more than one period. With a `Linear` portfolio the closed
forms take a `horizon` too:

```python
print(round(mr.exact_var(daily, book, 0.99, horizon=10)))  # 103115
print(round(mr.exact_es(daily, book, 0.99, horizon=10)))  # 119010
```

### StudentT

Each period has its own shock, so the far tails of the sum stay as heavy as those of one period while
its centre moves toward the Gaussian. The sum is not Student-t, and
[`exact_var`](../api/exact.md#mcrisk.exact_var) raises `NotImplementedError` for `horizon > 1`.
Simulate instead:

```python
heavy = models.StudentT(loc=[0.0, 0.0], shape=[[1e-4, 2e-5], [2e-5, 4e-4]], df=5)
losses = mr.simulate_losses(heavy, book, 1_000_000, seed=42, horizon=10)
var = mr.var(losses, 0.99)
print(round(var.value), [round(x) for x in var.ci])  # 144853 [144338, 145343]
```

The periods are drawn one by one, so the simulation time grows with the horizon.

### Historical

!!! note "Added after 0.3.0"
    `Historical` and `Bootstrap` need the development version: see
    [Getting started](../getting-started.md).

The scenarios are the overlapping windows of \( h \) consecutive rows of the history: rows 1 to
\( h \), rows 2 to \( h+1 \), and so on. A history of \( T \) rows gives \( T - h + 1 \) losses, in
time order. The rows must therefore be consecutive periods, oldest first.

```python
rng = np.random.default_rng(0)
history = rng.standard_t(4, size=(2500, 2)) * 0.01  # stand-in for 2500 days of returns

with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    losses = mr.simulate_losses(models.Historical(history), book, horizon=10)

print(losses.size)  # 2491
print(caught[0].message)
```

```text
a Historical model with horizon=10 uses overlapping windows of its history: the losses are dependent, so the confidence intervals of var and es are usually too narrow
```

Neighbouring windows share up to \( h - 1 \) rows, so the losses are dependent and the confidence
intervals of `var` and `es` are usually too narrow, severely so for a long horizon. mcrisk does not
correct for this. [Historical and bootstrap](../methodology/historical-bootstrap.md) measures the
effect.

### Bootstrap

Each scenario joins random blocks of `block` consecutive rows until it has \( h \) of them. After the last row of the history comes the first.
`block` decides how much of the dependence between periods is kept:

- `block=1` draws the periods independently, and loses volatility clustering and autocorrelation;
- `block=b` keeps the dependence inside each block of \( b \) periods;
- any `block` of at least `horizon` gives the same losses: the path is a single block.

```python
for block in (1, 5, 10):
    model = models.Bootstrap(history, block=block)
    losses = mr.simulate_losses(model, book, 100_000, seed=42, horizon=10)
    print(block, round(mr.var(losses, 0.99).value))
```

```text
1 119528
5 126141
10 135270
```

The rows of this stand-in history are independent, so the differences are not due to dependence
between days. They are sampling noise: longer blocks rest on fewer distinct scenarios, only 2500 with
`block=10`, and their VaR varies more from one history to another. On real returns, compare a few
values of `block` up to the horizon.

## Options

A [`BlackScholes`](../api/portfolios.md#mcrisk.portfolios.BlackScholes) book is revalued at the
horizon: the spot moves by the accumulated return, and `horizon * period` years are taken off the
time to maturity. `period` is the length of one model period in years, `1/252` by default. Set it if
your returns are not daily, for example `period=1/52` for weekly returns.

```python
stock = models.Normal(mean=[0.0], cov=[[0.0126**2]])  # daily log returns, about 20% a year
call = portfolios.BlackScholes(
    spot=[100.0], strike=[100.0], vol=0.2, rate=0.02, expiry=0.25, kind="call", quantity=[1000.0]
)
one_day = mr.var(mr.simulate_losses(stock, call, 1_000_000, seed=42), 0.99)
for h in (5, 21, 42):
    losses = mr.simulate_losses(stock, call, 1_000_000, seed=42, horizon=h)
    var = mr.var(losses, 0.99)
    print(f"{h:>2} days: simulated {var.value:.0f}, sqrt_time {mr.sqrt_time(one_day, h).value:.0f}")
```

```text
 5 days: simulated 2758, sqrt_time 3187
21 days: simulated 4057, sqrt_time 6532
42 days: simulated 4231, sqrt_time 9238
```

A long call cannot lose more than its value today, here 4232. Square-root-of-time scaling ignores
that limit.

An option that expires before the horizon is worth its intrinsic value at the spot of the horizon,
not at the spot of its expiry date. Keep the horizon within the shortest maturity.

## When the square-root-of-time rule is acceptable { #sqrt-time }

[`sqrt_time`](../api/exact.md#mcrisk.sqrt_time) multiplies a one-period VaR or ES by
\( \sqrt{h} \). It is exact if the portfolio is linear and its losses are i.i.d. Gaussian with zero
mean. Here it is compared with the 10-period VaR, in closed form for the Gaussian models and
simulated for the Student-t ones:

```python
unit = portfolios.Linear([1.0])
h = 10
cases = {
    "Normal, zero mean": models.Normal([0.0], [[1e-4]]),
    "Normal, mean 0.1%": models.Normal([0.001], [[1e-4]]),
    "StudentT, df=5": models.StudentT([0.0], [[1e-4]], df=5),
    "StudentT, df=3": models.StudentT([0.0], [[1e-4]], df=3),
}
for name, model in cases.items():
    for alpha in (0.99, 0.999):
        scaled = mr.sqrt_time(mr.exact_var(model, unit, alpha), h)
        if isinstance(model, models.Normal):
            actual = mr.exact_var(model, unit, alpha, horizon=h)
        else:
            losses = mr.simulate_losses(model, unit, 1_000_000, seed=42, horizon=h)
            actual = mr.var(losses, alpha).value
        error = scaled / actual - 1
        print(f"{name:17}  {alpha:<5}  actual {actual:.4f}  scaled {scaled:.4f}  {error:+.1%}")
```

```text
Normal, zero mean  0.99   actual 0.0736  scaled 0.0736  +0.0%
Normal, zero mean  0.999  actual 0.0977  scaled 0.0977  +0.0%
Normal, mean 0.1%  0.99   actual 0.0636  scaled 0.0704  +10.8%
Normal, mean 0.1%  0.999  actual 0.0877  scaled 0.0946  +7.8%
StudentT, df=5     0.99   actual 0.0973  scaled 0.1064  +9.4%
StudentT, df=5     0.999  actual 0.1395  scaled 0.1864  +33.6%
StudentT, df=3     0.99   actual 0.1343  scaled 0.1436  +6.9%
StudentT, df=3     0.999  actual 0.2460  scaled 0.3230  +31.3%
```

- **Zero-mean Gaussian**: exact.
- **Non-zero mean**: the mean grows like \( h \), not \( \sqrt{h} \). The error grows with the
  horizon and with the ratio of mean to volatility. A positive expected P&L makes the rule
  overstate the risk, a negative one understate it.
- **Heavy tails**: extreme days are diluted over the horizon, so the rule overstates the VaR here,
  more so at the higher level.

The rule is therefore acceptable for a linear book whose returns are close to Gaussian and
independent, with a mean that is negligible next to the volatility over the horizon. Do not use it
for a non-linear portfolio. When in doubt, simulate with `horizon`.

The interval of a scaled `Estimate` covers only the Monte Carlo error of the one-period figure, not
the error of the rule. The proof that a sum of independent Student-t periods is not Student-t is in
[Multi-period losses](../methodology/multi-period.md).
