# VaR, ES and intervals

[`simulate_losses`](../api/simulation.md#mcrisk.simulate_losses) gives an array of losses.
[`var`](../api/estimation.md#mcrisk.var), [`es`](../api/estimation.md#mcrisk.es) and
[`var_es`](../api/estimation.md#mcrisk.var_es) turn it into risk figures with a confidence
interval.

```python
import warnings

import numpy as np
import mcrisk as mr
from mcrisk import models, portfolios

model = models.StudentT(loc=[0.0005, 0.0002], shape=[[1e-4, 2e-5], [2e-5, 4e-4]], df=5)
book = portfolios.Linear([1_000_000, 500_000])

losses = mr.simulate_losses(model, book, 1_000_000, seed=42)
var, es = mr.var_es(losses, 0.99)
print(round(var.value), [round(x) for x in var.ci])  # 49239 [48978, 49511]
print(round(es.value), [round(x) for x in es.ci])  # 65115 [64632, 65598]
```

Use `var_es` when you need both: it does the common work once. The same array can be used for any
number of levels.

## Reading an Estimate

Each figure is an [`Estimate`](../api/estimation.md#mcrisk.Estimate):

| Field | Meaning |
|---|---|
| `value` | The estimate, in the units of the P&L. Positive is a loss. |
| `ci` | Its confidence interval, `(low, high)`. |
| `alpha` | The level of the risk measure. |
| `ci_level` | The level of the interval, 0.95 unless you pass `ci_level`. |
| `n` | The number of losses used. |

`alpha` and `ci_level` are unrelated. `alpha` sets which loss you ask for; `ci_level` sets how
often such an interval contains the true figure.

```python
wide = mr.var(losses, 0.99, ci_level=0.999)
print([round(x) for x in wide.ci])  # [48805, 49673]
print(f"{float(wide):.0f}")  # 49239
```

The interval of the VaR need not be centred on the estimate, because its ends are two of the losses.
That of the ES is.

## Choosing n and alpha

What matters is the expected number of losses beyond the VaR, \( n(1-\alpha) \). It sets how precise
the estimates are, and how far the interval can be trusted:

| \( n(1-\alpha) \) | Behaviour |
|---|---|
| Below 1 | `ValueError`: no loss lies beyond the VaR. |
| From 1 to below 100 | `RuntimeWarning`: the interval is unreliable. |
| 100 or more | No message. Still, aim for several hundred or more. |

The threshold of 100 is reached at:

| `alpha` | `n` |
|---:|---:|
| 0.95 | 2,000 |
| 0.975 | 4,000 |
| 0.99 | 10,000 |
| 0.999 | 100,000 |

The interval shrinks like \( 1/\sqrt{n} \): ten times narrower takes a hundred times more scenarios.

```python
for n in (10_000, 100_000, 1_000_000):
    var, es = mr.var_es(mr.simulate_losses(model, book, n, seed=42), 0.99)
    half = [(e.ci[1] - e.ci[0]) / 2 / e.value for e in (var, es)]
    print(f"{n:>9,}  VaR +/- {half[0]:.1%}  ES +/- {half[1]:.1%}")
```

```text
   10,000  VaR +/- 6.3%  ES +/- 5.6%
  100,000  VaR +/- 1.7%  ES +/- 2.3%
1,000,000  VaR +/- 0.5%  ES +/- 0.7%
```

Too few losses fail with a message that says what to change:

```python
try:
    mr.var(losses[:500], 0.999)
except ValueError as error:
    print(error)
```

```text
no loss lies beyond the VaR: n * (1 - alpha) = 0.5 must be at least 1; use more losses or a lower alpha
```

## Your own losses

The estimators take any 1-D array of real numbers: the output of another simulator, or a series of
realized losses. If you have P&L, change its sign first.

```python
pnl = np.random.default_rng(1).normal(loc=100.0, scale=1000.0, size=20_000)
print(round(mr.var(-pnl, 0.99).value))  # 2237
```

NaN and infinite values are rejected, not skipped. Remove them first if that is what you want:

```python
with_gap = np.append(-pnl, np.nan)
try:
    mr.var(with_gap, 0.99)
except ValueError as error:
    print(error)

clean = with_gap[np.isfinite(with_gap)]
print(mr.var(clean, 0.99) == mr.var(-pnl, 0.99))
```

```text
losses must be finite, got 1 NaN or infinite value(s), first losses[20000] = nan
True
```

The intervals assume independent losses. A time series of realized losses often is not independent,
because of volatility clustering, and the estimators do not check: there is no warning.

## Checking against the closed form

For a `Linear` portfolio the exact value is known, over any horizon for `Normal` returns and over one
period for `StudentT` returns:

```python
var, es = mr.var_es(losses, 0.99)
exact_var = mr.exact_var(model, book, 0.99)
exact_es = mr.exact_es(model, book, 0.99)
print(round(exact_var), var.ci[0] <= exact_var <= var.ci[1])  # 49310 True
print(round(exact_es), es.ci[0] <= exact_es <= es.ci[1])  # 65440 True
```

A 95% interval misses the exact value in about one run out of twenty, so a single miss is not an
error. If this case is all you need, skip the simulation and use
[`exact_var` and `exact_es`](../api/exact.md) directly.

## Seeds and reproducibility

Without `seed`, each call gives new losses. With a `seed`, the same call gives the same losses,
whatever the number of threads:

```python
one = mr.simulate_losses(model, book, 100_000, seed=7, threads=1)
all_cores = mr.simulate_losses(model, book, 100_000, seed=7)
print(np.array_equal(one, all_cores))  # True
```

To compare two portfolios, simulate them with the same model, `n`, `horizon` and `seed`. Both then
see the same returns, so the difference is not blurred by separate random draws:

```python
reduced = portfolios.Linear([1_000_000, 250_000])
a = mr.var(mr.simulate_losses(model, book, 100_000, seed=7), 0.99)
b = mr.var(mr.simulate_losses(model, reduced, 100_000, seed=7), 0.99)
print(round(a.value - b.value))  # 10588
print(round(mr.exact_var(model, book, 0.99) - mr.exact_var(model, reduced, 0.99)))  # 10763
```

The two estimates are then dependent, so their separate intervals do not give the error of the
difference.

A `Historical` model has no randomness, so `seed` has no effect on it.

## Threads and memory

`simulate_losses` uses all cores by default; `threads` limits it, for example when several processes
share the machine. The function of a `Custom` portfolio is called from one thread, and the estimators
run on one thread.

The losses are kept in memory, at 8 bytes per scenario: 80 MB for 10 million, 0.8 GB for 100 million.
The estimators make a temporary copy of them, so allow for at least twice that. The simulated returns
are not kept.

## What the intervals cover

The intervals measure the error of using \( n \) losses instead of infinitely many. They hold for
large \( n \) and independent losses. They do not cover:

- **the choice of model and its parameters**: a narrow interval around the VaR of the wrong model
  is still around the wrong VaR;
- **a short history**: with a `Bootstrap` model they shrink as `n` grows, but the uncertainty that
  comes from having few rows stays;
- **dependence between losses**: with a `Historical` model and `horizon > 1` they are usually too
  narrow, and `simulate_losses` warns about it;
- **an infinite tail variance**: the interval of the ES is then unreliable, see below;
- **approximations of the portfolio or of the horizon**, such as delta-gamma or
  [`sqrt_time`](../api/exact.md#mcrisk.sqrt_time).

With a `Historical` model and one period, the rows themselves are the sample. The interval then
measures the uncertainty of a finite history, provided that the rows are independent.

The derivation of the intervals is in
[Simulation and estimators](../methodology/simulation-and-estimators.md), and their behaviour on
histories in [Historical and bootstrap](../methodology/historical-bootstrap.md).

`Historical` and `Bootstrap` were added after 0.3.0: see [Getting started](../getting-started.md).

## Tail-risk warnings { #tail-risk-warnings }

Heavy-tailed returns can make the average loss beyond the VaR infinite, or finite but too erratic to
estimate well. The estimators still return a number, so `simulate_losses` checks the model and the
portfolio and issues a [`TailRiskWarning`](../api/simulation.md#mcrisk.TailRiskWarning). The standard
case is a short call under a Student-t model of log returns: the spot grows like \( e^R \), whose mean
is infinite for every `df`.

```python
stock = models.StudentT(loc=[0.0], shape=[[1e-4]], df=5)
short_call = portfolios.BlackScholes(
    spot=[100.0], strike=[105.0], vol=0.2, rate=0.02, expiry=0.5, kind="call", quantity=[-1.0]
)
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    losses = mr.simulate_losses(stock, short_call, 100_000, seed=42)
print(caught[0].message)
```

```text
the loss of this BlackScholes portfolio under a StudentT(df=5) model has an infinite mean beyond the VaR, so Expected Shortfall is infinite and its estimates do not converge; VaR is not affected
```

What to do:

- Report the VaR, which is a quantile and is not affected.
- If you need the ES, change what makes it unreliable: use another model, or a book whose loss is
  bounded, for example with the short call covered by a long one on the same factor.
- If the message speaks of infinite variance, the ES is finite, but its estimate converges slowly
  and its interval should not be used.

There is no such check for a `Custom` portfolio, whose payoff is unknown to mcrisk.

In a batch job, turn the warning into an error so that it is not lost in a log:

```python
with warnings.catch_warnings():
    warnings.simplefilter("error", mr.TailRiskWarning)
    try:
        mr.simulate_losses(stock, short_call, 100_000, seed=42)
    except mr.TailRiskWarning:
        print("no reliable ES for this book")  # no reliable ES for this book
```

If you only use the VaR, silence it:

```python
with warnings.catch_warnings():
    warnings.simplefilter("ignore", mr.TailRiskWarning)
    losses = mr.simulate_losses(stock, short_call, 100_000, seed=42)
print(round(mr.var(losses, 0.99).value, 2))  # 1.55
```

The same works for the `RuntimeWarning` of a small tail or of overlapping windows.
