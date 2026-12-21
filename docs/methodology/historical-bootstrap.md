# Historical simulation and bootstrap

[`Historical`](../api/models.md#mcrisk.models.Historical) and
[`Bootstrap`](../api/models.md#mcrisk.models.Bootstrap) take the returns from a history
instead of a parametric distribution. This page defines the two, explains the role of the
block length, and says what the confidence intervals of VaR and ES mean for each.

!!! note "Added after 0.3.0"
    Both models need a version later than 0.3.0; see
    [Getting started](../getting-started.md) for how to install it.

## Assumptions

The history has \(T\) rows, one per period, oldest first, and \(d\) columns, one per risk
factor. Both models assume that:

- the rows are equally spaced, one per model period, with none missing: consecutive rows
  are read as consecutive in time;
- the past is representative: rows are not weighted by age;
- the returns follow the convention of the portfolio (log returns for
  `BlackScholes(returns="log")`) and add up over periods;
- positions are fixed over the horizon, as for the other models.

The average return of the history is part of the scenarios. Subtract it from the rows if it
should not count in the loss.

`exact_var` and `exact_es` raise `NotImplementedError` for both models.

## Definitions

**`Historical(returns)`** uses each observation once. With `horizon=h`, scenario \(t\) is
the window of rows \(t, \dots, t + h - 1\), with accumulated return

\[
R_t + \dots + R_{t+h-1}, \qquad t = 1, \dots, T - h + 1 .
\]

The losses come in time order and nothing is random. The history sets their number, so `n`
can be omitted.

**`Bootstrap(returns, block=b)`** draws `n` random scenarios. Each draws a start row
uniformly, takes \(b\) consecutive rows, and repeats with a new start until it has \(h\)
rows. The last block is cut short if needed, and row 1 follows row \(T\). This is the
circular block bootstrap of Politis and Romano (1992), applied to paths of \(h\) periods.

Both keep rows whole, so the dependence between risk factors within a period is that of the
data. The portfolio is applied once, to the accumulated return.

## Why circular blocks

Without the wrap, a block could start only at rows \(1\) to \(T - b + 1\). Row 1 would then
be in one possible block and a row in the middle in \(b\) of them, so both ends of the
history, including the most recent rows, would be drawn less often. With the wrap, every
row is in exactly \(b\) of the \(T\) possible blocks. Each period of a scenario is then
equally likely to be any row, and the expected accumulated return is \(h\) times the
average row.

The cost is a false join: \(b - 1\) of the \(T\) possible blocks run from the last row to
the first, two periods that were not consecutive.

## Block length

Blocks are independent of each other, so serial dependence survives only inside a block.
`block=1` draws i.i.d. rows and destroys all of it, autocorrelation as well as volatility
clustering.

A block of at least \(h\) rows covers the whole path, so all `block >= horizon` give the
same losses for a given seed. For \(h \le T\) these are the windows of `Historical`, plus
the \(h - 1\) that wrap around: \(T\) equally likely scenarios. In particular, `block` has
no effect when `horizon=1`.

The table shows the trade-off for the 10-day 99% VaR of a unit position, on Gaussian AR(1)
returns with coefficient 0.2 and daily standard deviation 1%. The exact VaR is known,
8.82%. The figures are over 1,000 simulated histories of 2,500 rows, with 200,000 bootstrap
scenarios each:

| Model | Mean VaR / exact VaR | Standard deviation across histories |
|---|---:|---:|
| `Bootstrap`, `block=1` | 0.83 | 0.03 |
| `Bootstrap`, `block=2` | 0.91 | 0.03 |
| `Bootstrap`, `block=5` | 0.97 | 0.04 |
| `Bootstrap`, `block=10` or `50` | 0.99 | 0.07 |
| `Historical` | 1.00 | 0.07 |

Short blocks miss the dependence and here understate the VaR. Long blocks have little bias
but rest on few distinct scenarios, so they vary more from one history to another. mcrisk
does not choose `block`: compare a few values up to \(h\).

## Extremes

Over one period, neither model produces a loss worse than the worst one in the history.
Over \(h\) periods `Historical` is bounded by the worst observed window, while `Bootstrap`
can repeat a bad block: for a linear book, up to \(h\) times the worst one-period loss.

In this example the history has 500 daily returns:

```python
import warnings

import numpy as np
import mcrisk as mr
from mcrisk import models, portfolios

returns = np.random.default_rng(0).standard_t(4, size=(500, 1)) * 0.01
unit = portfolios.Linear([1.0])

worst_day = mr.simulate_losses(models.Historical(returns), unit).max()
with warnings.catch_warnings():
    warnings.simplefilter("ignore", RuntimeWarning)  # overlapping windows, see below
    worst_window = mr.simulate_losses(models.Historical(returns), unit, horizon=10).max()
print(f"history: {worst_day:.1%} in a day, {worst_window:.1%} in 10 days")

for block in (1, 5, 10):
    model = models.Bootstrap(returns, block=block)
    losses = mr.simulate_losses(model, unit, 1_000_000, seed=3, horizon=10)
    print(f"block={block}: {losses.max():.1%} in 10 days")
```

```text
history: 4.6% in a day, 8.0% in 10 days
block=1: 20.8% in 10 days
block=5: 13.6% in 10 days
block=10: 8.0% in 10 days
```

## What the confidence intervals cover

The [intervals of VaR and ES](simulation-and-estimators.md#estimators) treat the losses as
independent draws from the distribution of interest. This means something different for each
model:

| Model | Losses | The interval covers |
|---|---|---|
| `Historical`, one period | the observations | the uncertainty of a finite history, if the rows are independent |
| `Historical`, several periods | overlapping windows, dependent | usually only part of that uncertainty: it is too narrow |
| `Bootstrap` | independent draws from the history | the Monte Carlo error only |

### Historical, one period

The rows are the sample, so the interval measures the uncertainty of a finite history,
provided that the rows are independent. The sample is small: at \(\alpha = 0.99\), `var`
and `es` warn below 10,000 rows, because fewer than 100 losses are expected beyond the VaR.

### Historical, several periods

Neighbouring windows share up to \(h - 1\) rows, so there is far less information than
\(T - h + 1\) independent losses would hold, and the intervals are usually too narrow. The
table gives the coverage of nominal 95% intervals for i.i.d. Gaussian rows, \(T = 4000\)
and \(\alpha = 0.95\), over 20,000 simulated histories (standard error below 0.004):

| \(h\) | VaR | ES |
|---:|---:|---:|
| 1 | 0.96 | 0.95 |
| 2 | 0.91 | 0.90 |
| 5 | 0.77 | 0.73 |
| 10 | 0.61 | 0.56 |

Positive autocorrelation makes it slightly worse: for an AR(1) with coefficient 0.3,
coverage at \(h = 10\) is 0.58 for VaR and 0.54 for ES. Strongly mean-reverting returns can
be an exception. With \(R_t = e_t - 0.9\,e_{t-1}\) and \(e_t\) i.i.d. Gaussian, for which
neighbouring windows are almost uncorrelated, coverage stays between 0.94 and 0.97 for
\(h = 2, 5, 10\). Both figures come from 10,000 histories.

`simulate_losses` issues a `RuntimeWarning` for a `Historical` model whenever \(h > 1\).

### Bootstrap

The scenarios are independent, but they are drawn from the history, not from the
distribution behind it. The interval covers the Monte Carlo error, which shrinks as `n`
grows (except at a step, see below). The error due to a short history stays, and no number
of scenarios reduces it.

For 500 histories of 1,000 i.i.d. Gaussian rows, with `horizon=10`, `block=1`,
\(\alpha = 0.99\) and \(n = 10^6\), the half-width of the VaR interval is 0.3% of the VaR,
but the estimates vary by 5% (one standard deviation) between histories. The nominal 95%
intervals contain the true VaR in about 4% of cases.

### Steps in the bootstrap distribution

Bootstrap losses take finitely many values. If \(\alpha\) falls exactly on a step of their
distribution, for example when `horizon <= block` and \(\alpha T\) is an integer, any value
between two neighbouring losses is a valid \(\alpha\)-quantile. The VaR estimate then
switches between the two from seed to seed, however large `n` is:

```python
returns = np.random.default_rng(1).standard_t(4, size=(1000, 1)) * 0.01
model = models.Bootstrap(returns)

for seed in range(4):
    var, es = mr.var_es(mr.simulate_losses(model, unit, 1_000_000, seed=seed), 0.99)
    print(round(var.value, 6), np.round(var.ci, 6), round(es.value, 4))
```

```text
0.038672 [0.038672 0.039512] 0.0541
0.039512 [0.038672 0.039512] 0.0543
0.038672 [0.038672 0.039512] 0.0538
0.039512 [0.038672 0.039512] 0.0545
```

With \(n = 10^7\) and seeds 0 to 19, the VaR is 0.038672 for 13 seeds and 0.039512 for 7,
and every interval spans the gap between them. On the `Historical` losses `var` gives the
lower value. ES has no such ambiguity and converges: it ranges from 0.05397 to 0.05421,
around the 0.05413 of `Historical`.

Tied losses make the order-statistic interval of VaR conservative, not too narrow.

## Limits

mcrisk does not implement:

- the **stationary bootstrap**, with random block lengths (Politis and Romano 1994);
- **weighted historical simulation**, where recent rows count more (Boudoukh, Richardson
  and Whitelaw 1998);
- **filtered historical simulation**, which rescales past returns to the current volatility
  (Barone-Adesi, Giannopoulos and Vosper 1999); you can rescale the rows before creating
  the model;
- an automatic choice of the block length;
- intervals that account for overlapping windows or for the uncertainty of the history.

## References

- G. Barone-Adesi, K. Giannopoulos, L. Vosper (1999). VaR without correlations for
  portfolios of derivative securities. *Journal of Futures Markets* 19(5), 583–602.
  [RePEc](https://ideas.repec.org/a/wly/jfutmk/v19y1999i5p583-602.html)
- J. Boudoukh, M. Richardson, R. Whitelaw (1998). The best of both worlds. *Risk* 11,
  64–67.
- D. N. Politis, J. P. Romano (1992). A circular block-resampling procedure for stationary
  data. In R. LePage and L. Billard (eds.), *Exploring the Limits of Bootstrap*, Wiley,
  263–270.
- D. N. Politis, J. P. Romano (1994). The stationary bootstrap. *Journal of the American
  Statistical Association* 89(428), 1303–1313.
  [doi:10.1080/01621459.1994.10476870](https://doi.org/10.1080/01621459.1994.10476870)
