# Models

A model is the joint distribution of the returns of `d` risk factors over **one
period**. The period is whatever your data uses: with daily returns, one period is
one day. A [portfolio](portfolios.md) turns those returns into a loss, and the
`horizon` argument of `simulate_losses` adds up several periods (see
[Horizons](horizons.md)).

## Choosing a model

| | `Normal` | `StudentT` | `Historical` | `Bootstrap` |
|---|---|---|---|---|
| Input | mean, covariance | location, shape, `df` | past returns | past returns, `block` |
| Random? | yes | yes | no | yes |
| Tails | thin | heavy, set by `df` | those of the data | those of the data |
| Serial dependence | none | none | kept | kept within a block |
| Closed form (`Linear` only) | any horizon | one period | no | no |
| Needs `n`? | yes | yes | no | yes |

- **`Normal`**: the simplest, with a closed form to check against. It usually
  understates extreme losses, because most financial returns have heavier tails.
- **`StudentT`**: heavy tails and joint extremes, with one extra parameter. All
  risk factors share the same `df`.
- **`Historical`**: no distribution to assume, but no scenario outside the data
  either, and few observations in the tail.
- **`Bootstrap`**: horizons of several periods from a history, with as many
  scenarios as you ask for. More scenarios do not add information about the tail:
  that is limited by the history.

No model estimates its parameters or reweights the data. You supply the inputs, and
the results are only as good as they are.

The examples below use a synthetic history of 1500 daily returns of three risk
factors, with calm and turbulent spells of 50 days, and a linear book with the
amount held in each.

```python
import warnings

import numpy as np
import mcrisk as mr
from mcrisk import models, portfolios

rng = np.random.default_rng(0)
correlation = np.array([[1.0, 0.5, 0.2], [0.5, 1.0, 0.3], [0.2, 0.3, 1.0]])
daily_vol = np.array([0.010, 0.014, 0.008])
spells = np.repeat(np.tile([0.6, 1.5], 15), 50)  # volatility multiplier of each day
shocks = rng.standard_normal((1500, 3)) @ np.linalg.cholesky(correlation).T
returns = 0.0003 + spells[:, None] * daily_vol * shocks  # shape (1500, 3), oldest first

book = portfolios.Linear([500_000, 300_000, 200_000])
```

## Normal

[`Normal(mean, cov)`](../api/models.md#mcrisk.models.Normal) takes the expected
returns and their covariance matrix, both per period. From an array of returns with
one row per period:

```python
mean = returns.mean(axis=0)
cov = np.cov(returns, rowvar=False)  # rowvar=False: the columns are the variables

normal = models.Normal(mean, cov)
losses = mr.simulate_losses(normal, book, n=1_000_000, seed=1)
print(round(mr.var(losses, 0.99).value))  # 22168
print(round(mr.exact_var(normal, book, 0.99)))  # 22180
```

Two things to watch:

- `cov` must be positive definite. A sample covariance is singular when there are
  no more rows than risk factors, or when one factor is a combination of others.
  Rounding can let such a matrix pass the check, so test
  `np.linalg.matrix_rank(cov)` if in doubt.
- With a single risk factor `np.cov` returns a scalar array; wrap it in
  `np.atleast_2d`.

The sample mean of a short history is a noisy estimate of the expected return. For
short horizons it is common to set it to zero: `np.zeros(3)`.

## Student-t

[`StudentT(loc, shape, df)`](../api/models.md#mcrisk.models.StudentT) has heavier
tails than the Gaussian: the lower `df`, the heavier. A single random factor scales
all the returns of a period, so large moves tend to come together, even between
uncorrelated risk factors.

### Shape and covariance

The `shape` matrix is not the covariance. For `df > 2`,

\[
\text{cov} = \frac{\text{df}}{\text{df} - 2}\,\text{shape}
\qquad\Longleftrightarrow\qquad
\text{shape} = \frac{\text{df} - 2}{\text{df}}\,\text{cov}.
\]

To give the model a target covariance, such as a sample covariance, rescale it:

```python
df = 5
student = models.StudentT(loc=mean, shape=cov * (df - 2) / df, df=df)
unscaled = models.StudentT(loc=mean, shape=cov, df=df)  # covariance is 5/3 of cov

for name, model in [("Normal", normal), ("StudentT", student), ("unscaled", unscaled)]:
    print(f"{name:9}{mr.exact_var(model, book, 0.99):8.0f}{mr.exact_es(model, book, 0.99):8.0f}")
```

```text
Normal      22180   25423
StudentT    24861   32923
unscaled    32120   42528
```

With equal covariance, the Student-t raises VaR moderately and ES more. Passing the
covariance as `shape` inflates every volatility by
\( \sqrt{\text{df}/(\text{df}-2)} \), here 29%.

### Choosing df

mcrisk does not estimate `df`. One option is a univariate fit to the past returns
of the book, for example with `scipy.stats.t.fit`: under this model, the return of
a linear book is Student-t with the same `df`. The estimate
is uncertain because few observations lie in the tail, so compare a few values.

`df` must be above 1. With `df <= 2` the covariance is infinite, and the ES of a
linear book is finite but its estimate converges slowly. Non-linear books can need
more: `simulate_losses` issues a
[`TailRiskWarning`](../api/simulation.md#mcrisk.TailRiskWarning) when ES cannot be
estimated reliably. See [Non-linear portfolios](../methodology/non-linear.md).

Over several periods, each period gets its own mixing variable and the sum is no
longer Student-t. See [Multi-period losses](../methodology/multi-period.md).

## Data for Historical and Bootstrap

Both take one array of past returns, of shape `(T, d)`. mcrisk checks that it is 2-D,
finite and has at least two rows. The rest is up to you:

- **Oldest row first.** Consecutive rows are read as consecutive in time.
- **Equally spaced rows**, one per model period, with no gaps. Daily returns with
  `horizon=5` give a five-day loss. NaN values are rejected; if you drop a row, its
  neighbours become consecutive.
- **All risk factors in the same row** must refer to the same period.
- **The convention of the portfolio.** The default `BlackScholes` book expects log
  returns, and `Linear` P&L per unit of weight: with weights in currency, simple
  returns. Returns are added over the horizon, not compounded.
- **A representative past.** Rows are not weighted by age or rescaled to current
  volatility. You can rescale them before you build the model.

The average return of the history is part of the scenarios. Subtract it if it should
not count: `returns - returns.mean(axis=0)`.

From prices, oldest first, with one column per risk factor:

```python
prices = 100 * np.exp(np.cumsum(returns, axis=0))
log_returns = np.diff(np.log(prices), axis=0)
simple_returns = prices[1:] / prices[:-1] - 1
print(log_returns.shape)  # (1499, 3)
```

## Historical

[`Historical(returns)`](../api/models.md#mcrisk.models.Historical) applies the
portfolio to each row, in time order. The history sets the number of losses, so
omit `n`. (Added after 0.3.0: see [Getting started](../getting-started.md).)

```python
historical = models.Historical(returns)
losses = mr.simulate_losses(historical, book)
print(losses.shape)  # (1500,)
print(losses.argmax(), round(losses.max()))  # 353 40036

value_at_risk = mr.var(losses, 0.95)
print(round(value_at_risk.value), [round(x) for x in value_at_risk.ci])  # 16034 [14210, 18221]
```

Because the losses are in time order, `losses.argmax()` is the row of the worst day.

- The worst one-period loss is the worst in the history.
- The tail holds few observations: 1500 rows leave 75 losses beyond the 95% VaR and
  15 beyond the 99% VaR. `var` and `es` warn when fewer than 100 are expected, as in
  this example.
- The confidence interval treats the rows as independent draws.

With `horizon=h` the scenarios are the `T - h + 1` overlapping windows of `h` rows.
Overlapping losses are dependent, so the intervals are usually too narrow, and
`simulate_losses` issues a `RuntimeWarning`:

```python
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    ten_day = mr.simulate_losses(historical, book, horizon=10)
print(ten_day.shape, caught[0].category.__name__)  # (1491,) RuntimeWarning
```

## Bootstrap

[`Bootstrap(returns, block=b)`](../api/models.md#mcrisk.models.Bootstrap) draws random
scenarios, each made of blocks of `b` consecutive rows. Whole rows are drawn, so the
dependence between risk factors is that of the data. (Added after 0.3.0: see
[Getting started](../getting-started.md).)

```python
for block in (1, 2, 5, 10):
    model = models.Bootstrap(returns, block=block)
    losses = mr.simulate_losses(model, book, n=1_000_000, seed=1, horizon=10)
    print(f"block={block:<3}{mr.var(losses, 0.99).value:8.0f}")
```

```text
block=1     70899
block=2     73662
block=5     74325
block=10    75816
```

The confidence intervals cover the Monte Carlo error only. They shrink as `n` grows,
but the error due to a short history stays.

### Choosing block

- For `horizon=1`, `block` has no effect.
- `block=1` (the default) draws the periods independently. Use it if you believe that
  returns have no serial dependence. It destroys autocorrelation and volatility
  clustering, which is why it gives the lowest VaR in the example above.
- Longer blocks keep more of the dependence, but rest on fewer distinct scenarios, so
  the result depends more on the particular history.
- `block >= horizon` makes each scenario a single block. All such values give the
  same losses for a given seed, so there is no reason to go beyond `horizon`.

mcrisk does not choose `block`. Compare a few values from 1 to `horizon`, as above: if
the results differ, serial dependence may matter for your data. The bias and
variability of each choice, and what the intervals cover, are measured in
[Historical and bootstrap](../methodology/historical-bootstrap.md).
