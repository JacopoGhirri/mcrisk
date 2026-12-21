# mcrisk.models

A model describes the joint distribution of the `d` risk-factor returns over one
period. For help choosing one, see the [guide to models](../guide/models.md).

| Model | Returns |
|---|---|
| [`Normal`](#mcrisk.models.Normal) | Multivariate Gaussian |
| [`StudentT`](#mcrisk.models.StudentT) | Multivariate Student-t |
| [`Historical`](#mcrisk.models.Historical) | The rows of a history, replayed in order |
| [`Bootstrap`](#mcrisk.models.Bootstrap) | Blocks of rows of a history, drawn at random |
| [`Model`](#mcrisk.models.Model) | Base class of the four |

These rules hold for all four models:

- **Arrays.** Array arguments are anything `numpy.asarray` turns into a real
  numeric array: integers and floats are accepted; complex, boolean, string and
  object arrays are not. They are stored as read-only `float64` copies, so later
  changes to your array do not reach the model.
- **Immutability.** Assigning to an attribute raises
  `dataclasses.FrozenInstanceError`. To change a parameter, build a new model.
- **Equality.** `==` compares identity, not values: two models built from the same
  arrays are not equal. Compare their attributes instead.
- **Dimension.** The read-only property `dim` is the number of risk factors `d`.
  It must equal the `dim` of the portfolio.

## `mcrisk.models.Normal` { #mcrisk.models.Normal }

```text
Normal(mean, cov)
```

Multivariate Gaussian returns, \( R \sim N(\text{mean}, \text{cov}) \). The
parameters have the names used by `scipy.stats.multivariate_normal`.

**Parameters**

| Name | Type | Default | Description |
|---|---|---|---|
| `mean` | array, shape `(d,)` | required | Expected returns over one period. |
| `cov` | array, shape `(d, d)` | required | Covariance matrix of the returns over one period, symmetric positive definite. |

**Attributes**

| Name | Type | Description |
|---|---|---|
| `mean` | `float64` array, `(d,)` | As given. |
| `cov` | `float64` array, `(d, d)` | As given, symmetrized: `(cov + cov.T) / 2`. |
| `chol` | `float64` array, `(d, d)` | Lower Cholesky factor of `cov`: `chol @ chol.T` equals `cov` up to rounding. |
| `dim` | `int` | Number of risk factors `d`. |

**Raises**

| Exception | When |
|---|---|
| `TypeError` | `mean` or `cov` holds non-real values. |
| `ValueError` | `mean` is not 1-D or is empty; `cov` is not 2-D or not `(d, d)`; an entry is NaN or infinite; `cov` is not symmetric or not positive definite. |

An asymmetry up to `1e-8` times the largest absolute entry of `cov` is treated as
rounding and removed. A singular matrix, for example with two identical risk
factors, is not positive definite, but do not rely on the error to detect one: the
check is whether the Cholesky factorization succeeds, and rounding can let a
singular matrix pass.

**Example**

```python
import numpy as np
import mcrisk as mr
from mcrisk import models, portfolios

mean = np.array([0.0005, 0.0003])
cov = np.array([[4.0e-4, 1.2e-4], [1.2e-4, 2.25e-4]])

normal = models.Normal(mean, cov)
print(normal.dim)  # 2
print(normal.chol.round(4).tolist())  # [[0.02, 0.0], [0.006, 0.0137]]

try:
    models.Normal(mean, [[1.0, 2.0], [2.0, 1.0]])
except ValueError as error:
    print(error)  # cov must be positive definite
```

## `mcrisk.models.StudentT` { #mcrisk.models.StudentT }

```text
StudentT(loc, shape, df)
```

Multivariate Student-t returns, parameterized as in
`scipy.stats.multivariate_t`:

\[
R = \text{loc} + \sqrt{\text{df} / W}\, A z, \qquad
z \sim N(0, I), \quad A A^\top = \text{shape}, \quad W \sim \chi^2(\text{df}),
\]

with \( W \) independent of \( z \) and common to all risk factors.

**Parameters**

| Name | Type | Default | Description |
|---|---|---|---|
| `loc` | array, shape `(d,)` | required | Location; it is the mean of the returns. |
| `shape` | array, shape `(d, d)` | required | Shape matrix, symmetric positive definite. It is **not** the covariance. |
| `df` | real number | required | Degrees of freedom, finite and greater than 1. Lower values give heavier tails. |

**Attributes**

| Name | Type | Description |
|---|---|---|
| `loc` | `float64` array, `(d,)` | As given. |
| `shape` | `float64` array, `(d, d)` | As given, symmetrized as for `Normal`. |
| `df` | `float` | As given, converted to `float`. |
| `chol` | `float64` array, `(d, d)` | Lower Cholesky factor of `shape`. |
| `dim` | `int` | Number of risk factors `d`. |

**Raises**

| Exception | When |
|---|---|
| `TypeError` | `loc` or `shape` holds non-real values, or `df` is not a real number (a `bool` or an array is not). |
| `ValueError` | `loc` or `shape` has a wrong shape, a NaN or an infinite entry; `shape` is not symmetric or not positive definite (same tolerance as `Normal`); `df` is NaN, infinite or at most 1. |

**Notes**

- The covariance is `df / (df - 2) * shape` for `df > 2`, and infinite for
  `df <= 2`. The guide shows how to
  [match a target covariance](../guide/models.md#shape-and-covariance).
- `df > 1` is required because Expected Shortfall is infinite otherwise. For
  `df = inf` use `Normal`.
- Building a model gives no warning. [`simulate_losses`](simulation.md#mcrisk.simulate_losses)
  issues a [`TailRiskWarning`](simulation.md#mcrisk.TailRiskWarning) if the losses have
  too heavy a tail for a reliable ES estimate, which includes a `Linear` portfolio
  with `df <= 2`.

**Example**

```python
df = 5
student = models.StudentT(loc=mean, shape=cov * (df - 2) / df, df=df)
print(type(student.df).__name__, student.df)  # float 5.0
print(np.allclose(student.df / (student.df - 2) * student.shape, cov))  # True
```

## `mcrisk.models.Historical` { #mcrisk.models.Historical }

```text
Historical(returns)
```

Historical simulation: each observed row of returns is one scenario. Nothing is
random. `simulate_losses` returns the losses in time order, `T` of them for one
period.

Added after 0.3.0: see [installation](../getting-started.md).

**Parameters**

| Name | Type | Default | Description |
|---|---|---|---|
| `returns` | array, shape `(T, d)` | required | Observed returns: one row per period, oldest first, and one column per risk factor, with `T >= 2` and `d >= 1`. |

**Attributes**

| Name | Type | Description |
|---|---|---|
| `returns` | `float64` array, `(T, d)` | As given. |
| `dim` | `int` | Number of risk factors `d`. |

**Raises**

| Exception | When |
|---|---|
| `TypeError` | `returns` holds non-real values. |
| `ValueError` | `returns` is not 2-D, has fewer than two rows or no column, or has a NaN or infinite entry. |

**Notes**

- With `horizon=h`, the scenarios are the `T - h + 1` overlapping windows of `h`
  consecutive rows, each with the sum of its rows. `h` cannot exceed `T`.
- In `simulate_losses`, omit `n` or pass exactly `T - h + 1`; any other value raises
  `ValueError`. `seed` has no effect.
- Overlapping windows give dependent losses, so the confidence intervals of `var`
  and `es` are usually too narrow. `simulate_losses` issues a `RuntimeWarning` for
  `horizon > 1`.
- `exact_var` and `exact_es` raise `NotImplementedError`.
- The order of the rows and their spacing in time cannot be checked: they are
  yours to get right.

**Example**

```python
returns = [[0.01, 0.00], [-0.02, 0.01], [0.03, -0.01], [-0.01, -0.02]]
historical = models.Historical(returns)
book = portfolios.Linear([100.0, 50.0])

losses = mr.simulate_losses(historical, book)
print(losses.round(2).tolist())  # [-1.0, 1.5, -2.5, 2.0]
```

## `mcrisk.models.Bootstrap` { #mcrisk.models.Bootstrap }

```text
Bootstrap(returns, *, block=1)
```

Circular block bootstrap: random scenarios made of rows of a history. A scenario
of `h` periods draws a start row uniformly, takes `block` consecutive rows, and
repeats with a new start until it has `h` rows. The last block is cut short to fit,
and the first row follows the last one.

Added after 0.3.0: see [installation](../getting-started.md).

**Parameters**

| Name | Type | Default | Description |
|---|---|---|---|
| `returns` | array, shape `(T, d)` | required | Observed returns: one row per period, oldest first, and one column per risk factor, with `T >= 2` and `d >= 1`. |
| `block` | `int` | `1` | Number of consecutive rows per block, in `[1, T]`. Keyword-only. |

**Attributes**

| Name | Type | Description |
|---|---|---|
| `returns` | `float64` array, `(T, d)` | As given. |
| `block` | `int` | As given. |
| `dim` | `int` | Number of risk factors `d`. |

**Raises**

| Exception | When |
|---|---|
| `TypeError` | `returns` holds non-real values, or `block` is not an integer (floats are rejected, even `5.0`). |
| `ValueError` | `returns` is not 2-D, has fewer than two rows or no column, or has a NaN or infinite entry; or `block` is outside `[1, T]`. |

**Notes**

- Rows are kept whole, which preserves the dependence between risk factors.
  Serial dependence is kept only within a block, so not at all with `block=1`.
- For a given seed, every `block >= horizon` gives the same losses. In particular
  `block` has no effect for `horizon=1`.
- `simulate_losses` requires `n`.
- The confidence intervals of `var` and `es` cover the Monte Carlo error only, not
  the uncertainty that comes from a short history.
- The losses take finitely many values. When `alpha` falls exactly on a step of
  their distribution (for example `horizon=1` and `alpha * T` an integer), the VaR
  estimate switches between two neighbouring losses however large `n` is.
- `exact_var` and `exact_es` raise `NotImplementedError`.

**Example**

```python
bootstrap = models.Bootstrap(returns, block=2)
losses = mr.simulate_losses(bootstrap, book, n=100_000, seed=1, horizon=4)
print(losses.shape)  # (100000,)

try:
    models.Bootstrap(returns, block=5)
except ValueError as error:
    print(error)  # block must be in [1, 4], got 5
```

## `mcrisk.models.Model` { #mcrisk.models.Model }

```text
class Model(abc.ABC)
```

Abstract base class of the models, for `isinstance` checks and type hints. It
cannot be instantiated. Subclassing it outside mcrisk is not supported: the
simulation engine only knows the four models above.

**Attributes**

| Name | Type | Description |
|---|---|---|
| `dim` | `int` | Number of risk factors `d`. |

**Example**

```python
def describe(model: models.Model) -> str:
    return f"{type(model).__name__} model of {model.dim} risk factors"


print(describe(normal))  # Normal model of 2 risk factors
print(isinstance(bootstrap, models.Model))  # True
```
