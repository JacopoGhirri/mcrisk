# Estimation

These functions estimate VaR and Expected Shortfall (ES) from an array of losses, with a
confidence interval. The array can come from
[`simulate_losses`](simulation.md#mcrisk.simulate_losses) or from anywhere else. Positive values are
losses.

## `mcrisk.var` { #mcrisk.var }

```text
var(losses, alpha, *, ci_level=0.95) -> Estimate
```

Estimate the Value-at-Risk of `losses` at level `alpha`. The estimate is the empirical quantile
\( L_{(\lceil n\alpha \rceil)} \), the \( \lceil n\alpha \rceil \)-th smallest loss.

**Parameters**

| Name | Type | Default | Description |
|---|---|---|---|
| `losses` | array-like | required | 1-D array of at least 2 real, finite losses. Not modified. |
| `alpha` | `float` | required | Level of the VaR, in (0, 1), e.g. `0.99`. |
| `ci_level` | `float` | `0.95` | Confidence level of the interval, in (0, 1). |

**Returns**

An [`Estimate`](#mcrisk.Estimate). The ends of its interval are two of the losses, whose ranks come
from the normal approximation to the \( \mathrm{Binomial}(n, \alpha) \) number of losses below the
true VaR. It holds for any distribution of the losses, but assumes that they are independent.

**Raises**

| Exception | When |
|---|---|
| `TypeError` | `losses` holds values that are not real numbers (complex, bool, strings), or `alpha` or `ci_level` is not a real number. |
| `ValueError` | `losses` is not 1-D, has fewer than 2 values, or has a NaN or infinite value; `alpha` or `ci_level` is outside (0, 1); or no loss lies beyond the VaR, i.e. `n * (1 - alpha) < 1`. |

**Warns**

| Warning | When |
|---|---|
| `RuntimeWarning` | `n * (1 - alpha) < 100`: too few losses beyond the VaR for a reliable interval. |

The cost is \( O(n) \): the losses are selected, not fully sorted.

**Example**

```python
import numpy as np
import mcrisk as mr

losses = np.random.default_rng(0).standard_normal(100_000)

var = mr.var(losses, 0.99)
print(round(var.value, 3))  # 2.333
print([round(x, 3) for x in var.ci])  # [2.31, 2.355]
```

The exact value, the 99% quantile of a standard normal, is 2.326.

## `mcrisk.es` { #mcrisk.es }

```text
es(losses, alpha, *, ci_level=0.95) -> Estimate
```

Estimate the Expected Shortfall of `losses` at level `alpha`, the average loss beyond the VaR. With
\( \widehat{\mathrm{VaR}} \) the estimate of [`var`](#mcrisk.var), the estimator is

\[
\widehat{\mathrm{ES}} = \widehat{\mathrm{VaR}}
+ \frac{1}{1-\alpha} \cdot \frac{1}{n} \sum_{i=1}^{n} \max(L_i - \widehat{\mathrm{VaR}}, 0).
\]

**Parameters**

| Name | Type | Default | Description |
|---|---|---|---|
| `losses` | array-like | required | As for [`var`](#mcrisk.var). |
| `alpha` | `float` | required | Level of the ES, in (0, 1), e.g. `0.975`. |
| `ci_level` | `float` | `0.95` | Confidence level of the interval, in (0, 1). |

**Returns**

An [`Estimate`](#mcrisk.Estimate). Its interval is a normal approximation to the mean in the formula,
symmetric around the estimate. It assumes independent losses with a finite tail variance: for
Student-t losses, `df > 2`.

**Raises**

As for [`var`](#mcrisk.var), and also `ValueError` if the estimate or its interval overflows.

**Warns**

As for [`var`](#mcrisk.var). `es` sees only the numbers, so it cannot tell that the tail variance is
infinite: that warning comes from `simulate_losses`
(see [`TailRiskWarning`](simulation.md#mcrisk.TailRiskWarning)).

**Example**

```python
es = mr.es(losses, 0.99)
print(round(es.value, 3))  # 2.676
print([round(x, 3) for x in es.ci])  # [2.646, 2.705]
```

The exact value is 2.665.

## `mcrisk.var_es` { #mcrisk.var_es }

```text
var_es(losses, alpha, *, ci_level=0.95) -> tuple[Estimate, Estimate]
```

Estimate VaR and ES at the same level. The result equals
`(var(losses, alpha), es(losses, alpha))`, but the work common to both is done once, so it is
cheaper than the two calls.

**Parameters**

| Name | Type | Default | Description |
|---|---|---|---|
| `losses` | array-like | required | As for [`var`](#mcrisk.var). |
| `alpha` | `float` | required | Level of both measures, in (0, 1). |
| `ci_level` | `float` | `0.95` | Confidence level of each interval, in (0, 1), not of the two jointly. |

**Returns**

A tuple `(var, es)` of [`Estimate`](#mcrisk.Estimate).

**Raises** and **Warns**

As for [`es`](#mcrisk.es).

**Example**

```python
var, es = mr.var_es(losses, 0.99, ci_level=0.9)
print(round(var.value, 3), round(es.value, 3))  # 2.333 2.676
print(es == mr.es(losses, 0.99, ci_level=0.9))  # True
```

## `mcrisk.Estimate` { #mcrisk.Estimate }

```text
class Estimate(value, ci, alpha, ci_level, n)
```

A risk measure estimated from a sample of losses. It is an immutable dataclass, returned by the
estimators; you do not normally create one, and its values are not checked if you do.

**Parameters**, also available as attributes

| Name | Type | Default | Description |
|---|---|---|---|
| `value` | `float` | required | The point estimate. |
| `ci` | `tuple[float, float]` | required | Confidence interval `(low, high)`, at level `ci_level`. |
| `alpha` | `float` | required | Level of the risk measure, e.g. `0.99`. |
| `ci_level` | `float` | required | Confidence level of `ci`. |
| `n` | `int` | required | Number of losses the estimate is based on. |

- `float(estimate)` gives `value`. There is no other arithmetic: write `2 * float(var)`, not
  `2 * var`.
- Two estimates are equal if all their fields are.
- The record does not say whether it is a VaR or an ES.

**Example**

```python
low, high = var.ci
print(var.alpha, var.ci_level, var.n)  # 0.99 0.9 100000
print(float(var) == var.value, low < var.value < high)  # True True
```
