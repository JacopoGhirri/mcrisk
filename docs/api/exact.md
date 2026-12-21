# Closed forms and scaling

Figures that need no simulation: the exact VaR and ES, where a closed form is implemented, and the
square-root-of-time approximation.

## `mcrisk.exact_var` { #mcrisk.exact_var }

```text
exact_var(model, portfolio, alpha, *, horizon=1) -> float
```

Closed-form Value-at-Risk of `portfolio` under `model` at level `alpha`. It is available for:

| Model | Portfolio | `horizon` |
|---|---|---|
| `Normal` | `Linear` | Any |
| `StudentT` | `Linear` | 1 only |

For any other case, use [`simulate_losses`](simulation.md#mcrisk.simulate_losses) and
[`var`](estimation.md#mcrisk.var).

**Parameters**

| Name | Type | Default | Description |
|---|---|---|---|
| `model` | [`Model`](models.md#mcrisk.models.Model) | required | A `Normal` or `StudentT` model. |
| `portfolio` | [`Portfolio`](portfolios.md#mcrisk.portfolios.Portfolio) | required | A `Linear` portfolio, with the same `dim` as `model`. |
| `alpha` | `float` | required | Level of the VaR, in (0, 1). |
| `horizon` | `int` | `1` | Number of periods \( h \), in `[1, 2**53]`. |

**Returns**

A `float`. The one-period loss is \( m + sX \), with \( X \) standard normal or standard Student-t
with \( \nu \) = `df` degrees of freedom, and

\[
m = -w^\top \mu, \qquad s = \sqrt{w^\top \Sigma w},
\]

where \( w \) is `weights`, \( \mu \) is `mean` or `loc`, and \( \Sigma \) is `cov` or `shape`. With
\( q \) the \( \alpha \)-quantile of \( X \), the result is \( m + s q \). Over \( h \) periods of a
`Normal` model it is \( h m + \sqrt{h}\, s q \).

**Raises**

| Exception | When |
|---|---|
| `TypeError` | `model` or `portfolio` is not an mcrisk model or portfolio, `alpha` is not a real number, or `horizon` is not an integer. |
| `ValueError` | The dimensions differ, `alpha` is outside (0, 1), `horizon` is outside `[1, 2**53]`, or the loss scale overflows. |
| `NotImplementedError` | No closed form is implemented: any non-linear portfolio, a `Historical` or `Bootstrap` model, or a `StudentT` model with `horizon > 1`. |

**Example**

```python
import mcrisk as mr
from mcrisk import models, portfolios

model = models.Normal(mean=[0.0005, 0.0002], cov=[[1e-4, 2e-5], [2e-5, 4e-4]])
book = portfolios.Linear([1_000_000, 500_000])

print(round(mr.exact_var(model, book, 0.99)))  # 33905
print(round(mr.exact_var(model, book, 0.99, horizon=10)))  # 103115

student = models.StudentT(loc=[0.0, 0.0], shape=[[1e-4, 0.0], [0.0, 1e-4]], df=5)
try:
    mr.exact_var(student, book, 0.99, horizon=10)
except NotImplementedError as error:
    print(error)
```

```text
exact_var does not support horizon > 1 for a StudentT model; estimate it with simulate_losses(..., horizon=10)
```

## `mcrisk.exact_es` { #mcrisk.exact_es }

```text
exact_es(model, portfolio, alpha, *, horizon=1) -> float
```

Closed-form Expected Shortfall of `portfolio` under `model` at level `alpha`, for the same cases as
[`exact_var`](#mcrisk.exact_var).

**Parameters**

| Name | Type | Default | Description |
|---|---|---|---|
| `model` | [`Model`](models.md#mcrisk.models.Model) | required | A `Normal` or `StudentT` model. |
| `portfolio` | [`Portfolio`](portfolios.md#mcrisk.portfolios.Portfolio) | required | A `Linear` portfolio, with the same `dim` as `model`. |
| `alpha` | `float` | required | Level of the ES, in (0, 1). |
| `horizon` | `int` | `1` | Number of periods \( h \), in `[1, 2**53]`. |

**Returns**

A `float`: \( m + s e \), or \( h m + \sqrt{h}\, s e \) over \( h \) periods of a `Normal` model,
where \( e \) is the Expected Shortfall of \( X \):

| Model | \( e \) |
|---|---|
| `Normal` | \( \dfrac{\varphi(q)}{1-\alpha} \) |
| `StudentT` | \( \dfrac{f_\nu(q)\,(\nu + q^2)}{(\nu-1)(1-\alpha)} \) |

Here \( m \), \( s \) and \( q \) are as for [`exact_var`](#mcrisk.exact_var), and \( \varphi \) and
\( f_\nu \) are the densities of the standard normal and Student-t distributions.

**Raises**

As for [`exact_var`](#mcrisk.exact_var).

**Example**

```python
print(round(mr.exact_es(model, book, 0.975)))  # 34075
print(round(mr.exact_es(student, book, 0.975)))  # 39372
```

## `mcrisk.sqrt_time` { #mcrisk.sqrt_time }

```text
sqrt_time(risk, horizon) -> float | Estimate
```

Scale a one-period risk figure to `horizon` periods by \( \sqrt{h} \), the square-root-of-time rule.
This is an approximation: it is exact only when the one-period losses are i.i.d. Gaussian with zero
mean and add up over the periods.

**Parameters**

| Name | Type | Default | Description |
|---|---|---|---|
| `risk` | `float` or [`Estimate`](estimation.md#mcrisk.Estimate) | required | A one-period VaR or ES. |
| `horizon` | `int` | required | Number of periods \( h \), in `[1, 2**53]`. |

**Returns**

\( \sqrt{h} \) times `risk`: a `float` for a number, or a new `Estimate` with `value` and `ci` scaled
and the other fields unchanged. The scaled interval covers only the Monte Carlo error of the
one-period estimate, not the error of the approximation.

**Raises**

| Exception | When |
|---|---|
| `TypeError` | `risk` is neither a real number nor an `Estimate`, or `horizon` is not an integer. |
| `ValueError` | `risk` is NaN or infinite, `horizon` is outside `[1, 2**53]`, or the result overflows. |

The function sees only the number, so it cannot warn when the rule does not apply. See
[When the square-root-of-time rule is acceptable](../guide/horizons.md#sqrt-time).

**Example**

```python
print(mr.sqrt_time(100.0, 4))  # 200.0

one_day = mr.var(mr.simulate_losses(model, book, 100_000, seed=42), 0.99)
ten_day = mr.sqrt_time(one_day, 10)
print(round(ten_day.value / one_day.value, 3), ten_day.n)  # 3.162 100000
```
