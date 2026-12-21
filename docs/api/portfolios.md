# mcrisk.portfolios

A portfolio maps the `d` risk-factor returns of a [model](models.md) to a loss. The loss is minus
the P&L, so positive values are losses. This page is the exact contract of each class; see the
[portfolio guide](../guide/portfolios.md) for how to choose and use them.

| Class | P&L for the accumulated return \( R \) | Closed form |
|---|---|---|
| [`Linear`](#mcrisk.portfolios.Linear) | \( w^\top R \) | yes, for some models |
| [`Quadratic`](#mcrisk.portfolios.Quadratic) | \( \delta^\top R + \tfrac12 R^\top \Gamma R \) | no |
| [`BlackScholes`](#mcrisk.portfolios.BlackScholes) | \( \sum_i q_i (V_{h,i} - V_{0,i}) \) | no |
| [`Payoffs`](#mcrisk.portfolios.Payoffs) | \( \sum_i q_i \left(\max(\pm(R_{f(i)} - K_i), 0) - p_i\right) \) | no |
| [`Custom`](#mcrisk.portfolios.Custom) | your function of \( R \) | no |

The rules below hold for all of them.

- **Horizon.** With `horizon=h`, \( R = R_1 + \dots + R_h \) is the return accumulated over `h`
  periods. The portfolio is applied once to \( R \), with positions held fixed.
- **Dimension.** The portfolio's `dim` must equal the model's; otherwise
  [`simulate_losses`](simulation.md#mcrisk.simulate_losses) raises `ValueError`.
- **Immutability.** Attributes cannot be reassigned, and array arguments are stored as read-only
  float64 copies (int64 for `factor`), so later changes to your arrays have no effect. To change a book, build a new one,
  e.g. with `dataclasses.replace`.
- **Equality.** `==` compares identity, not contents.
- **Array arguments** accept anything `numpy.asarray` turns into an integer or floating-point array.
  Booleans, complex numbers and strings raise `TypeError`; NaN and infinite entries raise
  `ValueError`.
- **Overflow.** Finite inputs can still be too large to simulate. `simulate_losses` rejects the
  portfolio with `ValueError` if the loss could overflow: see
  [Overflow check](simulation.md#overflow). `Custom` is checked on its outputs
  instead.

The examples on this page share these imports:

```python
import numpy as np

import mcrisk as mr
from mcrisk import models, portfolios
```

## `mcrisk.portfolios.Portfolio` { #mcrisk.portfolios.Portfolio }

```text
class Portfolio
```

Abstract base class of the portfolios, for `isinstance` checks and type hints. It cannot be
instantiated. Subclassing it outside mcrisk is not supported: the simulation engine only knows the
portfolios on this page. For your own payoff use [`Custom`](#mcrisk.portfolios.Custom).

**Attributes**

| Name | Type | Description |
|---|---|---|
| `dim` | `int` | Number of risk factors the portfolio depends on. Read-only. |

**Example**

```python
print(isinstance(portfolios.Linear([1.0, 2.0]), portfolios.Portfolio))  # True
```

## `mcrisk.portfolios.Linear` { #mcrisk.portfolios.Linear }

```text
Linear(weights)
```

A linear portfolio: P&L \( w^\top R \), loss \( L = -w^\top R \).

**Parameters**

| Name | Type | Default | Description |
|---|---|---|---|
| `weights` | array-like, shape `(d,)` | required | Position in each risk factor: the P&L of a unit return. Negative entries are short positions. |

**Attributes**

| Name | Type | Description |
|---|---|---|
| `weights` | `ndarray`, shape `(d,)` | The positions. |
| `dim` | `int` | `d`, the number of weights. |

**Raises**

| Exception | When |
|---|---|
| `TypeError` | `weights` holds non-real values. |
| `ValueError` | `weights` is not 1-D, is empty, or has a NaN or infinite entry. |

**Notes**

- This is the only portfolio that [`exact_var`](exact.md#mcrisk.exact_var) and
  [`exact_es`](exact.md#mcrisk.exact_es) support, with a `Normal` or `StudentT` model (for
  `horizon > 1`, `Normal` only).

**Example**

```python
model = models.Normal(mean=[0.0, 0.0], cov=[[4e-4, 1e-4], [1e-4, 1e-4]])
book = portfolios.Linear([1_000.0, -500.0])  # long the first factor, short the second
losses = mr.simulate_losses(model, book, 100_000, seed=1)
print(round(mr.var(losses, 0.99).value, 2))  # 42.08
print(round(mr.exact_var(model, book, 0.99), 2))  # 41.94
```

## `mcrisk.portfolios.Quadratic` { #mcrisk.portfolios.Quadratic }

```text
Quadratic(delta, gamma)
```

A delta-gamma portfolio: P&L \( \delta^\top R + \tfrac12 R^\top \Gamma R \), loss minus that. It is
the second-order Taylor expansion, in the risk-factor returns, of a book of non-linear positions.

**Parameters**

| Name | Type | Default | Description |
|---|---|---|---|
| `delta` | array-like, shape `(d,)` | required | First derivative of the P&L with respect to each return. |
| `gamma` | array-like, shape `(d, d)` | required | Second derivatives of the P&L with respect to the returns (the Hessian). Symmetric, up to a difference of `1e-8` times its largest absolute entry. |

**Attributes**

| Name | Type | Description |
|---|---|---|
| `delta` | `ndarray`, shape `(d,)` | The first-order sensitivities. |
| `gamma` | `ndarray`, shape `(d, d)` | The second-order sensitivities, exactly symmetrized: `(gamma + gamma.T) / 2`. |
| `dim` | `int` | `d`, the length of `delta`. |

**Raises**

| Exception | When |
|---|---|
| `TypeError` | `delta` or `gamma` holds non-real values. |
| `ValueError` | `delta` is not 1-D or is empty; `gamma` is not a `(d, d)` matrix or is not symmetric; an entry is NaN or infinite. |

**Notes**

- The sensitivities are to *returns*, not to prices. For Black-Scholes Greeks, which are
  sensitivities to the spot, see the [conversion in the guide](../guide/portfolios.md#quadratic-delta-gamma).
- \( \Gamma \) is the full Hessian: the factor \( \tfrac12 \) is applied by mcrisk.
- There is no time-decay term.
- Simulation only: `exact_var` and `exact_es` raise `NotImplementedError`.

**Example**

```python
short_gamma = portfolios.Quadratic(delta=[50.0, 20.0], gamma=[[-4_000.0, 500.0], [500.0, -2_000.0]])
losses = mr.simulate_losses(model, short_gamma, 100_000, seed=1)
print(round(mr.var(losses, 0.99).value, 3))  # 6.906
```

## `mcrisk.portfolios.BlackScholes` { #mcrisk.portfolios.BlackScholes }

```text
BlackScholes(spot, strike, vol, rate, expiry, kind, quantity, factor=None,
             *, returns="log", period=1/252, dim=None)
```

A book of `n` European options, revalued with the Black-Scholes formula at the horizon. The loss is
\( -\sum_i q_i (V_{h,i} - V_{0,i}) \). \( V_0 \) is the price now, with `expiry` years to maturity.
\( V_h \) is the price at the horizon, at the spot implied by the accumulated return and with
`max(expiry - horizon * period, 0)` years left, so time decay is included. With no time left, an
option is worth its intrinsic value.

**Parameters**

| Name | Type | Default | Description |
|---|---|---|---|
| `spot` | array-like, shape `(n,)` | required | Current price of each position's underlying. Positive. |
| `strike` | array-like, shape `(n,)` | required | Strike of each position. Positive. |
| `vol` | array-like, shape `(n,)`, or scalar | required | Annualized volatility used for pricing. Positive. |
| `rate` | array-like, shape `(n,)`, or scalar | required | Continuously compounded risk-free rate per year. Can be negative. |
| `expiry` | array-like, shape `(n,)`, or scalar | required | Years to maturity now. Positive. |
| `kind` | `str` or sequence of `n` `str` | required | `"call"` or `"put"`, one for all positions or one each. |
| `quantity` | array-like, shape `(n,)` | required | Number of options held; negative is short. |
| `factor` | integer array-like, shape `(n,)`, or `None` | `None` | Risk factor of each position: an index into the model's returns, from 0 to `dim - 1`. `None` puts position `i` on factor `i`. |
| `returns` | `str` | `"log"` | How the return moves the spot: `"log"`, `"simple"` or `"absolute"` (table below). Keyword-only. |
| `period` | `float` | `1/252` | Length of one model period, in years. Positive and finite. The default is one trading day. Keyword-only. |
| `dim` | `int` or `None` | `None` | Number of risk factors. Required with `factor`; without it, `dim` is `n`, and any other value is an error. Keyword-only. |

| `returns` | Spot at the horizon |
|---|---|
| `"log"` | \( S_0 e^{R} \) |
| `"simple"` | \( \max(S_0 (1 + R), 0) \) |
| `"absolute"` | \( \max(S_0 + R, 0) \) |

In every convention the spot is capped at `max(1e250, spot)`, so that extreme draws of a heavy-tailed
model give finite losses.

**Attributes**

One per parameter, with the same name. `vol`, `rate` and `expiry` are expanded to shape `(n,)` and
`kind` to a tuple of `n` strings; `factor` is always an int64 array; `dim` is always the number of
risk factors.

**Raises**

| Exception | When |
|---|---|
| `TypeError` | An array holds non-real values; `factor` holds non-integers; `kind` is not a string or a sequence of strings; `period` is not a real number; `dim` is not an integer. |
| `ValueError` | The book is empty or shapes differ; an entry is NaN or infinite; `spot`, `strike`, `vol`, `expiry` or `period` is not positive; `kind` or `returns` is not a valid choice; `factor` is given without `dim`; a `factor` entry is outside `[0, dim)`; or `dim` is below 1 or, without `factor`, not `n`. |

**Notes**

- Several positions can share a factor, and factors can be unused. Each position keeps its own
  `spot`: mcrisk does not check that positions on one factor have the same one.
- `vol` only prices the options. How far the spot moves is set by the model.
- Volatility and rate are constants: there is no volatility or rate risk. Options are European, on
  underlyings that pay no dividends.
- An option that expires before the horizon is worth its intrinsic value at the *horizon's* spot,
  not at the spot on its expiry date.
- Under a `StudentT` model a net short call can trigger a
  [`TailRiskWarning`](simulation.md#mcrisk.TailRiskWarning).
- Simulation only: `exact_var` and `exact_es` raise `NotImplementedError`.

**Example**

```python
spread = portfolios.BlackScholes(
    spot=[100.0, 100.0],
    strike=[100.0, 110.0],
    vol=[0.22, 0.20],
    rate=0.02,
    expiry=0.25,
    kind="call",
    quantity=[10, -10],
    factor=[0, 0],  # both options are on the only risk factor
    dim=1,
)
stock = models.Normal(mean=[0.0], cov=[[0.015**2]])  # daily log returns
losses = mr.simulate_losses(stock, spread, 100_000, seed=1, horizon=10)
print(round(mr.var(losses, 0.99).value, 2))  # 29.18
```

## `mcrisk.portfolios.Payoffs` { #mcrisk.portfolios.Payoffs }

```text
Payoffs(strike, kind, quantity, premium=0.0, factor=None, *, dim=None)
```

A book of `n` call and put payoffs written directly on the accumulated return, without a pricing
model. Position `i` has P&L \( q_i \left(\max(\pm(R_{f(i)} - K_i), 0) - p_i\right) \), with
\( + \) for a call and \( - \) for a put, where \( f(i) \) is its risk factor. The loss is minus the
sum.

**Parameters**

| Name | Type | Default | Description |
|---|---|---|---|
| `strike` | array-like, shape `(n,)` | required | Strike of each position, as a level of the *return*, not a price. Can be zero or negative. |
| `kind` | `str` or sequence of `n` `str` | required | `"call"` or `"put"`, one for all positions or one each. |
| `quantity` | array-like, shape `(n,)` | required | Units held: the P&L of a unit return in the money. Negative is short. |
| `premium` | array-like, shape `(n,)`, or scalar | `0.0` | Premium per unit, in units of return. Paid by a long position, received by a short one. |
| `factor` | integer array-like, shape `(n,)`, or `None` | `None` | Risk factor of each position: an index into the model's returns, from 0 to `dim - 1`. `None` puts position `i` on factor `i`. |
| `dim` | `int` or `None` | `None` | Number of risk factors. Required with `factor`; without it, `dim` is `n`, and any other value is an error. Keyword-only. |

**Attributes**

One per parameter, with the same name. `premium` is expanded to shape `(n,)` and `kind` to a tuple
of `n` strings; `factor` is always an int64 array; `dim` is always the number of risk factors.

**Raises**

| Exception | When |
|---|---|
| `TypeError` | An array holds non-real values; `factor` holds non-integers; `kind` is not a string or a sequence of strings; `dim` is not an integer. |
| `ValueError` | The book is empty or shapes differ; an entry is NaN or infinite; `kind` is not a valid choice; `factor` is given without `dim`; a `factor` entry is outside `[0, dim)`; or `dim` is below 1 or, without `factor`, not `n`. |

**Notes**

- The premium does not depend on the horizon.
- Under a `StudentT` model with `df <= 2`, a net short position in calls or puts triggers a
  [`TailRiskWarning`](simulation.md#mcrisk.TailRiskWarning).
- Simulation only: `exact_var` and `exact_es` raise `NotImplementedError`.

**Example**

```python
# Sell protection on 100,000 of notional: pay the fall below -2%, for a premium of 0.1%.
floor = portfolios.Payoffs(strike=[-0.02], kind="put", quantity=[-100_000], premium=0.001)
losses = mr.simulate_losses(stock, floor, 100_000, seed=1)
print(round(losses.min(), 2))  # -100.0
print(round(mr.var(losses, 0.99).value, 1))  # 1404.2
```

## `mcrisk.portfolios.Custom` { #mcrisk.portfolios.Custom }

```text
Custom(fn, dim)
```

A portfolio defined by a vectorized Python function. `fn(R)` receives a read-only float64 array of
shape `(m, d)`, one row per scenario, with the returns accumulated over the horizon. It returns the
**P&L** of each scenario, shape `(m,)`; mcrisk changes the sign to get the loss.

**Parameters**

| Name | Type | Default | Description |
|---|---|---|---|
| `fn` | callable | required | Maps returns of shape `(m, d)` to P&L of shape `(m,)`. |
| `dim` | `int` | required | Number of risk factors `d`. At least 1; must equal the model's. |

**Attributes**

| Name | Type | Description |
|---|---|---|
| `fn` | callable | The function. |
| `dim` | `int` | The number of risk factors. |

**Raises**

| Exception | When |
|---|---|
| `TypeError` | `fn` is not callable, or `dim` is missing or not an integer. |
| `ValueError` | `dim` is below 1. |

`fn` is not called on construction. `simulate_losses` checks each result and raises `ValueError`
unless it converts to an integer or floating-point array of shape `(m,)` with finite entries. The
message names the scenario or the range of scenarios. An exception raised by `fn` propagates
unchanged.

**Notes**

- **Blocks.** `fn` is called on successive blocks of scenarios, in order: at most 65,536 rows, fewer
  for `d > 64`, but never fewer than 16,384 except in the last block. The block size is an
  implementation detail and may change. If `fn` treats rows independently, the result does not depend
  on it.
- **Threads.** `fn` runs in the calling thread and holds the GIL. `threads` only speeds up the
  sampling of the returns, and does not change the result.
- **Reproducibility.** Results are reproducible for a given `seed` if `fn` is deterministic.
- **Tails.** The payoff is unknown to mcrisk, so no
  [`TailRiskWarning`](simulation.md#mcrisk.TailRiskWarning) is ever issued.
- Simulation only: `exact_var` and `exact_es` raise `NotImplementedError`.

**Example**

```python
def capped(r):
    return np.minimum(r @ np.array([1_000.0, -500.0]), 10.0)  # the gain is capped at 10


losses = mr.simulate_losses(model, portfolios.Custom(capped, dim=2), 100_000, seed=1)
print(losses.min())  # -10.0
print(round(mr.var(losses, 0.99).value, 2))  # 42.08
```
