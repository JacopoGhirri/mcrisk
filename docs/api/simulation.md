# Simulation

[`simulate_losses`](#mcrisk.simulate_losses) draws the losses of a portfolio under a model.
The result is a NumPy array, ready for the [estimators](estimation.md). Positive values are losses.

## `mcrisk.simulate_losses` { #mcrisk.simulate_losses }

```text
simulate_losses(model, portfolio, n=None, *, seed=None, threads=None, horizon=1) -> np.ndarray
```

Simulate `n` losses of `portfolio` under `model`, each over `horizon` periods. The portfolio is
applied once per scenario, to the accumulated return \( R_1 + \dots + R_h \), with positions held
fixed. Every pair of an mcrisk [model](models.md) and [portfolio](portfolios.md) of the same
dimension is supported.

**Parameters**

| Name | Type | Default | Description |
|---|---|---|---|
| `model` | [`Model`](models.md#mcrisk.models.Model) | required | Distribution of the risk-factor returns over one period. |
| `portfolio` | [`Portfolio`](portfolios.md#mcrisk.portfolios.Portfolio) | required | Maps returns to a loss. Must have the same `dim` as `model`. |
| `n` | `int` or `None` | `None` | Number of scenarios, at least 1. Required, except for a `Historical` model: omit it there, or pass exactly `T - horizon + 1`, with `T` the number of rows of the history. |
| `seed` | `int` or `None` | `None` | Integer in `[0, 2**64)` for reproducible losses. `None` draws a fresh seed on every call. No effect for a `Historical` model. |
| `threads` | `int` or `None` | `None` | Number of worker threads, at least 1. `None` uses all cores. Does not change the losses. |
| `horizon` | `int` | `1` | Number of periods the loss accumulates over, in `[1, 2**53]`. At most `T` for a `Historical` model. |

Integers must be of an integer type: `1_000_000` or `np.int64(1_000_000)`, but not `1e6`.

**Returns**

A `float64` array of shape `(n,)`. For a `Historical` model its length is `T - horizon + 1` and the
losses are in time order.

How the periods of a scenario are drawn depends on the model:

| Model | Periods of a scenario |
|---|---|
| `Normal` | Independent. |
| `StudentT` | Independent, each with its own mixing variable. For `horizon > 1` the loss of a `Linear` portfolio is not Student-t. |
| `Historical` | Nothing is random: scenario `t` is the window of `horizon` consecutive rows that starts at row `t`. |
| `Bootstrap` | Blocks of consecutive rows of the history, from random starts. |

`Historical`, `Bootstrap` and the optional `n` were added after 0.3.0 (see
[Getting started](../getting-started.md) to install the development version).

**Raises**

| Exception | When |
|---|---|
| `TypeError` | `model` or `portfolio` is not an mcrisk model or portfolio; `n`, `seed`, `threads` or `horizon` is not an integer; or `n` is omitted for a model other than `Historical`. |
| `ValueError` | The dimensions differ; `n`, `seed`, `threads` or `horizon` is out of range; `n` is not the number of windows of a `Historical` model; the accumulated return or the loss can overflow (see [Overflow check](#overflow)); or a `Custom` function returns an invalid P&L (wrong shape, not real, or not finite). |
| `NotImplementedError` | The pair is not supported. This does not happen with the classes of mcrisk, only with your own subclasses of `Model` or `Portfolio`. |

An exception raised inside the function of a `Custom` portfolio propagates unchanged.

**Warns**

| Warning | When |
|---|---|
| [`TailRiskWarning`](#mcrisk.TailRiskWarning) | Under a `StudentT` model, Expected Shortfall is infinite or its estimate has infinite variance. |
| `RuntimeWarning` | `Historical` model with `horizon > 1`: the windows overlap, so the losses are dependent and the intervals of `var` and `es` are usually too narrow. |

**Example**

```python
import numpy as np
import mcrisk as mr
from mcrisk import models, portfolios

model = models.Normal(mean=[0.0005, 0.0002], cov=[[1e-4, 2e-5], [2e-5, 4e-4]])
book = portfolios.Linear([1_000_000, 500_000])

losses = mr.simulate_losses(model, book, 100_000, seed=42)
print(losses.shape, losses.dtype)  # (100000,) float64

weekly = mr.simulate_losses(model, book, 100_000, seed=42, horizon=5)
print(round(weekly.std() / losses.std(), 2))  # 2.24
```

See the guides to [horizons](../guide/horizons.md) and
[estimation](../guide/estimation.md) for more.

### Overflow check { #overflow }

`simulate_losses` rejects inputs so large that losses are likely to overflow. Under a `StudentT`
model an extreme draw can still give an infinite loss if the inputs are close to that limit; `var`
and `es` then raise `ValueError`. For portfolios other than `Custom`,
the check raises `ValueError` before simulating if a
bound on the loss is not finite:

| Model | Portfolio | Rejected if this overflows |
|---|---|---|
| `Normal`, `StudentT` | `Linear` | The loss scale: \( h m \) or \( \sqrt{h}\, s \), with \( m \) and \( s \) as in [`exact_var`](exact.md#mcrisk.exact_var). The squares in \( s \) must not overflow either, so \( s \) is limited to about \( 10^{154} \). |
| `Normal`, `StudentT` | `Quadratic`, `BlackScholes`, `Payoffs` | The loss on a 40-sigma accumulated return. For `StudentT`, sigma is the scale given by `shape`, before the heavy-tailed mixing. |
| `Historical` | Any but `Custom` | The loss on the largest accumulated return of the windows. |
| `Bootstrap` | Any but `Custom` | The loss on `horizon` times the largest return of the history. |

For a `Linear` portfolio under `Normal` or `StudentT`, the loss scale is that of the net position.
Otherwise the bound takes the largest absolute return of each risk factor and lets no position
offset another, so it is conservative. The check concerns only extreme magnitudes: in practice, a rejection points to an
error in the units or the data. The accumulated return of a history must be finite too.

A `Custom` function cannot be bounded in advance. Its outputs are checked instead, and a NaN or
infinite P&L raises `ValueError` naming the scenario.

## `mcrisk.TailRiskWarning` { #mcrisk.TailRiskWarning }

```text
class TailRiskWarning(UserWarning)
```

Issued by [`simulate_losses`](#mcrisk.simulate_losses) when the loss has a tail too heavy for a
reliable Expected Shortfall. The losses are returned as usual, and VaR is not affected.

The check is analytical: it looks at the model and the portfolio, not at the simulated losses. It
uses the tail index \( \kappa \) of the loss, for which \( P(L > x) \) falls like
\( x^{-\kappa} \):

| Tail index | Expected Shortfall | Warning |
|---|---|---|
| \( \kappa \le 1 \) | Infinite: the estimates do not converge. | Yes |
| \( 1 < \kappa \le 2 \) | Finite, but the losses have infinite variance: slow convergence, unreliable interval. | Yes |
| \( \kappa > 2 \) | Finite, with a valid asymptotic interval. | No |

Under a `StudentT` model with `df` \( = \nu \), the index depends on how fast the loss grows with
the return:

| Portfolio | Position | \( \kappa \) | Warns if |
|---|---|---|---|
| `Linear` | Any non-zero weight | \( \nu \) | \( \nu \le 2 \) |
| `Quadratic` | `gamma` has a negative eigenvalue | \( \nu / 2 \) | \( \nu \le 4 \) |
| `Quadratic` | No negative eigenvalue, but `delta` has a component along which `gamma` is zero | \( \nu \) | \( \nu \le 2 \) |
| `BlackScholes`, `returns="log"` | Net short calls on some risk factor | \( 0 \) | Always |
| `BlackScholes`, `returns="simple"` or `"absolute"` | Net short calls on some risk factor | \( \nu \) | \( \nu \le 2 \) |
| `Payoffs` | Net short calls, or net short puts, on some risk factor | \( \nu \) | \( \nu \le 2 \) |
| Any of the above | None of these cases: the loss is bounded | \( \infty \) | Never |
| `Custom` | Unknown payoff | Not computed | Never |

"Net short" adds up the positions on the same risk factor. Calls in a `BlackScholes` book net by
`quantity * spot` with log or simple returns, and by `quantity` with absolute returns. `Payoffs`
nets calls and puts separately, by `quantity`.

- `Normal`, `Historical` and `Bootstrap` models never warn.
- No warning for a `Custom` portfolio means that nothing was checked, not that its Expected
  Shortfall is finite.
- The index does not depend on `horizon`.

**Example**

```python
import warnings

heavy = models.StudentT(loc=[0.0], shape=[[1e-4]], df=5)
short_call = portfolios.BlackScholes(
    spot=[100.0], strike=[105.0], vol=0.2, rate=0.02, expiry=0.5, kind="call", quantity=[-1.0]
)

with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    losses = mr.simulate_losses(heavy, short_call, 100_000, seed=42)

print(caught[0].category.__name__)  # TailRiskWarning
print(round(mr.var(losses, 0.99).value, 2))  # 1.55
```

See [Tail-risk warnings](../guide/estimation.md#tail-risk-warnings) to turn the warning into an
error or silence it.
