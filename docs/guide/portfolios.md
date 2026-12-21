# Portfolios

A portfolio says what you hold. It maps the returns \( R \) of the risk factors, which come from a
[model](models.md), to a loss. The two are independent: any portfolio works with any model of the
same dimension.

mcrisk works with losses, not P&L. The loss is minus the P&L, so **positive values are losses** and
a VaR of 25 means losing 25. Portfolios are described by their P&L (a positive weight is a long
position), and mcrisk changes the sign.

## Choosing a portfolio

| Portfolio | P&L | Closed form | Simulation time | Use it for |
|---|---|---|---|---|
| [`Linear`](../api/portfolios.md#mcrisk.portfolios.Linear) | \( w^\top R \) | with `Normal` or `StudentT` | shortest | Stocks, FX, futures, factor exposures. |
| [`Quadratic`](../api/portfolios.md#mcrisk.portfolios.Quadratic) | \( \delta^\top R + \tfrac12 R^\top \Gamma R \) | no | about 1.5× `Linear` | Large option books with known Greeks and small moves. |
| [`BlackScholes`](../api/portfolios.md#mcrisk.portfolios.BlackScholes) | \( \sum_i q_i (V_{h,i} - V_{0,i}) \) | no | about 10× `Linear` | European options, revalued in full. |
| [`Payoffs`](../api/portfolios.md#mcrisk.portfolios.Payoffs) | \( \sum_i q_i (\max(\pm(R_{f(i)} - K_i), 0) - p_i) \) | no | slightly above `Linear` | Payoffs at the horizon, without a pricing model. |
| [`Custom`](../api/portfolios.md#mcrisk.portfolios.Custom) | your function of \( R \) | no | that of your function | Anything else, or mixed books. |

The closed form over several periods exists with `Normal` only: see
[`exact_var`](../api/exact.md#mcrisk.exact_var).

The time ratios for `Quadratic` and `BlackScholes` are single-threaded simulation times with 10
factors and 10 options, from the [benchmarks](../benchmarks.md). The cost of `Quadratic` grows with
the square of the number of factors, and that of `BlackScholes` with the number of options.

All portfolios share two assumptions:

- **Positions are fixed** over the horizon: no rebalancing or hedging.
- **The payoff sees only the accumulated return** \( R = R_1 + \dots + R_h \), and is applied to it
  once. Path-dependent products (barriers, Asian options) cannot be represented. See
  [Horizons](horizons.md).

## Linear: weights and returns

A weight is the P&L of a unit return, so its unit follows from the unit of the returns:

| Returns of the model | Weights | Loss |
|---|---|---|
| Relative (0.01 is 1%) | Value held in each asset, in currency | Currency |
| Relative (0.01 is 1%) | Fractions of the portfolio value | Fraction of the portfolio value |
| Price changes, in currency | Number of shares, or contracts times the contract size | Currency |

The most common mistake is to pass percentages (`1.0` for 1%) with weights meant for decimals: the
losses are then 100 times too large.

```python
import warnings
from dataclasses import replace

import numpy as np
from scipy.special import ndtr

import mcrisk as mr
from mcrisk import models, portfolios

spot = np.array([100.0, 50.0])
shares = np.array([300.0, -200.0])  # long the first stock, short the second
vol = np.array([0.015, 0.02])  # daily standard deviations of the returns
corr = np.array([[1.0, 0.5], [0.5, 1.0]])
daily = models.Normal(mean=[0.0, 0.0], cov=corr * np.outer(vol, vol))

stocks = portfolios.Linear(shares * spot)  # 30,000 long, 10,000 short
losses = mr.simulate_losses(daily, stocks, 100_000, seed=1)
print(round(mr.var(losses, 0.99).value, 1))  # 908.7

fractions = portfolios.Linear(shares * spot / 20_000)  # of a net value of 20,000
losses = mr.simulate_losses(daily, fractions, 100_000, seed=1)
print(round(mr.var(losses, 0.99).value, 4))  # 0.0454
```

The P&L of a stock is exactly linear in its simple return over the whole horizon, or in its price
change. With log returns it is an approximation, good for small moves. Weights need not sum to one,
and there is no cash position.

## BlackScholes: option books

`BlackScholes` prices every option now and again at the horizon, at the simulated spot. The model
gives the moves of the spot; `vol` only prices the options, so the two can differ (realized and
implied volatility).

By default position `i` is on risk factor `i`:

```python
options = portfolios.BlackScholes(
    spot=[100.0, 50.0],
    strike=[105.0, 48.0],
    vol=[0.25, 0.30],  # annualized
    rate=0.02,
    expiry=0.5,  # years to maturity
    kind=["call", "put"],
    quantity=[10, -20],  # negative is short
)
losses = mr.simulate_losses(daily, options, 100_000, seed=1, horizon=10)
print(round(mr.var(losses, 0.99).value, 2))  # 92.27
```

`quantity` counts options on one unit of the underlying. For exchange-traded contracts multiply it
by the contract size.

### Several options on one underlying

Use `factor` to map each position to a risk factor. `dim`, the number of factors of the model, is
then required, because a factor may have no option on it. Give `spot` for every position.

```python
book = portfolios.BlackScholes(
    spot=[100.0, 100.0, 50.0],
    strike=[95.0, 110.0, 50.0],
    vol=[0.27, 0.23, 0.30],
    rate=0.02,
    expiry=[0.25, 0.25, 0.5],
    kind=["put", "call", "call"],
    quantity=[10, -10, 20],
    factor=[0, 0, 1],  # two options on the first stock, one on the second
    dim=2,
)
losses = mr.simulate_losses(daily, book, 100_000, seed=1, horizon=10)
print(round(mr.var(losses, 0.99).value, 2))  # 68.03
```

Portfolios are immutable. To test a variant, copy the book with `dataclasses.replace`:

```python
stressed = replace(book, vol=book.vol + 0.05)
```

This reprices the options with a higher volatility both now and at the horizon. It does not simulate
a volatility shock over the horizon.

### Return conventions

`returns` must say what the model's returns are:

| `returns` | Model returns | Spot at the horizon | Over several periods |
|---|---|---|---|
| `"log"` (default) | \( \ln(S_t / S_{t-1}) \) | \( S_0 e^{R} \) | exact: log returns add up |
| `"simple"` | \( S_t / S_{t-1} - 1 \) | \( S_0 (1 + R) \), at least 0 | approximate: ignores compounding |
| `"absolute"` | \( S_t - S_{t-1} \) | \( S_0 + R \), at least 0 | exact, up to the floor at 0 |

Estimate the model on returns of the same kind. Prefer log returns for options over a long horizon.

### Period and theta

The remaining life of an option at the horizon is `expiry - horizon * period`, or 0 if that is
negative, in which case the option is worth its intrinsic value. `period` is the length of one model
period in years. The default, `1/252`, fits daily returns; use `1/52` for a weekly model and `1/12`
for a monthly one. If `period` does not match the model, the time decay is wrong, and nothing warns
you.

The loss therefore includes theta. Here the underlying does not move at all, so the loss is only the
time decay of a long straddle:

```python
straddle = portfolios.BlackScholes(
    spot=[100.0, 100.0],
    strike=[100.0, 100.0],
    vol=0.24,
    rate=0.02,
    expiry=0.25,
    kind=["call", "put"],
    quantity=[10, 10],
    factor=[0, 0],
    dim=1,
)
still = models.Historical([[0.0], [0.0]])  # two days of zero return
print(mr.simulate_losses(still, straddle).round(2))  # [0.76 0.76]
```

`Historical` was added after 0.3.0; see [Getting started](../getting-started.md) for how to install
it.

## Quadratic: delta-gamma

`Quadratic` approximates the P&L of a book by its second-order expansion in the returns. You need
only the total sensitivities per factor, not the positions.

The sensitivities are to the returns, while the usual Greeks \( \Delta \) and \( \Gamma_S \) are to
the spot. For \( q \) options on one underlying:

| Returns | `delta` | `gamma` |
|---|---|---|
| Log | \( q S_0 \Delta \) | \( q (S_0^2 \Gamma_S + S_0 \Delta) \) |
| Simple | \( q S_0 \Delta \) | \( q S_0^2 \Gamma_S \) |
| Absolute | \( q \Delta \) | \( q \Gamma_S \) |

Add up the positions on each factor. Options on a single underlying only fill the diagonal of
`gamma`.

### Compared with full revaluation

The expansion is accurate for small moves, and it has no theta. Both effects are easy to see on
two books, one long gamma and one short:

```python
def greeks(b):
    """Delta and gamma to the log return, and theta per year, of a book on one underlying."""
    s, k, sd = b.spot, b.strike, b.vol * np.sqrt(b.expiry)
    d1 = (np.log(s / k) + (b.rate + b.vol**2 / 2) * b.expiry) / sd
    pdf = np.exp(-(d1**2) / 2) / np.sqrt(2 * np.pi)
    sign = np.where(np.array(b.kind) == "call", 1.0, -1.0)
    delta = sign * ndtr(sign * d1)
    gamma = pdf / (s * sd)
    carry = sign * b.rate * k * np.exp(-b.rate * b.expiry) * ndtr(sign * (d1 - sd))
    theta = -s * pdf * b.vol / (2 * np.sqrt(b.expiry)) - carry
    q = b.quantity
    return (q * s * delta).sum(), (q * (s**2 * gamma + s * delta)).sum(), (q * theta).sum()


one = models.Normal(mean=[0.0], cov=[[0.015**2]])  # daily log returns
books = {
    "long gamma ": replace(straddle, strike=[100.0, 95.0], quantity=[10, -5]),
    "short gamma": replace(straddle, quantity=[-10, -10]),
}
for name, b in books.items():
    delta, gamma, theta = greeks(b)
    for h in (1, 10):
        full = mr.simulate_losses(one, b, 1_000_000, seed=1, horizon=h)
        approx = mr.simulate_losses(
            one, portfolios.Quadratic([delta], [[gamma]]), 1_000_000, seed=1, horizon=h
        )
        with_theta = approx - theta * h / 252  # a gain from theta lowers the loss
        row = [mr.var(x, 0.99).value for x in (full, approx, with_theta)]
        print(name, h, np.round(row, 2))
```

```text
long gamma  1 [22.84 22.54 22.81]
long gamma  10 [64.27 60.64 63.28]
short gamma 1 [6.18 6.9  6.15]
short gamma 10 [44.87 52.53 44.98]
```

Each row gives the book, the horizon in days, and the 99% VaR by full revaluation, by delta-gamma,
and by delta-gamma with theta added.

The first book is long 10 calls at 100 and short 5 puts at 95. The second is a short straddle, 10
calls and 10 puts at 100.

- **One day.** Almost all of the gap is theta. The long book pays it, so ignoring it understates the
  loss; the straddle earns it, so ignoring it overstates the loss.
- **Ten days.** Theta is larger, and the expansion itself is now off as well: the parabola does not
  follow the price for large moves. Even without time decay, it understates the VaR of the first
  book and overstates that of the straddle; see the
  [comparison without theta](../methodology/non-linear.md#delta-gamma-against-full-revaluation).
- **Theta** is a constant over all scenarios to first order, so you can subtract it from the losses
  yourself, as in the last column. This works for short horizons only. The close match for the
  straddle at ten days is partly luck: far from the strike the true time decay is smaller than the
  constant, which offsets the error of the parabola. At longer horizons the two do not cancel.

Use delta-gamma for large books, short horizons and options far from expiry. Use `BlackScholes` for
long horizons, short-gamma books and options close to expiry. More evidence is in
[Non-linear portfolios](../methodology/non-linear.md).

## Payoffs: payoffs on the return

`Payoffs` pays on the return itself at the horizon, with no pricing model. The strike is a level of
the return, and the quantity is a notional when the returns are relative. For example, sell a call
spread on the return of 1,000,000 of an index, which pays the rise above 2%, up to 5%:

```python
call_spread = portfolios.Payoffs(
    strike=[0.02, 0.05],
    kind="call",
    quantity=[-1_000_000, 1_000_000],
    premium=[0.006, 0.001],  # received on the short call, paid on the long one
    factor=[0, 0],
    dim=1,
)
losses = mr.simulate_losses(one, call_spread, 100_000, seed=1, horizon=5)
print(losses.min().round(2), losses.max().round(2))  # -5000.0 25000.0
print(round(mr.var(losses, 0.90).value))  # 17577
```

The loss is at most the width of the spread less the net premium. The payoff is received at the
horizon, whatever its length: an option that lives beyond the horizon needs `BlackScholes`. As
`strike` is on the accumulated return, state it for the full horizon.

## Custom: your own function

`Custom(fn, dim)` takes any vectorized function from returns, shape `(m, d)`, to P&L, shape `(m,)`.
Return the P&L, not the loss.

### Stock and options together

The other portfolios each hold one kind of position. To mix them, add up their P&Ls inside one
function. (Adding up the VaRs of the parts is wrong: they do not occur in the same scenario.) This is a covered call: 1,000
shares of a stock at 100, against 1,000 calls sold at 105.

```python
S0, K, IV, RATE, EXPIRY = 100.0, 105.0, 0.25, 0.02, 0.25
HORIZON = 10


def call_price(s, years):
    sd = IV * np.sqrt(years)
    d1 = (np.log(s / K) + (RATE + IV**2 / 2) * years) / sd
    return s * ndtr(d1) - K * np.exp(-RATE * years) * ndtr(d1 - sd)


now = call_price(S0, EXPIRY)  # computed once, not in each call


def covered_call(r):
    s = S0 * np.exp(r[:, 0])  # log returns, accumulated over the horizon
    return 1_000 * (s - S0) - 1_000 * (call_price(s, EXPIRY - HORIZON / 252) - now)


both = portfolios.Custom(covered_call, dim=1)
losses = mr.simulate_losses(one, both, 100_000, seed=1, horizon=HORIZON)
print(round(mr.var(losses, 0.99).value))  # 7771
```

`fn` is not told the horizon: the time decay above is your responsibility, and the function is only
valid for that `horizon`.

Alternatively, simulate the parts separately. For a given model, `n`, `seed` and `horizon`, every portfolio sees the same returns
in the same order, so you can add up the losses scenario by
scenario. The options are then priced by the Rust engine:

```python
calls = portfolios.BlackScholes([S0], [K], IV, RATE, EXPIRY, "call", [-1_000])
shares_only = portfolios.Custom(lambda r: 1_000 * S0 * np.expm1(r[:, 0]), dim=1)
total = sum(
    mr.simulate_losses(one, p, 100_000, seed=1, horizon=HORIZON) for p in (calls, shares_only)
)
print(np.allclose(total, losses))  # True
```

### Do and don't

Do:

- **Vectorize with NumPy.** `fn` runs in Python and holds the GIL: `threads` speeds up the sampling
  only. A Python loop over the rows would dominate the run time.
- **Treat each row on its own.** Scenarios arrive in blocks whose size is an implementation detail.
- **Compute constants outside `fn`**, such as today's prices.
- **Add risk factors freely.** A factor need not be a price: with an implied-volatility change as a
  second column, a `Custom` function can carry the volatility risk that `BlackScholes` leaves out.

Don't:

- **Use statistics of the block**, such as `r.mean(axis=0)` or a rank: they depend on the block size.
- **Keep state between calls or draw random numbers** in `fn`: results would no longer be reproducible.
  Add a risk factor to the model instead.
- **Modify `r` in place.** It is read-only; `r[:, 0] += 1` raises `ValueError`.
- **Return the wrong shape or NaN.** The result is checked:

```python
bad = portfolios.Custom(lambda r: r * 100.0, dim=1)  # (m, 1), not (m,)
try:
    mr.simulate_losses(one, bad, 1_000, seed=1)
except ValueError as error:
    print(error)  # Custom fn must return shape (1000,), got (1000, 1) (scenarios 0 to 999)
```

## Short calls under Student-t returns

With log returns, a short call loses about \( S_0 e^{R} \) for a large \( R \). Under a `StudentT`
model the mean of that loss is infinite, whatever `df`, so Expected Shortfall is infinite too. The
estimate is a finite number that does not converge as `n` grows. mcrisk issues a
[`TailRiskWarning`](../api/simulation.md#mcrisk.TailRiskWarning):

```python
heavy = models.StudentT(loc=[0.0], shape=[[0.012**2]], df=4)
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    losses = mr.simulate_losses(heavy, calls, 100_000, seed=1)
print(caught[0].category.__name__)  # TailRiskWarning
print(round(mr.var(losses, 0.99).value))  # 2081 (VaR is not affected)
```

What counts is the net position in calls on each factor: a short call covered by a long call on the
same underlying does not warn. Other portfolios with fast-growing losses can warn as well, such as a
short-gamma `Quadratic` with `df <= 4`. A `Custom` portfolio never warns, because mcrisk does not
know its payoff: the covered call above is safe, but a naked short call written as `Custom` has the
same infinite ES without a warning.

If you need ES, use `"simple"` or `"absolute"` returns with `df > 2`, or a `Normal` model. The
tail analysis is in [Non-linear portfolios](../methodology/non-linear.md).
