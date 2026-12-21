# Non-linear portfolios

A non-linear portfolio is a function \(P\) of the return \(R\) accumulated over the
horizon, with loss \(-P(R)\). This page covers the assumptions behind these portfolios,
when Expected Shortfall can be trusted under heavy tails, and how delta-gamma compares with
full revaluation.

## Definitions

| Portfolio | P&L \(P(R)\) |
|---|---|
| [`Quadratic`](../api/portfolios.md#mcrisk.portfolios.Quadratic) | \(\delta^\top R + \frac{1}{2} R^\top \Gamma R\) |
| [`BlackScholes`](../api/portfolios.md#mcrisk.portfolios.BlackScholes) | \(\sum_i q_i\left(V_i(S_i, \tau_i) - V_i(S_{0,i}, T_i)\right)\) |
| [`Payoffs`](../api/portfolios.md#mcrisk.portfolios.Payoffs) | \(\sum_i q_i\left(\max(\pm(R_{f(i)} - K_i), 0) - p_i\right)\) |
| [`Custom`](../api/portfolios.md#mcrisk.portfolios.Custom) | your vectorized function of \(R\) |

Position \(i\) has quantity \(q_i\) (negative if short), risk factor \(f(i)\), strike
\(K_i\) and premium \(p_i\); the sign is \(+\) for a call and \(-\) for a put. \(V_i\) is
the Black-Scholes price of a European call or put, \(S_{0,i}\) and \(S_i\) are the spots
now and at the horizon, and \(T_i\) and \(\tau_i\) the times to expiry.

None has a closed-form VaR in mcrisk: `exact_var` and `exact_es` raise
`NotImplementedError`.

## Assumptions

- The periods are independent and identically distributed under `Normal` and `StudentT`.
  For the empirical models see
  [Historical simulation and bootstrap](historical-bootstrap.md).
- Positions are fixed over the horizon: no rebalancing and no delta hedging.
- In `BlackScholes`, volatility and rate are constants.

## Accumulate, then apply

With `horizon=h`, mcrisk sums the period returns, \(R = R_1 + \dots + R_h\), and applies
the payoff once. Summing per-period payoffs would be wrong for a non-linear \(P\), because
in general

\[
P(R_1) + \dots + P(R_h) \ne P(R_1 + \dots + R_h).
\]

The loss of an option over ten days is not the sum of ten one-day losses computed from
today's spot. For a linear payoff the two sides agree.

Whether the sum \(R\) determines the spot depends on the return convention:

| `returns` | Spot at the horizon | Summing the periods is |
|---|---|---|
| `"log"` (default) | \(S_0 e^{R}\) | exact: log returns add |
| `"absolute"` | \(\max(S_0 + R, 0)\) | exact for price changes, apart from the floor at 0 |
| `"simple"` | \(\max(S_0 (1 + R), 0)\) | an approximation |

For simple returns \(\prod_t (1 + R_t) \ne 1 + \sum_t R_t\) in general: the sum neglects
compounding, and is accurate for small returns. The floor applies to the accumulated
return, not along the path. In every convention the spot is also capped at
\(\max(10^{250}, S_0)\), so that extreme draws give finite losses for any
realistic quantity. Inputs so large that losses are likely to overflow are rejected; see the
[overflow check](../api/simulation.md#overflow).

`Quadratic`, `Payoffs` and `Custom` take the accumulated \(R\) as given: what it means is
up to you.

Under a `Normal` model \(R \sim N(h\mu, h\Sigma)\), which mcrisk draws in one step. The
distribution is that of the sum of \(h\) draws, at \(1/h\) of the random numbers.

## Time decay

`BlackScholes` revalues each option with the time left at the horizon,

\[
\tau_i = \max(T_i - h\,\Delta t,\ 0),
\]

where \(\Delta t\) is `period`, the length of a model period in years, by default
\(1/252\), one trading day. The loss therefore includes theta: other things equal, a long
option usually loses value as time passes, and a short one gains. An option that expires by
the horizon is worth its intrinsic value at the horizon spot, not at the spot on its expiry
date.

Set `period` to match the model: `1/52` for weekly returns, `1/12` for monthly ones.
Otherwise the volatility of the returns and the time decay are inconsistent.

## Where Expected Shortfall is reliable

Under `StudentT` with \(\nu\) degrees of freedom the returns have tail index \(\nu\),
meaning that \(P(\lvert R \rvert > x)\) decays like \(x^{-\nu}\), and so does any sum of
independent periods. The tail index \(\kappa\) of the loss depends on how fast the loss
grows with \(R\). If it grows like \(\lvert R \rvert^p\), then

\[
P(L > x) \approx P\left(\lvert R \rvert > x^{1/p}\right) \propto x^{-\nu/p}, \qquad \kappa = \nu / p .
\]

If it grows exponentially, \(P(L > x)\) decays like \((\ln x)^{-\nu}\), slower than any
power, and \(\kappa = 0\).

ES is finite if and only if \(\kappa > 1\), and its sampling error has a finite variance if
and only if \(\kappa > 2\). VaR is a quantile and is well defined for any \(\kappa\).

| Loss growth | Portfolios | \(\kappa\) |
|---|---|---|
| Bounded above | `Quadratic` with positive semidefinite \(\Gamma\) and \(\delta\) in its range; `BlackScholes` without a net short call; `Payoffs` without a net short call or put | \(\infty\) |
| Linear | `Linear`; `Quadratic` with positive semidefinite \(\Gamma\) and a \(\delta\) that has a non-zero component in its null space; `BlackScholes` on `"simple"` or `"absolute"` returns with a net short call; `Payoffs` with a net short call or put | \(\nu\) |
| Quadratic | `Quadratic` with a negative eigenvalue of \(\Gamma\) (short gamma in some direction) | \(\nu/2\) |
| Exponential | `BlackScholes` on `"log"` returns with a net short call | \(0\) |

The reasons are short:

- **`Quadratic`.** Along an eigenvector with a negative eigenvalue the P&L falls like
  \(-\lvert R \rvert^2\). If \(\Gamma\) is positive semidefinite and \(\delta = \Gamma u\),
  completing the square bounds the loss:
  \(-P(R) = \frac{1}{2} u^\top \Gamma u - \frac{1}{2}(R + u)^\top \Gamma (R + u) \le \frac{1}{2} u^\top \Gamma u\).
  A component of \(\delta\) in the null space of \(\Gamma\) adds a term that is linear in
  \(R\) and that no curvature offsets.
- **`BlackScholes`.** A put is worth at most its discounted strike, so a short put has a
  bounded loss. A call differs from its spot by a bounded amount, so only net short calls
  can lose without limit.
- **`Payoffs`.** \(R\) has no floor, so a short put loses without limit as \(R\) falls, as
  a short call does when it rises.

*Net* means summed over the calls on one risk factor. In `BlackScholes` with `"log"` or
`"simple"` returns a call is worth about \(S_0 e^R\) or \(S_0 (1 + R)\) for large \(R\), so
positions are weighted by \(q_i S_{0,i}\): a short call on a stock at 200 is not covered by
one long call on a stock at 100 mapped to the same factor. With `"absolute"` returns, and
in `Payoffs`, every position moves by \(R\), and the weight is \(q_i\). In `Payoffs`, calls
and puts are netted separately.

[`simulate_losses`](../api/simulation.md#mcrisk.simulate_losses) issues a
[`TailRiskWarning`](../api/simulation.md#mcrisk.TailRiskWarning) when \(\kappa \le 2\):

- a net short call on `"log"` returns, for any \(\nu\);
- a `Quadratic` book with a negative eigenvalue and \(\nu \le 4\) (ES is infinite if
  \(\nu \le 2\));
- linear growth with \(\nu \le 2\).

`Normal` never warns: every moment of these losses is finite. The empirical models never
warn, since their losses take finitely many values. `Custom` never warns because its payoff
is unknown, so check its growth yourself.

!!! note "A conservative case"
    For `Quadratic` with positive semidefinite \(\Gamma\) of rank \(r \ge 1\) and a
    \(\delta\) partly in its null space, \(\nu\) is a lower bound on the index. A loss of
    size \(x\) needs a return of order \(x\) in the null space while the return in the
    \(r\) convex directions stays of order \(\sqrt{x}\), which has an additional
    probability of order \(x^{-r/2}\). The actual index is \(\nu + r/2\), so the warning
    for \(\nu \le 2\) can be stricter than necessary.

```python
import warnings

import numpy as np
import mcrisk as mr
from mcrisk import models, portfolios

heavy = models.StudentT(loc=[0.0], shape=[[0.01**2]], df=5)
short_call = portfolios.BlackScholes(
    spot=[100.0], strike=[100.0], vol=0.2, rate=0.02, expiry=0.5, kind="call", quantity=[-1.0]
)
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    mr.simulate_losses(heavy, short_call, 100_000, seed=0)
print(caught[0].category.__name__)  # TailRiskWarning
```

When the warning appears, use `"simple"` or `"absolute"` returns, a larger `df` or a
Gaussian model, or report VaR only. The estimates of an infinite ES are finite numbers, but
they do not converge.

## Delta-gamma against full revaluation

`Quadratic(delta, gamma)` is the second-order Taylor expansion of the P&L in \(R\). For one
option on a spot \(S\) with log returns, \(S e^R\) is itself curved in \(R\), and the
sensitivities to \(R\) are

\[
\delta = S \Delta, \qquad \Gamma = S^2\,\Gamma_{\mathrm{BS}} + S \Delta,
\]

with \(\Delta\) and \(\Gamma_{\mathrm{BS}}\) the Black-Scholes delta and gamma. The
expansion costs \(O(d^2)\) operations per scenario, whatever the number of options, against
one pricing per option for `BlackScholes` (timings are in
[Benchmarks](../benchmarks.md)). It is accurate while \(R\) is small. It has no theta and
no terms beyond the second order.

The comparison below uses one underlying at 100, Gaussian daily log returns with mean 0 and
standard deviation 1.5%, volatility 0.24, rate 0.02, 0.25 years to expiry and
`period=1/252`. It shows the 99% VaR with its 95% interval, from 4,000,000 scenarios with
seed 1. "No theta" is the full revaluation with `period=1e-12`.

| Book | \(h\) | Full revaluation | Full, no theta | Delta-gamma |
|---|---:|---:|---:|---:|
| Long 10 calls (\(K = 100\)), short 5 puts (\(K = 95\)) | 1 | 22.81 [22.78, 22.85] | 22.58 [22.55, 22.62] | 22.52 [22.49, 22.55] |
| | 10 | 64.21 [64.13, 64.29] | 63.00 [62.92, 63.08] | 60.58 [60.51, 60.65] |
| Short 10 calls and 10 puts (\(K = 100\)) | 1 | 6.19 [6.17, 6.20] | 6.93 [6.92, 6.95] | 6.91 [6.89, 6.93] |
| | 10 | 44.92 [44.79, 45.04] | 50.02 [49.89, 50.15] | 52.59 [52.46, 52.74] |

The 99% ES at \(h = 10\) shows the same pattern:

| Book | Full revaluation | Full, no theta | Delta-gamma |
|---|---:|---:|---:|
| Long calls, short puts | 71.37 | 70.35 | 66.49 |
| Short straddle | 58.55 | 63.19 | 67.07 |

**One day.** Delta-gamma is within about 0.3% of the revaluation without theta for both
books. Nearly all of its difference from the full revaluation is theta, which adds 1% to
the VaR of the first book and removes 11% from that of the short straddle.

**Ten days.** The error of the expansion shows, because gamma changes over larger moves:

- For the first book, delta-gamma is 3.8% below the revaluation without theta. The losses
  come from falling prices, and there the net gamma that cushions them shrinks: from 0.19
  at a spot of 100 to 0.10 at 90. The expansion keeps it at 0.19.
- For the short straddle it is 5.1% above. The short gamma fades as the spot leaves the
  strike, but the parabola keeps bending. For \(R = -0.2\) it gives a loss of 118 instead
  of 85, and for \(R = 0.2\) one of 150 instead of 136.

The code below reproduces the straddle at \(h = 10\) with 1,000,000 scenarios. The seed is
the same, so the three books see the same returns:

```python
from scipy.stats import norm

spot, vol, rate, expiry = 100.0, 0.24, 0.02, 0.25  # both strikes are 100
d1 = (rate + vol**2 / 2) * expiry / (vol * np.sqrt(expiry))
delta = -10 * (2 * norm.cdf(d1) - 1)  # short 10 calls and 10 puts
gamma = -20 * norm.pdf(d1) / (spot * vol * np.sqrt(expiry))


def straddle(period):
    return portfolios.BlackScholes(
        spot=[spot, spot],
        strike=[100.0, 100.0],
        vol=vol,
        rate=rate,
        expiry=expiry,
        kind=["call", "put"],
        quantity=[-10, -10],
        factor=[0, 0],
        dim=1,
        period=period,
    )


daily = models.Normal(mean=[0.0], cov=[[0.015**2]])
books = {
    "full": straddle(1 / 252),
    "no theta": straddle(1e-12),
    "delta-gamma": portfolios.Quadratic([spot * delta], [[spot**2 * gamma + spot * delta]]),
}
for name, book in books.items():
    losses = mr.simulate_losses(daily, book, 1_000_000, seed=1, horizon=10)
    print(name, round(mr.var(losses, 0.99).value, 2))
```

```text
full 44.87
no theta 50.01
delta-gamma 52.53
```

Use delta-gamma for speed on large books with small moves. Use full revaluation when the
horizon is long, the book is short gamma, or options are close to expiry.

## What is not modelled

- **Volatility and rate risk.** The implied volatility does not move with the spot or over
  time: there is no smile or skew dynamics, and no vega risk. This can understate the loss
  of a book with large vega.
- **Rebalancing and hedging.** A hedge rule that depends only on the accumulated return can
  be written as a `Custom` function. A path-dependent rule cannot, because `Custom` does
  not receive the path.
- **Early exercise.** Options are European.
- **Dividends, borrow costs and path-dependent payoffs**, such as barriers and Asian
  options.
- **Volatility clustering.** `StudentT` periods are independent, so a large move does not
  make the next one more likely. Over a long horizon the body of the accumulated return
  approaches the Gaussian, although its tail index stays \(\nu\); see
  [Multi-period losses](multi-period.md#student-t-returns). `Bootstrap` with longer blocks
  keeps some of the clustering of a history.
