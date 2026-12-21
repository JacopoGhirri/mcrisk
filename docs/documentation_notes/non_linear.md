# Non-linear portfolios: assumptions, horizons and delta-gamma against full revaluation

> Temporary note, to be folded into the full documentation.

## Assumptions

A model gives the risk-factor returns `R` over **one period** (e.g. a day). A
non-linear portfolio is a function `P(R)` of the return accumulated over the
horizon, and the loss is `−P(R)`. mcrisk assumes:

- the periods are independent and identically distributed (`Normal` and `StudentT`;
  for `Historical` and `Bootstrap` see `historical.md`);
- positions are fixed over the horizon: no rebalancing, no delta hedging;
- for `BlackScholes`, the volatility and the rate are constants.

The portfolios are `Quadratic` (delta-gamma), `BlackScholes` (full revaluation
of European options), `Payoffs` (terminal payoffs, no pricing model) and `Custom`
(your vectorized function). None has a closed form; `exact_var` and `exact_es`
raise `NotImplementedError`.

## Why accumulate, then apply

With `horizon=h`, mcrisk sums the `h` period returns, `R = R₁ + … + R_h`, and
applies the payoff once. Summing the per-period payoffs instead is wrong for a
non-linear `P`: the loss of an option over ten days is not ten times a one-day
loss, because `P(R₁) + … + P(R_h) ≠ P(R₁ + … + R_h)`. For a linear payoff the
two agree, which is why the linear code path needs no change.

Whether the sum `R` is the right state variable depends on the return
convention:

- **Log returns** (`BlackScholes(returns="log")`, the default): `S_h = S₀·exp(R)`
  holds exactly, because log returns add. Accumulating is exact, for any
  non-linear payoff of the spot.
- **Simple or absolute returns**: `(1 + R₁)⋯(1 + R_h) ≠ 1 + ΣR_t`, so summing is
  an approximation that treats the returns as additive P&L per unit position
  (the same assumption as for linear multi-day losses). It is accurate for small
  returns, and the spot is floored at 0.
- `Quadratic`, `Payoffs` and `Custom` take the accumulated `R` as given. Their
  meaning of `R` is yours to define.

For a `Normal` model the accumulated return is `N(hμ, hΣ)`, so mcrisk draws it
in one step. This is the same distribution as summing `h` draws, and costs `1/h`
of the random numbers.

## Theta and `period`

`BlackScholes` revalues at the horizon with the remaining expiry
`max(expiry − h·period, 0)`, where `period` is the length of one model period in
years (default `1/252`, one trading day). So the loss includes the time decay of
the options over the horizon. A long option position loses value as time
passes, a short one gains. An option expired by the horizon is worth its
intrinsic value. Set `period` to match the model: `1/52` for weekly returns,
`1/12` for monthly. If the model's returns are not per `period`, the volatility
of the returns and the time decay will be inconsistent.

## What is not modelled

- **Volatility and rate risk.** `vol` and `rate` are constants. The implied
  volatility does not move with the spot or over time (no smile or skew
  dynamics), so vega risk is absent. For a book with large vega this
  understates the loss.
- **Rebalancing and hedging.** Positions are fixed. A delta-hedged book needs
  its hedge rule inside a `Custom` function, and a path-dependent rule needs the
  whole path, which `Custom` does not receive (only the accumulated return).
- **Early exercise.** Options are European; American options are not priced.
- **Dividends, borrow costs and path-dependent payoffs** (barriers, Asian
  options).
- **Student-t with independent periods.** Each period draws its own scale `W`,
  so the sum of `h` periods is not Student-t (see `multiday.md`). The model
  keeps the heavy tails of a single period but they are not persistent across
  periods (no volatility clustering). Over a long horizon the accumulated return
  is closer to Gaussian than a single Student-t of the same one-period
  parameters, so the tails of a non-linear loss shrink with `h` in a way that
  may not match your view. `S₀·exp(R)` with Student-t `R` has an infinite mean,
  so the ES of a short-call position is infinite (see `benchmarks/RESULTS.md`).

## Where Expected Shortfall is reliable (Student-t)

Under `StudentT(df=ν)` the returns, and any sum of independent periods, have
tail index `ν`. The loss tail index `κ` depends on how fast the loss grows with
`R`; ES is finite iff `κ > 1` and its sampling error is finite iff `κ > 2`.
VaR, a quantile, is fine for any `κ`.

| Loss growth | Portfolio | `κ` |
|---|---|---|
| Bounded above | long calls/puts, short puts, `Quadratic` with PSD `gamma` and `delta` in its range | ∞ |
| Linear in `R` | `Linear`; `Payoffs` and option books on `"simple"`/`"absolute"` returns with a net short position; `Quadratic` with PSD `gamma` and `delta` in its null space | `ν` |
| Quadratic in `R` | `Quadratic` with a negative eigenvalue of `gamma` (short gamma) | `ν/2` |
| Exponential in `R` | net short calls on `"log"` returns | 0 (ES infinite for every `ν`) |

`simulate_losses` emits a `TailRiskWarning` when `κ ≤ 2`, i.e. for these cases:
a net short call under log returns (any `ν`), short-gamma `Quadratic` with
`ν ≤ 4`, and linear exposures with `ν ≤ 2`. `Normal` models never warn, and
neither does `Custom` (its payoff is unknown). The classification uses the sign
of the net call (and put) exposure per risk factor, so a short call hedged by a
long call on the same factor with at least the same exposure does not warn. For
options on `"log"` or `"simple"` returns a call's exposure is `quantity * spot`,
since its value grows like `spot * exp(R)` or `spot * (1 + R)`: a short call on a
200 stock is not hedged by a long call on a 100 stock mapped to the same factor.
Elsewhere (`"absolute"` returns, `Payoffs`) it is the quantity.
Remedies: use `"simple"` or `"absolute"` returns, a larger `df`, a Gaussian model, or
report VaR only.

## Delta-gamma against full revaluation

`Quadratic(delta, gamma)` is the second-order Taylor expansion of the P&L in `R`,
`δᵀR + ½RᵀΓR`. For log returns of one option on `S`, the sensitivities to `R`
are `δ = SΔ` and `Γ = S²Γ_BS + SΔ` (`Δ`, `Γ_BS` the Black-Scholes delta and
gamma). It costs `O(d²)` per scenario against one pricing per option for
`BlackScholes`, which is where its speed advantage comes from, and it is
accurate while `R` is small. It has no theta and no higher-order terms: for a
short-gamma book the parabola is unbounded below while the true P&L is not, so
it overstates the loss for large moves; for the long-gamma book above it understated the VaR.

Numbers from a quick comparison (not a benchmark): one underlying at 100,
Gaussian daily log returns with mean 0 and standard deviation 1.5%, volatility
0.24, rate 0.02, 0.25 year to expiry, `period=1/252`, 4,000,000 scenarios, seed 1,
α = 0.99. VaR (95% interval) from `BlackScholes` with theta, from `BlackScholes`
with `period=1e-12` (no theta), and from `Quadratic` with the analytic
delta and gamma:

| Book | h | Full revaluation | Full, no theta | Delta-gamma |
|---|---:|---:|---:|---:|
| Long 10 calls (K=100), short 5 puts (K=95) | 1 | 22.81 [22.78, 22.85] | 22.58 [22.55, 22.62] | 22.52 [22.49, 22.55] |
| | 10 | 64.21 [64.13, 64.29] | 63.00 [62.92, 63.08] | 60.58 [60.51, 60.65] |
| Short 10 calls and 10 puts (K=100) | 1 | 6.19 [6.17, 6.20] | 6.93 [6.92, 6.95] | 6.91 [6.89, 6.93] |
| | 10 | 44.92 [44.79, 45.04] | 50.02 [49.89, 50.15] | 52.59 [52.46, 52.74] |

At one day, delta-gamma matches the revaluation without theta to within about
0.3% (both books), and the whole difference from
the full revaluation is theta: +1% of the VaR for the long book, which pays
theta, and −11% for the short straddle, which earns it. At ten days the
delta-gamma error is real: 3.8% below the no-theta revaluation for the
long-gamma book (the 10-day accumulated move is larger and the expansion misses
the higher-order terms) and 5.1% above for the short straddle (the unbounded
parabola). The ES at `h = 10`
shows the same pattern (long book: 71.4 with theta, 66.5 delta-gamma; short
straddle: 58.6 with theta, 67.1 delta-gamma).

Use delta-gamma for speed on large books with small moves, and full revaluation
when the horizon is long, the book is short gamma or options are near expiry.
