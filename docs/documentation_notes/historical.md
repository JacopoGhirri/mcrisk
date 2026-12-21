# Historical simulation and bootstrap: definitions, horizons and what the intervals mean

> Temporary note, to be folded into the full documentation.

## Assumptions

Both models replace a parametric distribution by a history of returns: `T` rows,
one per period, oldest first, and `d` columns, one per risk factor. They assume:

- the rows are equally spaced, one per model period, with no missing periods:
  consecutive rows are read as consecutive in time;
- the past is representative: rows are not weighted by age;
- the returns follow the convention of the portfolio (log returns for
  `BlackScholes(returns="log")`), and add up over periods;
- positions are fixed over the horizon, as for the other models.

The average return of the history is part of the scenarios. Subtract it from the
rows if it should not count in the loss.

`exact_var` and `exact_es` raise `NotImplementedError` for both models.

## Definitions

**`Historical(returns)`** uses each observation once. With `horizon=h`, scenario
`t` is the window of rows `t, …, t+h−1`, with accumulated return
`R_t + … + R_{t+h−1}`, for `t = 1, …, T−h+1`. The losses come in time order and
nothing is random. The history sets their number, so `n` is omitted.

**`Bootstrap(returns, block=b)`** draws `n` random scenarios. Each one draws a
start row uniformly, takes `b` consecutive rows, and repeats with a new start
until it has `h` rows; the last block is cut short. Row 1 follows row `T`.

Both keep rows whole, so the dependence between risk factors on a given day is
that of the data. The portfolio is applied once, to the accumulated return.

## Why circular blocks

Without the wrap, a block can start only at rows `1` to `T−b+1`. Row 1 is then in
one possible block and a row in the middle in `b` of them, so the ends of the
history, including the most recent rows, are drawn less often. With the wrap,
every row is in exactly `b` of the `T` possible blocks: each period of a scenario
is equally likely to be any row, and the expected accumulated return is `h` times
the average row.

The cost is a false join: `b−1` of the `T` possible blocks run from the last row
to the first, two periods that were not consecutive.

## Block length

Blocks are independent of each other, so serial dependence survives only inside a
block. `block=1` draws i.i.d. rows and destroys all of it: autocorrelation as
well as volatility clustering.

A block of at least `h` rows covers the whole path, so all `block >= h` give the
same losses for a given seed. They are the windows of `Historical`, plus the
`h−1` that wrap around: `T` equally likely values. In particular, `block` has no
effect for `horizon=1`.

Example: 10-day 99% VaR of a unit position on Gaussian AR(1) returns with
coefficient 0.2 and daily standard deviation 1%, for which the exact value is
known (8.82%). Averages over 200 simulated histories of 2500 rows, with 200,000
bootstrap scenarios each:

| Model | Mean VaR / exact VaR | Standard deviation across histories |
|---|---:|---:|
| `Bootstrap`, `block=1` | 0.83 | 0.03 |
| `Bootstrap`, `block=2` | 0.91 | 0.03 |
| `Bootstrap`, `block=5` | 0.97 | 0.04 |
| `Bootstrap`, `block=10` or `50` | 0.99 | 0.07 |
| `Historical` | 1.00 | 0.07 |

Short blocks miss the dependence and understate the VaR here. Long blocks have
little bias but rest on few distinct scenarios, so they vary more from one history
to another. mcrisk does not choose `block`: compare a few values up to `h`.

## Extremes

A one-period loss is never worse than the worst one in the history. Over `h`
periods, `Historical` is bounded by the worst observed window, while `Bootstrap`
can repeat a bad block: for a linear book, up to `h` times the worst one-period
loss. With 500 rows of Student-t returns (ν = 4, scaled by 0.01; NumPy
`default_rng(0)`), the worst one-day loss of a unit position is 4.6% and the worst
10-day window 8.0%. The worst of 10⁶ bootstrap scenarios (seed 3) is 20.8% with
`block=1`, 13.6% with `block=5` and 8.0% with `block=10`.

## What the confidence intervals cover

The intervals of `var` and `es` treat the losses as independent draws from the
distribution of interest. This means something different for each model.

**`Historical`, one period.** The rows are the sample, so the interval measures
the uncertainty of a finite history, provided that the rows are independent. The
sample is small: at α = 0.99, `var` and `es` warn below 10,000 rows, because fewer
than 100 losses are expected beyond the VaR.

**`Historical`, several periods.** Neighbouring windows share up to `h−1` rows, so
there is far less information than `T−h+1` independent losses would hold, and the
intervals are usually too narrow. Coverage of nominal 95% intervals for i.i.d.
Gaussian rows, `T = 4000`, α = 0.95, over 2000 simulated histories:

| h | VaR | ES |
|---:|---:|---:|
| 1 | 0.96 | 0.95 |
| 2 | 0.89 | 0.88 |
| 5 | 0.75 | 0.70 |
| 10 | 0.62 | 0.57 |

Positive autocorrelation makes it slightly worse (AR(1) with coefficient 0.3: 0.59
and 0.54 at `h = 10`). Strongly mean-reverting returns can be an exception: with
`R_t = e_t − 0.9·e_{t−1}`, for which neighbouring windows are almost uncorrelated,
coverage stays between 0.94 and 0.96 for `h` = 2, 5 and 10. `simulate_losses`
issues a `RuntimeWarning` whenever `h > 1`.

**`Bootstrap`.** The scenarios are independent, but they are drawn from the
history, not from the distribution behind it. The interval covers the Monte Carlo
error only: it shrinks as `n` grows (except at a step, see below), while the error
due to a short history stays. For 500 histories of 1000 i.i.d. Gaussian rows, with
`horizon=10`, `block=1`, α = 0.99 and `n` = 10⁶, the half-width of the VaR
interval is 0.3% of the VaR, but the estimates vary by 4.9% (one standard
deviation) between histories, and the nominal 95% intervals contain the true VaR
in 5% of cases.

**Steps in the bootstrap distribution.** Bootstrap losses take finitely many
values. If α falls exactly on a step of their distribution, for example when
`h <= block` and `α·T` is an integer, any value between two neighbouring losses is
a valid α-quantile. The VaR estimate then switches between the two from seed to
seed, however large `n` is. Example: a unit position on the `T = 1000` returns
`default_rng(1).standard_t(4, size=1000) * 0.01`, with `horizon=1` and α = 0.99.
Over seeds 0 to 19 with `n` = 10⁷, the VaR is 0.038672 for 13 seeds and 0.039512
for 7, and the interval spans the gap between them. `var` on the `Historical`
losses gives the lower value. ES converges: it ranges from 0.05397 to 0.05421,
around the 0.05413 of `Historical`.

Tied losses make the order-statistic interval of VaR conservative, not too narrow.

## What is not implemented

- **Stationary bootstrap**, with random block lengths (Politis & Romano 1994).
- **Weighted historical simulation**, where recent rows count more (Boudoukh,
  Richardson & Whitelaw 1998).
- **Filtered historical simulation**, which rescales past returns to the current
  volatility (Barone-Adesi, Giannopoulos & Vosper 1999). You can rescale the rows
  before creating the model.
- Automatic choice of the block length, intervals that account for overlapping
  windows, and intervals for the uncertainty of the history.

## References

Cited from memory; check before they go into the full documentation.

- G. Barone-Adesi, K. Giannopoulos, L. Vosper (1999). VaR without correlations for
  portfolios of derivative securities. *Journal of Futures Markets* 19(5), 583–602.
- J. Boudoukh, M. Richardson, R. Whitelaw (1998). The best of both worlds. *Risk*
  11(5), 64–67.
- D. N. Politis, J. P. Romano (1992). A circular block-resampling procedure for
  stationary data. In *Exploring the Limits of Bootstrap*, Wiley, 263–270.
- D. N. Politis, J. P. Romano (1994). The stationary bootstrap. *JASA* 89(428),
  1303–1313.
