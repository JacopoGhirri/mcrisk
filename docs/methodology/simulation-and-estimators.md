# Simulation and estimators

mcrisk simulates losses, then estimates VaR and Expected Shortfall (ES) from the sample.
This page gives the return models, the closed forms available for linear books, the
estimators with the derivation of their intervals, the random number scheme, and the
evidence that the results are right. Positive values are losses throughout.

## Return models

A model is the joint distribution of the \(d\) risk-factor returns \(R\) over one period.
The two parametric models have the form

\[
R = \mu + s\,A z, \qquad z \sim N(0, I_d), \qquad A A^\top = \Sigma,
\]

where \(A\) is the lower Cholesky factor of \(\Sigma\) and \(s\) is a scalar scale.

| Model | \(\mu\) | \(\Sigma\) | \(s\) | Covariance of \(R\) |
|---|---|---|---|---|
| [`Normal(mean, cov)`](../api/models.md#mcrisk.models.Normal) | `mean` | `cov` | \(1\) | \(\Sigma\) |
| [`StudentT(loc, shape, df)`](../api/models.md#mcrisk.models.StudentT) | `loc` | `shape` | \(\sqrt{\nu / W}\), \(W \sim \chi^2_\nu\) | \(\frac{\nu}{\nu - 2}\,\Sigma\) for \(\nu > 2\) |

Here \(\nu\) is `df`, which must be finite and greater than 1 so that ES exists. \(W\) is
independent of \(z\) and shared by all factors of a period, so the factors have joint
extremes even when \(\Sigma\) is diagonal. The parameterization is that of
`scipy.stats.multivariate_t`: `shape` is not the covariance.

The empirical models `Historical` and `Bootstrap` take \(R\) from a history of returns; see
[Historical simulation and bootstrap](historical-bootstrap.md).

Each scenario simulates the full vector \(R\), and the portfolio maps it to a loss. A
[`Linear(weights)`](../api/portfolios.md#mcrisk.portfolios.Linear) portfolio has loss
\(L = -w^\top R\). The other portfolios are covered in
[Non-linear portfolios](non-linear.md), and losses over several periods in
[Multi-period losses](multi-period.md).

## Closed forms for linear books

Under a parametric model, \(w^\top A z \sim N(0, w^\top \Sigma w)\). The loss of a linear
book therefore depends on a single random variable:

\[
L = m + \sigma X, \qquad m = -w^\top \mu, \qquad \sigma = \sqrt{w^\top \Sigma w},
\]

with \(X\) standard normal, or standard Student-t with \(\nu\) degrees of freedom because
\(\sqrt{\nu / W}\,Z \sim t_\nu\) for a standard normal \(Z\). In the code \(\sigma\) is
computed as \(\lVert A^\top w \rVert\), which cannot become negative through rounding when
\(\Sigma\) is nearly singular.

VaR at level \(\alpha\) is the \(\alpha\)-quantile of \(L\), and ES is the mean loss
beyond it:

\[
\mathrm{VaR}_\alpha = m + \sigma q, \qquad
\mathrm{ES}_\alpha = m + \frac{\sigma}{1 - \alpha} \int_q^\infty x f(x)\,dx,
\]

with \(q\) the \(\alpha\)-quantile and \(f\) the density of \(X\). The normal density
satisfies \(\varphi'(x) = -x\,\varphi(x)\), and the Student-t density
\(\frac{d}{dx}\left[(\nu + x^2) f_\nu(x)\right] = -(\nu - 1)\,x f_\nu(x)\). The integrals
follow:

| Model | \(q\) | \(\mathrm{VaR}_\alpha\) | \(\mathrm{ES}_\alpha\) |
|---|---|---|---|
| `Normal` | \(\Phi^{-1}(\alpha)\) | \(m + \sigma q\) | \(m + \sigma\,\dfrac{\varphi(q)}{1 - \alpha}\) |
| `StudentT` | \(t_\nu^{-1}(\alpha)\) | \(m + \sigma q\) | \(m + \sigma\,\dfrac{f_\nu(q)\,(\nu + q^2)}{(\nu - 1)(1 - \alpha)}\) |

[`exact_var`](../api/exact.md#mcrisk.exact_var) and
[`exact_es`](../api/exact.md#mcrisk.exact_es) return these values. They support a `Normal`
or `StudentT` model with a `Linear` portfolio, and beyond one period only `Normal`. Every
other case raises `NotImplementedError`.

```python
import numpy as np
import mcrisk as mr
from mcrisk import models, portfolios

model = models.StudentT(loc=[0.01, 0.02, -0.005], shape=np.diag([0.04, 0.01, 0.09]), df=5)
book = portfolios.Linear([1.0, -0.5, 2.0])

losses = mr.simulate_losses(model, book, 1_000_000, seed=42)
var, es = mr.var_es(losses, 0.99)
print(round(mr.exact_var(model, book, 0.99), 4), round(var.value, 4), np.round(var.ci, 4))
print(round(mr.exact_es(model, book, 0.99), 4), round(es.value, 4), np.round(es.ci, 4))
```

```text
2.1448 2.1441 [2.1307 2.1555]
2.8347 2.8307 [2.8096 2.8518]
```

Each line shows the exact value, the estimate and its 95% confidence interval.

## Estimators

Let \(L_1, \dots, L_n\) be independent losses with distribution function \(F\), let
\(L_{(1)} \le \dots \le L_{(n)}\) be the sorted losses, and write \(q_\alpha\) for the true
VaR.

### VaR

The estimate is the empirical quantile

\[
\widehat{\mathrm{VaR}}_\alpha = L_{(k)}, \qquad k = \lceil n\alpha \rceil .
\]

If \(n\alpha\) differs from an integer only by floating-point rounding, that integer is
used: `10000 * 0.56` evaluates to `5600.000000000001`, and the rank is 5600.

**Interval.** Suppose first that \(F\) is continuous at \(q_\alpha\). The number \(N\) of
losses below \(q_\alpha\) is \(\mathrm{Binomial}(n, \alpha)\), whatever \(F\) is, and for
ranks \(a < b\)

\[
P\left(L_{(a)} \le q_\alpha \le L_{(b)}\right) \ge P(a \le N < b).
\]

With the normal approximation of the binomial, and
\(z = \Phi^{-1}\left(\frac{1 + c}{2}\right)\) for a confidence level \(c\) (`ci_level`),
mcrisk takes

\[
a = \left\lfloor n\alpha - z\sqrt{n\alpha(1 - \alpha)} \right\rfloor, \qquad
b = \left\lceil n\alpha + z\sqrt{n\alpha(1 - \alpha)} \right\rceil,
\]

clipped to \([1, n]\), and returns \(\left(L_{(a)}, L_{(b)}\right)\). No density has to be
estimated, no moment of \(L\) has to be finite, and the interval need not be symmetric
around the estimate. If \(F\) has jumps, so that losses can be tied, the interval is
conservative: it covers \(q_\alpha\) at least as often.

### Expected Shortfall

For any \(q\), let

\[
H(q) = q + \frac{E\left[(L - q)^+\right]}{1 - \alpha}.
\]

Rockafellar and Uryasev (2000) show that \(H\) is convex, that \(q_\alpha\) minimizes it,
and that its minimum is ES. The estimate replaces the expectation with the sample mean and
\(q\) with \(\hat q = L_{(k)}\), which minimizes the sample version of \(H\):

\[
\widehat{\mathrm{ES}}_\alpha = \hat q + \frac{1}{n(1 - \alpha)} \sum_{i=1}^n (L_i - \hat q)^+ .
\]

When \(n\alpha\) is an integer this is the mean of the \(n(1 - \alpha)\) largest losses. As
the minimum of a sample average, the estimate is biased downwards, by an amount that is
negligible against the width of the interval when many losses lie beyond the VaR.

**Interval.** Where \(F\) is continuous,

\[
H'(q) = 1 - \frac{1 - F(q)}{1 - \alpha}, \qquad H'(q_\alpha) = 0,
\]

so the error of \(\hat q\) has no first-order effect on ES. The remaining error is that of
a mean of independent terms, and the central limit theorem gives

\[
\widehat{\mathrm{ES}}_\alpha \pm \frac{z}{1 - \alpha} \sqrt{\frac{v}{n}},
\]

with \(v\) the sample variance of the excesses \((L_i - \hat q)^+\). This requires a finite
variance beyond the VaR. For a linear book under `StudentT` it means \(\nu > 2\); the
conditions for other portfolios are in
[Non-linear portfolios](non-linear.md#where-expected-shortfall-is-reliable).

### Limits of the intervals

- Both are asymptotic. Keep the expected number of losses beyond the VaR,
  \(n(1 - \alpha)\), in the hundreds or more. Below 100 the estimators issue a
  `RuntimeWarning`, and if \(\lceil n\alpha \rceil = n\), so that no loss ranks beyond the
  VaR, they raise `ValueError`.
- Both assume independent losses. This holds for the losses of `Normal`, `StudentT` and
  `Bootstrap`, but not for overlapping `Historical` windows.
- Each holds at its own level: the pair returned by
  [`var_es`](../api/estimation.md#mcrisk.var_es) is not a joint confidence region.
- They measure sampling error only, not the error of the model or its parameters.

The order statistics are found by selection, not by a full sort, so the estimates take
\(O(n)\) time.

## Random numbers

Scenarios are generated in chunks of 16,384 (\(2^{14}\)). Chunk \(i\) draws from stream
\(i\) of a ChaCha8 generator keyed by the seed, and the scenarios of a chunk are drawn in
order. Threads only decide where a chunk is computed. Consequently:

- a seed gives identical losses for any number of threads;
- a shorter run is a prefix of a longer one with the same seed and arguments;
- different portfolios under the same model, seed and horizon see the same returns.
  Comparing two similar books this way removes much of the Monte Carlo noise from their
  difference.

```python
one = mr.simulate_losses(model, book, 100_000, seed=1, threads=1)
four = mr.simulate_losses(model, book, 100_000, seed=1, threads=4)
short = mr.simulate_losses(model, book, 20_000, seed=1)
print(np.array_equal(one, four), np.array_equal(short, one[:20_000]))  # True True
```

In each period `Normal` draws \(d\) normal variates, and `StudentT` draws \(d\) normal and
one chi-squared variate. Over a horizon of \(h\) periods the accumulated return of a
`Normal` model is \(N(h\mu, h\Sigma)\) and is drawn in one step. (A linear book whose
intermediate terms could overflow in that step, although its loss scale is finite, is
stepped through period by period.) `Bootstrap` draws one start row per block. `Historical`
uses no random numbers. With `seed=None` the seed comes from `numpy.random.SeedSequence()`,
so every call is different.

## Validation

The test suite checks the engine and the estimators against independent results:

| What | Checked against | Tests |
|---|---|---|
| Closed forms | `scipy.stats` quantiles and numerical integration of the tail | [test_exact.py](https://github.com/JacopoGhirri/mcrisk/blob/main/tests/test_exact.py) |
| VaR and ES of linear books | Closed form inside the 99% intervals, \(n = 10^6\) | [test_estimators.py](https://github.com/JacopoGhirri/mcrisk/blob/main/tests/test_estimators.py) |
| Interval coverage | Closed form over 300 seeds, nominal 90% | [test_estimators.py](https://github.com/JacopoGhirri/mcrisk/blob/main/tests/test_estimators.py) |
| Multi-period Student-t | Inversion of the characteristic function | [test_horizon.py](https://github.com/JacopoGhirri/mcrisk/blob/main/tests/test_horizon.py) |
| Linear books and estimators | Separate NumPy and Numba implementations | [test_reference.py](https://github.com/JacopoGhirri/mcrisk/blob/main/tests/test_reference.py) |
| Non-linear books | NumPy payoffs on the same returns, known option prices, Gaussian moments | [test_options.py](https://github.com/JacopoGhirri/mcrisk/blob/main/tests/test_options.py), [test_quadratic.py](https://github.com/JacopoGhirri/mcrisk/blob/main/tests/test_quadratic.py), [test_custom.py](https://github.com/JacopoGhirri/mcrisk/blob/main/tests/test_custom.py) |
| Historical simulation | A plain loop over the windows | [test_historical.py](https://github.com/JacopoGhirri/mcrisk/blob/main/tests/test_historical.py) |
| Bootstrap | The exact law, listed in full for small histories | [test_bootstrap.py](https://github.com/JacopoGhirri/mcrisk/blob/main/tests/test_bootstrap.py) |
| Random streams | Stored seeded output, bit for bit, and equality across thread counts | [test_golden.py](https://github.com/JacopoGhirri/mcrisk/blob/main/tests/test_golden.py), [test_simulation.py](https://github.com/JacopoGhirri/mcrisk/blob/main/tests/test_simulation.py) |

The coverage test uses three correlated assets, \(n = 20{,}000\) and \(\alpha = 0.975\), so
500 losses are expected beyond the VaR. Over its 300 seeds, the proportion of nominal 90%
intervals that contain the exact value is as follows, with a standard error of about 0.017:

| Model | VaR | ES |
|---|---:|---:|
| `Normal` | 0.903 | 0.903 |
| `StudentT`, \(\nu = 8\) | 0.887 | 0.890 |

The [benchmark results](https://github.com/JacopoGhirri/mcrisk/blob/main/benchmarks/RESULTS.md) also list z-scores against the closed
form for 5,000,000 scenarios.

## References

- R. T. Rockafellar, S. Uryasev (2000). Optimization of conditional value-at-risk.
  *Journal of Risk* 2(3), 21–41.
  [doi:10.21314/JOR.2000.038](https://doi.org/10.21314/JOR.2000.038)
- R. T. Rockafellar, S. Uryasev (2002). Conditional value-at-risk for general loss
  distributions. *Journal of Banking & Finance* 26(7), 1443–1471.
  [doi:10.1016/S0378-4266(02)00271-6](https://doi.org/10.1016/S0378-4266%2802%2900271-6)
