# Multi-period losses

A model describes returns over one period. With `horizon=h` the loss accumulates over
\(h\) periods. This page states what that assumes, derives the exact Gaussian result, and
proves that the sum of independent Student-t periods is not Student-t, which is why
[`exact_var`](../api/exact.md#mcrisk.exact_var) and
[`exact_es`](../api/exact.md#mcrisk.exact_es) cover several periods only for `Normal`
models.

## Assumptions

The returns \(R_1, \dots, R_h\) are treated as **additive per-period P&L per unit
position**:

- the periods are independent and identically distributed under `Normal` and `StudentT`;
  `Historical` and `Bootstrap` take them from consecutive rows of a history, see
  [Historical simulation and bootstrap](historical-bootstrap.md);
- positions are held fixed over the horizon, without rebalancing;
- P&L adds up and nothing compounds.

For a linear book the loss is then

\[
L_h = -w^\top (R_1 + \dots + R_h).
\]

This is the usual model behind a 5-day or 10-day VaR built from daily P&L. It is exact when
\(R\) is a price change, or a return on a notional that is reset each period. It is not a
model of compounded percentage returns, whose loss
\(-w^\top\left(\prod_t (1 + R_t) - 1\right)\) is non-linear in the returns.

Non-linear portfolios are applied once to the accumulated return; see
[Non-linear portfolios](non-linear.md).

## Reduction to one dimension

Under both parametric models, \(R_t = \mu + s_t A z_t\) with \(z_t \sim N(0, I)\),
\(A A^\top = \Sigma\), and \(s_t = 1\) (`Normal`) or \(s_t = \sqrt{\nu / W_t}\) with
\(W_t \sim \chi^2_\nu\) (`StudentT`). As in the
[one-period case](simulation-and-estimators.md#closed-forms-for-linear-books), the loss of
period \(t\) is

\[
L_t = m + \sigma X_t, \qquad m = -w^\top \mu, \qquad \sigma = \sqrt{w^\top \Sigma w},
\]

with \(X_t\) standard normal or standard Student-t. Over \(h\) periods the total loss is

\[
L = h m + \sigma S_h, \qquad S_h = X_1 + \dots + X_h,
\]

with \(X_1, \dots, X_h\) i.i.d. The multi-period loss of any linear book follows from the
distribution of \(S_h\).

## Gaussian returns

\(S_h \sim N(0, h)\), hence \(L \sim N(h m, h \sigma^2)\). The one-period formulas hold
with \(m\) replaced by \(h m\) and \(\sigma\) by \(\sqrt{h}\,\sigma\):

\[
\mathrm{VaR}_\alpha = h m + \sqrt{h}\,\sigma\,\Phi^{-1}(\alpha), \qquad
\mathrm{ES}_\alpha = h m + \sqrt{h}\,\sigma\,\frac{\varphi(\Phi^{-1}(\alpha))}{1 - \alpha}.
\]

`exact_var` and `exact_es` return these. The mean grows like \(h\) and the spread like
\(\sqrt{h}\), so square-root-of-time scaling of the whole figure
([`sqrt_time`](../api/exact.md#mcrisk.sqrt_time)) is exact only if \(m = 0\). Otherwise it
is off by \((\sqrt{h} - h)\,m\).

## Student-t returns

Each period draws its own \(W_t\), so the periods are independent. (One \(W\) shared by the
whole path would make \(S_h\) a scaled Student-t, but the periods would then be dependent.)
With independent periods, \(S_h\) leaves the Student-t family.

**Proposition.** Let \(h \ge 2\) and let \(\nu > 1\) be finite. There are no \(a > 0\) and
\(\eta > 0\) such that \(S_h\) has the distribution of \(a\,T_\eta\), with \(T_\eta\)
standard Student-t with \(\eta\) degrees of freedom.

\(S_h\) is symmetric about 0, so allowing a location shift changes nothing.

**Proof.** Suppose that \(S_h\) and \(a\,T_\eta\) have the same distribution.

*Step 1: tails.* The Student-t tail is \(P(X > x) \sim C_\nu x^{-\nu}\) as
\(x \to \infty\), so \(X\) is regularly varying and hence subexponential. For i.i.d.
summands this gives \(P(S_h > x) \sim h\,P(X > x)\) (Embrechts, Klüppelberg and Mikosch
1997). On the other side, \(P(a\,T_\eta > x) \sim C_\eta\,a^\eta x^{-\eta}\). Equal
exponents give \(\eta = \nu\), and equal constants then give \(a^\nu = h\), that is

\[
a = h^{1/\nu}.
\]

*Step 2: characteristic functions.* The characteristic function of \(t_\nu\) is

\[
\phi_\nu(t) = \frac{(\sqrt{\nu}\,\lvert t \rvert)^{\nu/2}\, K_{\nu/2}(\sqrt{\nu}\,\lvert t \rvert)}
{\Gamma(\nu/2)\, 2^{\nu/2 - 1}},
\]

with \(K\) the modified Bessel function of the second kind. Since
\(K_\lambda(x) \sim \sqrt{\pi / (2x)}\,e^{-x}\) as \(x \to \infty\), there is a constant
\(c > 0\) with

\[
\phi_\nu(t) \sim c\,\lvert t \rvert^{(\nu - 1)/2} e^{-\sqrt{\nu}\,\lvert t \rvert}, \qquad \lvert t \rvert \to \infty .
\]

The characteristic function of \(S_h\) is \(\phi_\nu(t)^h\), which decays at the exponential
rate \(h\sqrt{\nu}\). That of \(a\,T_\nu\) is \(\phi_\nu(a t)\), which decays at the rate
\(a\sqrt{\nu}\). Equal functions have equal rates, so

\[
a = h.
\]

*Step 3: contradiction.* Steps 1 and 2 require \(h^{1/\nu} = h\). For \(h \ge 2\) this holds
only when \(\nu = 1\), the Cauchy distribution, which \(\nu > 1\) excludes. ∎

Step 1 also describes the shape of \(S_h\): its tail index stays \(\nu\) for every \(h\),
while for \(\nu > 2\) the central limit theorem moves its body towards the Gaussian.

### Why rescaling fails

Any rule that maps the one-period Student-t to another Student-t gets the distribution of
the multi-period loss wrong. Two common ones are:

- square-root-of-time scaling, \(a = \sqrt{h}\) and \(\eta = \nu\);
- a Student-t with the variance and kurtosis of \(S_h\), which for \(\nu > 4\) has

\[
\eta = h(\nu - 4) + 4, \qquad a^2 = \frac{h\,\nu}{\nu - 2} \cdot \frac{\eta - 2}{\eta}.
\]

The table shows the size of the error for \(\nu = 5\), on the \(\alpha\)-quantile \(q\) of
\(S_h\) (the VaR is \(h m + \sigma q\)). The last column is a Gaussian with the variance of
\(S_h\).

| \(h\) | \(\alpha\) | Exact \(q\) | \(\sqrt{h}\)-scaled t | Moment-matched t | Gaussian |
|---:|---:|---:|---:|---:|---:|
| 5 | 0.99 | 7.0327 | 7.5242 (+7.0%) | 7.1830 (+2.1%) | 6.7156 (−4.5%) |
| 5 | 0.999 | 10.5216 | 13.1781 (+25.2%) | 10.9391 (+4.0%) | 8.9207 (−15.2%) |
| 22 | 0.99 | 14.3122 | 15.7829 (+10.3%) | 14.4200 (+0.8%) | 14.0867 (−1.6%) |
| 22 | 0.999 | 19.7605 | 27.6426 (+39.9%) | 19.9839 (+1.1%) | 18.7123 (−5.3%) |

For ES the error of square-root-of-time scaling is larger:

| \(h\) | \(\alpha\) | Exact ES of \(S_h\) | \(\sqrt{h}\)-scaled t |
|---:|---:|---:|---:|
| 5 | 0.99 | 8.5626 | 9.9559 (+16.3%) |
| 5 | 0.999 | 12.5201 | 16.8026 (+34.2%) |
| 22 | 0.99 | 16.7241 | 20.8837 (+24.9%) |
| 22 | 0.999 | 22.2377 | 35.2455 (+58.5%) |

### Exact values by numerical inversion

Leaving the Student-t family does not make the distribution intractable.
\(\phi_\nu(t)^h\) is explicit, real and even, so Gil-Pelaez inversion gives the
distribution function, VaR and ES to quadrature precision for any \(\nu > 1\):

\[
F(x) = \frac{1}{2} + \frac{1}{\pi} \int_0^\infty \frac{\sin(t x)}{t}\, \phi_\nu(t)^h \,dt,
\]

\[
E\lvert S_h - q \rvert = \frac{2}{\pi} \int_0^\infty \frac{1 - \cos(t q)\,\phi_\nu(t)^h}{t^2} \,dt,
\]

\[
\mathrm{ES}_\alpha(S_h) = q + \frac{E\lvert S_h - q \rvert - q}{2(1 - \alpha)}, \qquad F(q) = \alpha.
\]

The last line uses \(E[S_h] = 0\), so that
\(E[(S_h - q)^+] = \frac{1}{2}\left(E\lvert S_h - q \rvert - q\right)\).

For odd integer \(\nu\) the characteristic function is
\(e^{-\sqrt{\nu}\lvert t \rvert}\) times a polynomial in \(\lvert t \rvert\), for example

\[
\phi_3(t) = \left(1 + \sqrt{3}\,\lvert t \rvert\right) e^{-\sqrt{3}\,\lvert t \rvert}.
\]

\(\phi_\nu^h\) then has the same form, and the density of \(S_h\) is a finite sum of
rational functions of \(x\): a closed form in the same sense as for one period, where VaR
also needs a root-finder. See Walker and Saw (1978) for odd degrees of freedom, and
Witkovský (2001) for numerical inversion applied to a related family.

mcrisk does not provide this calculation. For `StudentT` with `horizon > 1`, `exact_var`
and `exact_es` raise `NotImplementedError`, and simulation is the supported route. The code
below is a compact version, to check a simulation:

```python
import math

import numpy as np
from scipy import optimize, special

import mcrisk as mr
from mcrisk import models, portfolios

nu, h, alpha = 5.0, 5, 0.99

# Gauss-Legendre nodes t and weights dt on [0, 20]; phi**h is below e**-40 beyond.
edges = np.linspace(0.0, 20.0, 401)
nodes, weights = np.polynomial.legendre.leggauss(24)
half = np.diff(edges)[:, None] / 2
t = (edges[:-1, None] + half * (1 + nodes)).ravel()
dt = (half * weights).ravel()

x = math.sqrt(nu) * t
phi_h = (x ** (nu / 2) * special.kv(nu / 2, x) / (special.gamma(nu / 2) * 2 ** (nu / 2 - 1))) ** h


def cdf(q):
    return 0.5 + dt @ (np.sin(t * q) / t * phi_h) / math.pi


q = optimize.brentq(lambda q: cdf(q) - alpha, 0.0, 100.0)
abs_mean = 2 / math.pi * (dt @ ((1 - np.cos(t * q) * phi_h) / t**2) + 1 / edges[-1])
print(round(q, 4), round(q + (abs_mean - q) / (2 * (1 - alpha)), 4))

model = models.StudentT(loc=[0.0], shape=[[1.0]], df=nu)
losses = mr.simulate_losses(model, portfolios.Linear([1.0]), 1_000_000, seed=42, horizon=h)
var, es = mr.var_es(losses, alpha)
print(np.round(var.ci, 4), np.round(es.ci, 4))
```

```text
7.0327 8.5626
[7.0066 7.0661] [8.5237 8.6143]
```

The first line gives the exact VaR and ES, the second the 95% confidence intervals of the
simulation. Repeated with 1,000 other seeds, 96% of the VaR intervals contain the exact value.

## Numerical validation

The tests use a more careful version of this inversion,
[`tests/student_t_sum.py`](https://github.com/JacopoGhirri/mcrisk/blob/main/tests/student_t_sum.py): composite Gauss-Legendre quadrature
on \([0, T]\), with \(T\) such that \(\phi_\nu(T)^h < e^{-40}\). It agrees with independent
results:

| Check | Agreement |
|---|---|
| \(h = 1\) against `scipy.stats.t` (\(\nu = 3, 5, 10\); \(\alpha = 0.95, 0.99, 0.999\)) | relative error below \(10^{-13}\) (VaR) and \(10^{-8}\) (ES) |
| \(h = 2\), \(\nu = 5\): distribution function against direct numerical convolution | absolute error below \(10^{-15}\) |
| \(h = 1000\), \(\nu = 5\), \(\alpha = 0.95\): VaR against the Gaussian limit | relative difference below \(10^{-4}\) |

[`tests/test_horizon.py`](https://github.com/JacopoGhirri/mcrisk/blob/main/tests/test_horizon.py) then checks, at \(h = 5\) and
\(h = 22\) with \(n = 10^6\), that the Monte Carlo intervals contain the exact VaR and ES
and exclude the \(\sqrt{h}\)-scaled VaR.
[`tests/test_reference.py`](https://github.com/JacopoGhirri/mcrisk/blob/main/tests/test_reference.py) checks that the intervals of the
NumPy and Numba reference implementations contain the exact values at \(h = 5\).

## References

- P. Embrechts, C. Klüppelberg, T. Mikosch (1997). *Modelling Extremal Events for Insurance
  and Finance*. Springer.
  [doi:10.1007/978-3-642-33483-2](https://doi.org/10.1007/978-3-642-33483-2)
- J. Gil-Pelaez (1951). Note on the inversion theorem. *Biometrika* 38(3–4), 481–482.
  [doi:10.1093/biomet/38.3-4.481](https://doi.org/10.1093/biomet/38.3-4.481)
- G. A. Walker, J. G. Saw (1978). The distribution of linear combinations of t-variables.
  *Journal of the American Statistical Association* 73(364), 876–878.
  [doi:10.1080/01621459.1978.10480117](https://doi.org/10.1080/01621459.1978.10480117)
- V. Witkovský (2001). Computing the distribution of a linear combination of inverted gamma
  variables. *Kybernetika* 37(1), 79–90.
  [kybernetika.cz](https://www.kybernetika.cz/content/2001/1/79)
