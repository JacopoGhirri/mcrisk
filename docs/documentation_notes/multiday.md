# Multi-day losses: assumptions, closed forms and the Student-t case

> Temporary note, to be folded into the full documentation.

## Assumptions

A model describes the risk-factor returns `R` over **one period** (e.g. a day).
With `horizon=h`, mcrisk treats `R` as **additive per-period P&L per unit
position**:

- the periods are independent and identically distributed (`Normal` and `StudentT`;
  for `Historical` and `Bootstrap` see `historical.md`);
- positions are held fixed over the horizon (no rebalancing);
- P&L adds up and nothing compounds: `L_h = −w·(R_1 + … + R_h)`.

This is the usual model behind 5-day (weekly) or 10-day VaR built from daily
P&L. It is not a model of compounded percentage returns, whose multi-period loss
`−w·(∏(1+R_t) − 1)` is non-linear in the returns.

## Reduction to one dimension

For a `Linear` portfolio and an elliptical model, `R_t = μ + s_t·A z_t` with
`z_t ~ N(0, I)`, `AAᵀ = Σ`, and `s_t = 1` (Normal) or `s_t = √(ν/W_t)`,
`W_t ~ χ²(ν)` (Student-t). Then `wᵀA z_t ~ N(0, wᵀΣw)`, so the one-period loss
is exactly

    L_t = m + s·X_t,   m = −wᵀμ,   s = √(wᵀΣw),

with `X_t` standard normal or standard Student-t with `ν` degrees of freedom
(`√(ν/W)·Z ~ t_ν`). Over `h` periods, `L_h = h·m + s·S_h` with
`S_h = X_1 + … + X_h`, the `X_t` i.i.d.

## Normal: exact

`S_h ~ N(0, h)`, so `L_h ~ N(h·m, h·s²)` and the one-period formulas hold with
`m → h·m` and `s → √h·s`. `exact_var` and `exact_es` return these.

## Student-t with independent periods: `S_h` is not Student-t

Each period draws its own `W_t`, so the periods are independent (this is the
mcrisk model). A shared `W` for the whole path would make `S_h` exactly
Student-t, but then the periods would be dependent.

**Proposition.** For `h ≥ 2` and finite `ν > 1`, there are no `a > 0` and
`μ > 0` such that `S_h` has the distribution of `a·T_μ`, with `T_μ` standard
Student-t. (`S_h` is symmetric about 0, so a location shift is ruled out.)

**Proof.** Suppose `S_h =d a·T_μ`.

1. *Tails.* `P(X > x) ~ C_ν x^(−ν)`, so `X` is regularly varying, hence
   subexponential, and for i.i.d. summands `P(S_h > x) ~ h·P(X > x)`
   (Embrechts, Klüppelberg & Mikosch 1997, §1.3). On the other side
   `P(a·T_μ > x) ~ C_μ a^μ x^(−μ)`. Matching the exponent gives `μ = ν`;
   matching the constant gives `a^ν = h`, i.e. `a = h^(1/ν)`.
2. *Characteristic function.* The characteristic function of `t_ν` is

       φ_ν(t) = (√ν|t|)^(ν/2) K_(ν/2)(√ν|t|) / (Γ(ν/2) 2^(ν/2−1)),

   with `K` the modified Bessel function of the second kind. Since
   `K_λ(x) ~ √(π/(2x)) e^(−x)` as `x → ∞`,
   `φ_ν(t) ~ c·|t|^((ν−1)/2) e^(−√ν|t|)`. Then `S_h` has characteristic function
   `φ_ν(t)^h`, which decays like `e^(−h√ν|t|)`, while `a·T_ν` has `φ_ν(a·t)`,
   which decays like `e^(−a√ν|t|)`. Equal functions have equal exponential rates,
   so `a = h`.
3. Steps 1 and 2 need `h^(1/ν) = h`, which for `h ≥ 2` holds only when `ν = 1`.
   mcrisk requires `ν > 1`, a contradiction. ∎

**Consequences.** Every rule that maps the one-period t to another t gives the
wrong multi-period VaR and ES:

- square-root-of-time scaling (`a = √h`, `μ = ν`);
- a t that matches the variance and kurtosis of `S_h`
  (`μ = h(ν−4) + 4`, `a² = h·ν/(ν−2)·(μ−2)/μ`, for `ν > 4`).

## What this does *not* say

It does not say that exact values cannot be computed. `φ_ν(t)^h` is explicit, so
Gil-Pelaez inversion gives the CDF, VaR and ES to quadrature precision for any
`ν > 1`:

    F(x)       = 1/2 + (1/π) ∫₀^∞ sin(t x) φ_ν(t)^h / t dt
    E|S_h − q| = (2/π) ∫₀^∞ (1 − cos(t q) φ_ν(t)^h) / t² dt
    ES         = q + (E|S_h − q| − q) / (2(1 − α))      (E S_h = 0)

For odd integer `ν` the characteristic function is `e^(−√ν|t|)` times a
polynomial in `|t|` (e.g. `φ_3(t) = (1 + √3|t|) e^(−√3|t|)`), so `φ_ν^h` has the
same form and the density of `S_h` is a finite sum of rational functions of `x`.
That is a closed form in the same sense as the one-period t (VaR still needs a
root-finder, as `scipy.stats.t.ppf` does). See Walker & Saw (1978) for odd
degrees of freedom and Witkovský (2001) for numerical inversion in general.

**Decision.** `exact_var` and `exact_es` raise `NotImplementedError` for a
`StudentT` model with `horizon > 1`. This does not claim that no solution
exists; it is not implemented. Monte Carlo (`simulate_losses(..., horizon=h)`)
is the supported route. A semi-analytic `exact_*` based on the inversion above
is a possible follow-up; `tests/student_t_sum.py` is a starting point.

## Numerical validation

`tests/student_t_sum.py` implements the inversion (composite Gauss-Legendre on
`[0, T]`, with `T` where `φ_ν^h < e^(−40)`). It is checked against independent
results:

| Check | Agreement |
|---|---|
| `h = 1` against `scipy.stats.t` (ν = 3, 5, 10; α = 0.95, 0.99, 0.999) | VaR to ~1e-13, ES to ~1e-8 |
| `h = 2` CDF against direct numerical convolution | ~1e-16 |
| `h = 1000` against the Gaussian limit | 1e-4 relative |

Quantiles of the standard `S_h`, ν = 5 (the loss VaR is `h·m + s·q`):

| h | α | exact `q` | √h-scaled t | moment-matched t | Gaussian, same variance |
|---|---|---|---|---|---|
| 5 | 0.99 | 7.0327 | 7.5242 (+7.0%) | 7.1830 (+2.1%) | 6.7156 (−4.5%) |
| 5 | 0.999 | 10.5216 | 13.1781 (+25.2%) | 10.9391 (+4.0%) | 8.9207 (−15.2%) |
| 22 | 0.99 | 14.3122 | 15.7829 (+10.3%) | 14.4200 (+0.8%) | 14.0867 (−1.6%) |
| 22 | 0.999 | 19.7605 | 27.6426 (+39.9%) | 19.9839 (+1.1%) | 18.7123 (−5.3%) |

`tests/test_horizon.py` checks that, at h = 5 and 22, Monte Carlo confidence
intervals (n = 10⁶) contain the exact VaR and ES and exclude the √h-scaled VaR.
`tests/test_reference.py` checks the same for the NumPy and Numba reference
implementations at h = 5.

## References

Cited from memory; check before they go into the full documentation.

- P. Embrechts, C. Klüppelberg, T. Mikosch (1997). *Modelling Extremal Events
  for Insurance and Finance*. Springer. §1.3 (subexponential distributions).
- G. A. Walker, J. G. Saw (1978). The distribution of linear combinations of
  t-variables. *JASA* 73(364), 876–878.
- V. Witkovský (2001). Computing the distribution of a linear combination of
  inverted gamma variables. *Kybernetika* 37(1), 79–90.
