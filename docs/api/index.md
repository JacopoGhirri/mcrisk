# API reference

The public API is the names on this page. Modules and names starting with an underscore
are private and may change in any release.

## `mcrisk`

| Name | Description |
|---|---|
| [`simulate_losses`](simulation.md#mcrisk.simulate_losses) | Simulate the losses of a portfolio under a model. |
| [`var`](estimation.md#mcrisk.var) | Estimate Value-at-Risk from losses. |
| [`es`](estimation.md#mcrisk.es) | Estimate Expected Shortfall from losses. |
| [`var_es`](estimation.md#mcrisk.var_es) | Estimate both in one pass. |
| [`Estimate`](estimation.md#mcrisk.Estimate) | An estimate with its confidence interval. |
| [`exact_var`](exact.md#mcrisk.exact_var) | Closed-form VaR, where it exists. |
| [`exact_es`](exact.md#mcrisk.exact_es) | Closed-form ES, where it exists. |
| [`sqrt_time`](exact.md#mcrisk.sqrt_time) | Square-root-of-time scaling, an approximation. |
| [`TailRiskWarning`](simulation.md#mcrisk.TailRiskWarning) | Warning that ES is unreliable for the simulated losses. |
| `__version__` | Version of the installed package, a string. |

## `mcrisk.models`

| Name | Description |
|---|---|
| [`Normal`](models.md#mcrisk.models.Normal) | Multivariate Gaussian returns. |
| [`StudentT`](models.md#mcrisk.models.StudentT) | Multivariate Student-t returns. |
| [`Historical`](models.md#mcrisk.models.Historical) | Historical simulation: each observed row is a scenario. |
| [`Bootstrap`](models.md#mcrisk.models.Bootstrap) | Circular block bootstrap of a history. |
| [`Model`](models.md#mcrisk.models.Model) | Base class, for `isinstance` checks and type hints. |

## `mcrisk.portfolios`

| Name | Description |
|---|---|
| [`Linear`](portfolios.md#mcrisk.portfolios.Linear) | Linear portfolio. |
| [`Quadratic`](portfolios.md#mcrisk.portfolios.Quadratic) | Delta-gamma portfolio. |
| [`BlackScholes`](portfolios.md#mcrisk.portfolios.BlackScholes) | European options, fully revalued at the horizon. |
| [`Payoffs`](portfolios.md#mcrisk.portfolios.Payoffs) | Terminal call and put payoffs on the return. |
| [`Custom`](portfolios.md#mcrisk.portfolios.Custom) | Your own vectorized P&L function. |
| [`Portfolio`](portfolios.md#mcrisk.portfolios.Portfolio) | Base class, for `isinstance` checks and type hints. |

## Supported combinations

[`simulate_losses`](simulation.md#mcrisk.simulate_losses) accepts every model with every
portfolio, provided both have the same number of risk factors (`dim`). Closed forms
([`exact_var`](exact.md#mcrisk.exact_var), [`exact_es`](exact.md#mcrisk.exact_es)) exist for:

| Model | Portfolio | Horizon |
|---|---|---|
| `Normal` | `Linear` | any |
| `StudentT` | `Linear` | 1 |

Any other case raises `NotImplementedError`.

## Conventions

- **Losses are positive.** A loss is minus the P&L.
- **Inputs are checked first.** NaN or infinite values, non-real arrays, non-integer counts,
  out-of-range parameters and mismatched dimensions raise `TypeError` or `ValueError`
  naming the argument.
- **Models and portfolios are immutable** and store read-only copies of their arrays.
- **Versions follow [semantic versioning](https://semver.org/).** The current API is meant to reach
  1.0 unchanged: new features are added without changing existing names or signatures.
