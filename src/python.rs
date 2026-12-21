//! Python bindings. Input validation lives in the Python layer (`mcrisk._validation`);
//! the checks here only turn malformed calls into `ValueError` instead of panics.

use crate::{estimate, simulate};
use numpy::{
    IntoPyArray, PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2,
    PyUntypedArrayMethods,
};
use pyo3::exceptions::{PyMemoryError, PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use std::borrow::Cow;

/// Validated model arguments shared by the simulation entry points.
fn check_model(
    mu: &[f64],
    chol: &PyReadonlyArray2<'_, f64>,
    df: Option<f64>,
    horizon: usize,
) -> PyResult<Vec<f64>> {
    let d = mu.len();
    if chol.shape() != [d, d] {
        return Err(PyValueError::new_err("expected mu (d,) and chol (d, d)"));
    }
    if df.is_some_and(|df| !(df.is_finite() && df > 0.0)) {
        return Err(PyValueError::new_err("df must be finite and positive"));
    }
    check_horizon(horizon)?;
    Ok(row_major("chol", chol)?.into_owned())
}

fn check_horizon(horizon: usize) -> PyResult<()> {
    if horizon == 0 {
        return Err(PyValueError::new_err("horizon must be at least 1"));
    }
    Ok(())
}

fn check_start(start: usize) -> PyResult<()> {
    if start % simulate::CHUNK != 0 {
        return Err(PyValueError::new_err(format!(
            "start must be a multiple of {}",
            simulate::CHUNK
        )));
    }
    Ok(())
}

/// Check that an `n x d` array of floats can be allocated: a failure inside the
/// engine would panic or abort the process.
fn check_size(n: usize, d: usize) -> PyResult<()> {
    let len = n
        .checked_mul(d)
        .filter(|&len| len <= isize::MAX as usize / size_of::<f64>())
        .ok_or_else(|| PyValueError::new_err(format!("an array of {n} x {d} is too large")))?;
    Vec::<f64>::new()
        .try_reserve_exact(len)
        .map_err(|_| PyMemoryError::new_err(format!("cannot allocate an array of {n} x {d}")))
}

/// The argument `name` as a float matrix.
fn matrix<'py>(name: &str, item: &Bound<'py, PyAny>) -> PyResult<PyReadonlyArray2<'py, f64>> {
    item.extract()
        .map_err(|_| PyValueError::new_err(format!("{name} must be a float64 2-D array")))
}

/// The entries of the 2-D array `name` in row-major order, copied only if the
/// array has another memory layout.
fn row_major<'a>(name: &str, array: &'a PyReadonlyArray2<'_, f64>) -> PyResult<Cow<'a, [f64]>> {
    if !array.is_aligned() {
        return Err(PyValueError::new_err(format!("{name} must be aligned")));
    }
    if array.is_c_contiguous() {
        return Ok(Cow::Borrowed(array.as_slice()?));
    }
    check_size(array.shape()[0], array.shape()[1])?;
    Ok(Cow::Owned(array.as_array().iter().copied().collect()))
}

/// The bootstrap model of a `(T, d)` history, with the checks of its arguments.
fn bootstrap_model<'a>(
    history: &'a [f64],
    shape: &[usize],
    block: usize,
    horizon: usize,
) -> PyResult<simulate::Bootstrap<'a>> {
    let (rows, dim) = (shape[0], shape[1]);
    if rows == 0 || dim == 0 {
        return Err(PyValueError::new_err(
            "history must have at least one row and one column",
        ));
    }
    if !(1..=rows).contains(&block) {
        return Err(PyValueError::new_err(format!(
            "block must be in [1, {rows}], got {block}"
        )));
    }
    check_horizon(horizon)?;
    Ok(simulate::Bootstrap {
        history,
        dim,
        block,
    })
}

fn build_pool(threads: Option<usize>) -> PyResult<rayon::ThreadPool> {
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads.unwrap_or(0)) // 0 = all cores
        .build()
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))
}

/// A float vector `key` of any length from the payload.
fn payload_any(payload: &Bound<'_, PyDict>, key: &str) -> PyResult<Vec<f64>> {
    let item = payload
        .get_item(key)?
        .ok_or_else(|| PyValueError::new_err(format!("payload is missing {key:?}")))?;
    let array: PyReadonlyArray1<'_, f64> = item.extract().map_err(|_| {
        PyValueError::new_err(format!("payload[{key:?}] must be a float64 1-D array"))
    })?;
    if !array.is_aligned() {
        return Err(PyValueError::new_err(format!(
            "payload[{key:?}] must be aligned"
        )));
    }
    Ok(array.as_array().to_vec())
}

/// A float vector `key` of length `d` from the payload.
fn payload_vector(payload: &Bound<'_, PyDict>, key: &str, d: usize) -> PyResult<Vec<f64>> {
    let vector = payload_any(payload, key)?;
    if vector.len() != d {
        return Err(PyValueError::new_err(format!(
            "payload[{key:?}] must have length {d}, got {}",
            vector.len()
        )));
    }
    Ok(vector)
}

/// A single float `key` (a length-1 array) from the payload.
fn payload_scalar(payload: &Bound<'_, PyDict>, key: &str) -> PyResult<f64> {
    Ok(payload_vector(payload, key, 1)?[0])
}

/// Per-position arrays of a payload, as owned vectors in the order of `keys`:
/// each of length `n`, where `n` is the length of `keys[0]`.
fn position_arrays<const N: usize>(
    payload: &Bound<'_, PyDict>,
    keys: [&str; N],
) -> PyResult<[Vec<f64>; N]> {
    let n = payload_any(payload, keys[0])?.len();
    let mut arrays = Vec::with_capacity(N);
    for key in keys {
        arrays.push(payload_vector(payload, key, n)?);
    }
    Ok(arrays.try_into().expect("one array per key"))
}

/// Factor indices (stored as floats in the payload), each below `d`.
fn factor_indices(payload: &Bound<'_, PyDict>, d: usize) -> PyResult<Vec<usize>> {
    payload_any(payload, "factor")?
        .iter()
        .map(|&f| {
            if f.fract() == 0.0 && f >= 0.0 && f < d as f64 {
                Ok(f as usize)
            } else {
                Err(PyValueError::new_err(format!(
                    "payload[\"factor\"] entries must be integers in [0, {d}), got {f}"
                )))
            }
        })
        .collect()
}

/// Flags (`1.0` for true) of the payload array `key`.
fn call_flags(payload: &Bound<'_, PyDict>, key: &str) -> PyResult<Vec<bool>> {
    Ok(payload_any(payload, key)?
        .iter()
        .map(|&v| v != 0.0)
        .collect())
}

/// A float matrix `key` of shape `(d, d)` from the payload, row-major.
fn payload_matrix(payload: &Bound<'_, PyDict>, key: &str, d: usize) -> PyResult<Vec<f64>> {
    let item = payload
        .get_item(key)?
        .ok_or_else(|| PyValueError::new_err(format!("payload is missing {key:?}")))?;
    let name = format!("payload[{key:?}]");
    let array = matrix(&name, &item)?;
    if array.shape() != [d, d] {
        return Err(PyValueError::new_err(format!(
            "{name} must have shape ({d}, {d}), got {:?}",
            array.shape()
        )));
    }
    Ok(row_major(&name, &array)?.into_owned())
}

/// A payoff parsed from `kind` and the arrays of `payload`, for `d` risk factors.
///
/// Kinds: `"linear"` with `payload["weights"]` of shape `(d,)`; `"quadratic"` with
/// `payload["delta"]` of shape `(d,)` and `payload["gamma"]` of shape `(d, d)`;
/// `"black_scholes"` with per-position `factor` (indices), `spot`, `strike`,
/// `vol`, `rate`, `expiry`, `quantity`, `call` (1.0 for a call, else a put),
/// plus scalars `returns` (0 log, 1 simple, 2 absolute) and `elapsed` (years to
/// the horizon); `"terminal"` with per-position `factor`, `strike`, `quantity`,
/// `premium`, `call`.
enum PayoffArgs {
    Linear {
        weights: Vec<f64>,
    },
    Quadratic {
        delta: Vec<f64>,
        gamma: Vec<f64>,
    },
    BlackScholes {
        dim: usize,
        factor: Vec<usize>,
        call: Vec<bool>,
        spot: Vec<f64>,
        strike: Vec<f64>,
        vol: Vec<f64>,
        rate: Vec<f64>,
        expiry: Vec<f64>,
        quantity: Vec<f64>,
        v0: Vec<f64>,
        returns: simulate::Returns,
        elapsed: f64,
    },
    Terminal {
        dim: usize,
        factor: Vec<usize>,
        call: Vec<bool>,
        strike: Vec<f64>,
        quantity: Vec<f64>,
        premium: Vec<f64>,
    },
}

impl PayoffArgs {
    fn parse(kind: &str, payload: &Bound<'_, PyDict>, d: usize) -> PyResult<Self> {
        match kind {
            "linear" => Ok(PayoffArgs::Linear {
                weights: payload_vector(payload, "weights", d)?,
            }),
            "quadratic" => Ok(PayoffArgs::Quadratic {
                delta: payload_vector(payload, "delta", d)?,
                gamma: payload_matrix(payload, "gamma", d)?,
            }),
            "black_scholes" => {
                let [spot, strike, vol, rate, expiry, quantity, _call, _factor] = position_arrays(
                    payload,
                    [
                        "spot", "strike", "vol", "rate", "expiry", "quantity", "call", "factor",
                    ],
                )?;
                let factor = factor_indices(payload, d)?;
                let call = call_flags(payload, "call")?;
                let returns = match payload_scalar(payload, "returns")? {
                    0.0 => simulate::Returns::Log,
                    1.0 => simulate::Returns::Simple,
                    2.0 => simulate::Returns::Absolute,
                    v => {
                        return Err(PyValueError::new_err(format!(
                            "payload[\"returns\"] must be 0, 1 or 2, got {v}"
                        )));
                    }
                };
                let elapsed = payload_scalar(payload, "elapsed")?;
                if elapsed.is_nan() || elapsed < 0.0 {
                    return Err(PyValueError::new_err("payload[\"elapsed\"] must be >= 0"));
                }
                let valid = |x: &Vec<f64>, ok: fn(f64) -> bool| x.iter().all(|&v| ok(v));
                if !(valid(&spot, |v| v.is_finite() && v > 0.0)
                    && valid(&strike, |v| v.is_finite() && v > 0.0)
                    && valid(&vol, |v| v.is_finite() && v > 0.0)
                    && valid(&rate, f64::is_finite)
                    && valid(&expiry, |v| v.is_finite() && v > 0.0)
                    && valid(&quantity, f64::is_finite))
                {
                    return Err(PyValueError::new_err(
                        "option spot, strike, vol and expiry must be positive and finite, \
                         rate and quantity finite",
                    ));
                }
                let v0 = (0..spot.len())
                    .map(|i| {
                        simulate::option_value(
                            call[i], spot[i], strike[i], vol[i], rate[i], expiry[i],
                        )
                    })
                    .collect();
                Ok(PayoffArgs::BlackScholes {
                    dim: d,
                    factor,
                    call,
                    spot,
                    strike,
                    vol,
                    rate,
                    expiry,
                    quantity,
                    v0,
                    returns,
                    elapsed,
                })
            }
            "terminal" => {
                let [strike, quantity, premium, _call, _factor] =
                    position_arrays(payload, ["strike", "quantity", "premium", "call", "factor"])?;
                let factor = factor_indices(payload, d)?;
                let call = call_flags(payload, "call")?;
                if ![&strike, &quantity, &premium]
                    .iter()
                    .all(|x| x.iter().all(|v| v.is_finite()))
                {
                    return Err(PyValueError::new_err(
                        "terminal strike, quantity and premium must be finite",
                    ));
                }
                Ok(PayoffArgs::Terminal {
                    dim: d,
                    factor,
                    call,
                    strike,
                    quantity,
                    premium,
                })
            }
            _ => Err(PyValueError::new_err(format!(
                "unknown payoff kind {kind:?}"
            ))),
        }
    }

    /// The payoff of the engine, borrowing the parsed arrays.
    fn payoff(&self) -> simulate::Payoff<'_> {
        match self {
            PayoffArgs::Linear { weights } => simulate::Payoff::Linear { weights },
            PayoffArgs::Quadratic { delta, gamma } => simulate::Payoff::Quadratic { delta, gamma },
            PayoffArgs::BlackScholes {
                dim,
                factor,
                call,
                spot,
                strike,
                vol,
                rate,
                expiry,
                quantity,
                v0,
                returns,
                elapsed,
            } => simulate::Payoff::BlackScholes(simulate::OptionBook {
                dim: *dim,
                factor,
                spot,
                strike,
                vol,
                rate,
                expiry,
                quantity,
                call,
                v0,
                returns: *returns,
                elapsed: *elapsed,
            }),
            PayoffArgs::Terminal {
                dim,
                factor,
                call,
                strike,
                quantity,
                premium,
            } => simulate::Payoff::Terminal(simulate::TerminalBook {
                dim: *dim,
                factor,
                strike,
                quantity,
                premium,
                call,
            }),
        }
    }
}

/// Losses of the payoff `kind` (with arrays in `payload`) under the model; see
/// [`PayoffArgs`] for the kinds.
#[pyfunction]
#[pyo3(signature = (kind, payload, mu, chol, df, n, seed, threads=None, horizon=1))]
#[allow(clippy::too_many_arguments)]
fn simulate_losses<'py>(
    py: Python<'py>,
    kind: &str,
    payload: &Bound<'py, PyDict>,
    mu: PyReadonlyArray1<'py, f64>,
    chol: PyReadonlyArray2<'py, f64>,
    df: Option<f64>,
    n: usize,
    seed: u64,
    threads: Option<usize>,
    horizon: usize,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let mu = mu.as_slice()?;
    let chol = check_model(mu, &chol, df, horizon)?;
    let model = simulate::Model {
        mu,
        chol: &chol,
        df,
    };
    check_size(n, 1)?;
    let payoff = PayoffArgs::parse(kind, payload, mu.len())?;
    let payoff = payoff.payoff();
    let pool = build_pool(threads)?;
    let losses =
        py.detach(|| pool.install(|| simulate::simulate_losses(&model, &payoff, n, horizon, seed)));
    Ok(losses.into_pyarray(py))
}

/// Returns accumulated over `horizon` periods, shape `(n, d)`: scenarios
/// `start..start + n` of the stream, `start` a multiple of 2^14.
#[pyfunction]
#[pyo3(signature = (mu, chol, df, n, seed, threads=None, horizon=1, start=0))]
#[allow(clippy::too_many_arguments)]
fn simulate_returns<'py>(
    py: Python<'py>,
    mu: PyReadonlyArray1<'py, f64>,
    chol: PyReadonlyArray2<'py, f64>,
    df: Option<f64>,
    n: usize,
    seed: u64,
    threads: Option<usize>,
    horizon: usize,
    start: usize,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let mu = mu.as_slice()?;
    let chol = check_model(mu, &chol, df, horizon)?;
    check_start(start)?;
    let d = mu.len();
    check_size(n, d)?;
    let model = simulate::Model {
        mu,
        chol: &chol,
        df,
    };
    let pool = build_pool(threads)?;
    let returns = py.detach(|| {
        pool.install(|| simulate::simulate_returns_from(&model, start, n, horizon, seed))
    });
    returns.into_pyarray(py).reshape([n, d])
}

/// Losses of the payoff `kind` under the circular block bootstrap of the rows of
/// `history`, shape `(T, d)`, with blocks of `block` rows (1 to `T`).
#[pyfunction]
#[pyo3(signature = (kind, payload, history, block, n, seed, threads=None, horizon=1))]
#[allow(clippy::too_many_arguments)]
fn bootstrap_losses<'py>(
    py: Python<'py>,
    kind: &str,
    payload: &Bound<'py, PyDict>,
    history: &Bound<'py, PyAny>,
    block: usize,
    n: usize,
    seed: u64,
    threads: Option<usize>,
    horizon: usize,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let history = matrix("history", history)?;
    let rows = row_major("history", &history)?;
    let model = bootstrap_model(&rows, history.shape(), block, horizon)?;
    check_size(n, 1)?;
    let payoff = PayoffArgs::parse(kind, payload, model.dim)?;
    let payoff = payoff.payoff();
    let pool = build_pool(threads)?;
    let losses = py
        .detach(|| pool.install(|| simulate::bootstrap_losses(&model, &payoff, n, horizon, seed)));
    Ok(losses.into_pyarray(py))
}

/// Bootstrapped returns accumulated over `horizon` periods, shape `(n, d)`:
/// scenarios `start..start + n` of the stream of `bootstrap_losses`, `start` a
/// multiple of 2^14.
#[pyfunction]
#[pyo3(signature = (history, block, n, seed, threads=None, horizon=1, start=0))]
#[allow(clippy::too_many_arguments)]
fn bootstrap_returns<'py>(
    py: Python<'py>,
    history: &Bound<'py, PyAny>,
    block: usize,
    n: usize,
    seed: u64,
    threads: Option<usize>,
    horizon: usize,
    start: usize,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let history = matrix("history", history)?;
    let rows = row_major("history", &history)?;
    let model = bootstrap_model(&rows, history.shape(), block, horizon)?;
    check_start(start)?;
    let d = model.dim;
    check_size(n, d)?;
    let pool = build_pool(threads)?;
    let returns = py.detach(|| {
        pool.install(|| simulate::bootstrap_returns_from(&model, start, n, horizon, seed))
    });
    returns.into_pyarray(py).reshape([n, d])
}

/// Losses of the payoff `kind` for each row of the accumulated `returns`, shape `(n, d)`.
#[pyfunction]
#[pyo3(signature = (kind, payload, returns, threads=None))]
fn payoff_losses<'py>(
    py: Python<'py>,
    kind: &str,
    payload: &Bound<'py, PyDict>,
    returns: &Bound<'py, PyAny>,
    threads: Option<usize>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let returns = matrix("returns", returns)?;
    let d = returns.shape()[1];
    if d == 0 {
        return Err(PyValueError::new_err(
            "returns must have at least one column",
        ));
    }
    let rows = row_major("returns", &returns)?;
    let payoff = PayoffArgs::parse(kind, payload, d)?;
    let payoff = payoff.payoff();
    let pool = build_pool(threads)?;
    let losses = py.detach(|| pool.install(|| simulate::payoff_losses(&payoff, &rows)));
    Ok(losses.into_pyarray(py))
}

// Returns the fields of `estimate::TailStats` in order.
#[pyfunction]
fn tail_stats(
    py: Python<'_>,
    losses: PyReadonlyArray1<'_, f64>,
    k_lo: usize,
    k: usize,
    k_hi: usize,
) -> PyResult<(f64, f64, f64, f64, f64)> {
    let losses = losses.as_slice()?;
    if losses.len() < 2 || !(k_lo <= k && k <= k_hi && k_hi < losses.len()) {
        return Err(PyValueError::new_err(
            "need at least 2 losses and ranks k_lo <= k <= k_hi < len(losses)",
        ));
    }
    let s = py.detach(|| estimate::tail_stats(losses, k_lo, k, k_hi));
    Ok((s.q_lo, s.q, s.q_hi, s.excess_mean, s.excess_var))
}

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(simulate_losses, m)?)?;
    m.add_function(wrap_pyfunction!(simulate_returns, m)?)?;
    m.add_function(wrap_pyfunction!(bootstrap_losses, m)?)?;
    m.add_function(wrap_pyfunction!(bootstrap_returns, m)?)?;
    m.add_function(wrap_pyfunction!(payoff_losses, m)?)?;
    m.add_function(wrap_pyfunction!(tail_stats, m)?)?;
    m.add("SPOT_MAX", simulate::SPOT_MAX)?;
    Ok(())
}
