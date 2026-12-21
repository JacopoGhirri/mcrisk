//! Monte Carlo simulation of portfolio losses and returns.
//!
//! Asset returns are `R = mu + s * L z`, with `z ~ N(0, I)` and `L` the
//! Cholesky factor of the dispersion matrix. For the Gaussian model `s = 1`;
//! for the multivariate Student-t model `s = sqrt(df / W)` with `W ~ chi2(df)`.
//! The portfolio loss over one period is `-w . R`; over `horizon` periods it is
//! `-w . (R_1 + ... + R_horizon)`, with independent draws for each period.
//! Non-linear payoffs are applied once to the accumulated return.
//!
//! The bootstrap model draws the periods from the rows of a history instead, in
//! circular blocks of consecutive rows (see [`Bootstrap`]). Both models share the
//! chunk and stream scheme and the payoffs.

use rand::SeedableRng;
use rand::distr::Uniform;
use rand_chacha::ChaCha8Rng;
use rand_distr::{ChiSquared, Distribution, StandardNormal};
use rayon::prelude::*;

/// Scenarios per RNG stream. Fixed so results do not depend on the thread count.
pub const CHUNK: usize = 1 << 14;

/// The return model: `R = mu + s * L z` per period.
pub struct Model<'a> {
    pub mu: &'a [f64],
    /// Lower-triangular Cholesky factor, row-major `d x d`.
    pub chol: &'a [f64],
    /// Degrees of freedom; `None` means Gaussian.
    pub df: Option<f64>,
}

impl Model<'_> {
    pub fn dim(&self) -> usize {
        self.mu.len()
    }
}

/// Circular block bootstrap of the rows of a history of returns.
///
/// A scenario takes `block` consecutive rows from a uniformly drawn start (row 0
/// follows the last row), then draws a new start, until the horizon is filled; the
/// last block is cut short. `block = 1` draws the rows independently.
pub struct Bootstrap<'a> {
    /// Returns per period, row-major `rows x dim`, oldest first.
    pub history: &'a [f64],
    /// Number of risk factors, at least 1.
    pub dim: usize,
    /// Block length, from 1 to the number of rows.
    pub block: usize,
}

impl Bootstrap<'_> {
    /// Number of rows of the history.
    pub fn rows(&self) -> usize {
        self.history.len() / self.dim
    }
}

/// Maps the return accumulated over the horizon to a loss.
///
/// Variants other than `Linear` are evaluated on the accumulated return
/// `R_1 + ... + R_horizon`; `Linear` is additive, so it sums per-period
/// losses instead (the same value, with a fixed arithmetic order).
pub enum Payoff<'a> {
    /// Loss `-weights . R`.
    Linear { weights: &'a [f64] },
    /// Delta-gamma loss `-(delta . R + R' gamma R / 2)`, with `gamma` row-major
    /// `d x d` and symmetric.
    Quadratic { delta: &'a [f64], gamma: &'a [f64] },
    /// Book of European options revalued at the horizon, loss `-sum q (V_h - V_0)`.
    BlackScholes(OptionBook<'a>),
    /// Terminal payoffs on the accumulated return, loss `-sum q (max(+-(R - K), 0) - premium)`.
    Terminal(TerminalBook<'a>),
}

/// How the accumulated return `x` of a factor maps to the spot at the horizon.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Returns {
    /// `S0 exp(x)`.
    Log,
    /// `max(S0 (1 + x), 0)`.
    Simple,
    /// `max(S0 + x, 0)`.
    Absolute,
}

/// The largest spot a far-tail draw can move an underlying to (or its current
/// spot, if larger). Far enough below `f64::MAX` that `quantity * value` stays
/// finite for any realistic quantity, so far-tail draws give finite losses.
pub const SPOT_MAX: f64 = 1e250;

impl Returns {
    /// The spot at the horizon, in `[0, max(SPOT_MAX, s0)]`. `s0 > 0`.
    fn spot(self, s0: f64, x: f64) -> f64 {
        let cap = SPOT_MAX.max(s0);
        let s = match self {
            // The exponent is capped first so that S0 exp(x) rarely overflows; an
            // overflow left (S0 tiny, x > 709) is inf, which the clamp maps to cap.
            Returns::Log => s0 * x.min((cap / s0).ln()).exp(),
            Returns::Simple => s0 * (1.0 + x),
            Returns::Absolute => s0 + x,
        };
        s.clamp(0.0, cap)
    }
}

/// Black-Scholes European options, position `i` on factor `factor[i]`.
///
/// All slices have one entry per position. `v0` is the current value of each
/// position's option (see [`option_value`]). `elapsed` is the time between now
/// and the horizon, in years; the remaining expiry is `max(expiry - elapsed, 0)`,
/// and a position with none left is worth its intrinsic value.
pub struct OptionBook<'a> {
    /// Number of risk factors the payoff expects.
    pub dim: usize,
    pub factor: &'a [usize],
    pub spot: &'a [f64],
    pub strike: &'a [f64],
    pub vol: &'a [f64],
    pub rate: &'a [f64],
    pub expiry: &'a [f64],
    pub quantity: &'a [f64],
    pub call: &'a [bool],
    pub v0: &'a [f64],
    pub returns: Returns,
    pub elapsed: f64,
}

/// Terminal call/put payoffs on the accumulated return of `factor[i]`.
pub struct TerminalBook<'a> {
    /// Number of risk factors the payoff expects.
    pub dim: usize,
    pub factor: &'a [usize],
    pub strike: &'a [f64],
    pub quantity: &'a [f64],
    pub premium: &'a [f64],
    pub call: &'a [bool],
}

/// Standard normal CDF.
pub fn norm_cdf(x: f64) -> f64 {
    0.5 * libm::erfc(-x * std::f64::consts::FRAC_1_SQRT_2)
}

/// Black-Scholes value of a European option with `tau` years left; the
/// intrinsic value when `tau <= 0`. `spot >= 0` (zero is allowed).
pub fn option_value(call: bool, spot: f64, strike: f64, vol: f64, rate: f64, tau: f64) -> f64 {
    if tau <= 0.0 {
        return if call {
            (spot - strike).max(0.0)
        } else {
            (strike - spot).max(0.0)
        };
    }
    let sd = vol * tau.sqrt();
    let d1 = ((spot / strike).ln() + (rate + 0.5 * vol * vol) * tau) / sd;
    let d2 = d1 - sd;
    let disc = strike * (-rate * tau).exp();
    if call {
        spot * norm_cdf(d1) - disc * norm_cdf(d2)
    } else {
        disc * norm_cdf(-d2) - spot * norm_cdf(-d1)
    }
}

impl Payoff<'_> {
    /// Number of risk factors the payoff expects.
    pub fn dim(&self) -> usize {
        match self {
            Payoff::Linear { weights } => weights.len(),
            Payoff::Quadratic { delta, .. } => delta.len(),
            Payoff::BlackScholes(book) => book.dim,
            Payoff::Terminal(book) => book.dim,
        }
    }

    /// Loss for the accumulated return `r` (length `dim()`).
    // Inlined into each of its loops: a call per scenario costs 5 to 10% of a run.
    #[inline(always)]
    pub fn loss(&self, r: &[f64]) -> f64 {
        match self {
            Payoff::Linear { weights } => -weights.iter().zip(r).map(|(w, x)| w * x).sum::<f64>(),
            Payoff::Quadratic { delta, gamma } => {
                let d = delta.len();
                let mut linear = 0.0;
                let mut quad = 0.0;
                for (i, (di, ri)) in delta.iter().zip(r).enumerate() {
                    linear += di * ri;
                    let row = &gamma[i * d..(i + 1) * d];
                    quad += ri * row.iter().zip(r).map(|(g, rj)| g * rj).sum::<f64>();
                }
                -(linear + 0.5 * quad)
            }
            Payoff::BlackScholes(b) => {
                let mut pnl = 0.0;
                for i in 0..b.factor.len() {
                    let s = b.returns.spot(b.spot[i], r[b.factor[i]]);
                    let tau = (b.expiry[i] - b.elapsed).max(0.0);
                    let v = option_value(b.call[i], s, b.strike[i], b.vol[i], b.rate[i], tau);
                    pnl += b.quantity[i] * (v - b.v0[i]);
                }
                -pnl
            }
            Payoff::Terminal(b) => {
                let mut pnl = 0.0;
                for i in 0..b.factor.len() {
                    let x = r[b.factor[i]] - b.strike[i];
                    let intrinsic = if b.call[i] { x } else { -x }.max(0.0);
                    pnl += b.quantity[i] * (intrinsic - b.premium[i]);
                }
                -pnl
            }
        }
    }
}

/// Draws the returns of a scenario one period at a time.
trait PathSampler {
    /// Begin a new scenario; called once before its periods.
    fn start_path(&mut self);

    /// Write the next period of returns into `ret`.
    fn period(&mut self, rng: &mut ChaCha8Rng, ret: &mut [f64]);
}

/// Draws independent periods from a [`Model`].
struct Sampler<'a> {
    model: &'a Model<'a>,
    chi2: Option<ChiSquared<f64>>,
    z: Vec<f64>,
}

impl<'a> Sampler<'a> {
    fn new(model: &'a Model<'a>) -> Self {
        let chi2 = model
            .df
            .map(|df| ChiSquared::new(df).expect("df must be positive"));
        Sampler {
            model,
            chi2,
            z: vec![0.0; model.dim()],
        }
    }
}

impl PathSampler for Sampler<'_> {
    fn start_path(&mut self) {} // the periods are independent

    fn period(&mut self, rng: &mut ChaCha8Rng, ret: &mut [f64]) {
        let m = self.model;
        let d = m.dim();
        self.z
            .iter_mut()
            .for_each(|zi| *zi = StandardNormal.sample(rng));
        let s = match (m.df, &self.chi2) {
            (Some(df), Some(chi2)) => (df / chi2.sample(rng)).sqrt(),
            _ => 1.0,
        };
        for j in 0..d {
            let row = &m.chol[j * d..j * d + j + 1];
            let lz: f64 = row.iter().zip(&self.z).map(|(l, zk)| l * zk).sum();
            ret[j] = m.mu[j] + s * lz;
        }
    }
}

/// Reads periods from the history of a [`Bootstrap`], one draw per block.
struct BootstrapSampler<'a> {
    history: &'a [f64],
    dim: usize,
    block: usize,
    /// Start row of a block, as `u64` so that streams do not depend on the platform.
    start: Uniform<u64>,
    /// Offset in `history` of the next row.
    next: usize,
    /// Rows left in the current block.
    left: usize,
}

impl<'a> BootstrapSampler<'a> {
    fn new(model: &Bootstrap<'a>) -> Self {
        BootstrapSampler {
            history: model.history,
            dim: model.dim,
            block: model.block,
            start: Uniform::new(0, model.rows() as u64).expect("history must have rows"),
            next: 0,
            left: 0,
        }
    }
}

impl PathSampler for BootstrapSampler<'_> {
    fn start_path(&mut self) {
        self.left = 0; // drop the rest of the last block
    }

    fn period(&mut self, rng: &mut ChaCha8Rng, ret: &mut [f64]) {
        if self.left == 0 {
            self.next = self.start.sample(rng) as usize * self.dim;
            self.left = self.block;
        }
        let end = self.next + self.dim;
        ret.copy_from_slice(&self.history[self.next..end]);
        self.next = if end == self.history.len() { 0 } else { end };
        self.left -= 1;
    }
}

fn chunk_rng(seed: u64, stream: usize) -> ChaCha8Rng {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    rng.set_stream(stream as u64);
    rng
}

/// Simulate `n` losses of `payoff` under `model` over `horizon` periods (at least 1).
///
/// Chunk `i` draws from ChaCha stream `i` of `seed`. Each scenario draws its
/// periods in turn, so `horizon = 1` gives the one-period losses.
pub fn simulate_losses(
    model: &Model,
    payoff: &Payoff,
    n: usize,
    horizon: usize,
    seed: u64,
) -> Vec<f64> {
    assert_eq!(
        model.dim(),
        payoff.dim(),
        "model and payoff dimensions differ"
    );
    losses_with(|| Sampler::new(model), payoff, n, horizon, seed, false)
}

/// Simulate `n` losses of `payoff` under the bootstrap `model` over `horizon`
/// periods (at least 1), with the chunk and stream scheme of [`simulate_losses`].
pub fn bootstrap_losses(
    model: &Bootstrap,
    payoff: &Payoff,
    n: usize,
    horizon: usize,
    seed: u64,
) -> Vec<f64> {
    check_bootstrap(model);
    assert_eq!(
        model.dim,
        payoff.dim(),
        "model and payoff dimensions differ"
    );
    let Payoff::Linear { weights } = payoff else {
        return losses_with(
            || BootstrapSampler::new(model),
            payoff,
            n,
            horizon,
            seed,
            false,
        );
    };
    // A linear P&L is additive: bootstrap the P&L of the rows, a one-factor history
    // with weight 1, so that the cost per period does not depend on `dim`.
    let pnl: Vec<f64> = model
        .history
        .chunks(model.dim)
        .map(|row| weights.iter().zip(row).map(|(w, r)| w * r).sum())
        .collect();
    let model = Bootstrap {
        history: &pnl,
        dim: 1,
        block: model.block,
    };
    let payoff = Payoff::Linear { weights: &[1.0] };
    losses_with(
        || BootstrapSampler::new(&model),
        &payoff,
        n,
        horizon,
        seed,
        false,
    )
}

fn check_bootstrap(model: &Bootstrap) {
    assert!(
        model.dim >= 1 && model.history.len() % model.dim == 0,
        "history must be rows x dim"
    );
    assert!(
        (1..=model.rows()).contains(&model.block),
        "block must be from 1 to the number of rows"
    );
}

/// Losses of `payoff` on the paths of `sampler` (one sampler per chunk).
///
/// `accumulate` forces the general path for a linear payoff.
fn losses_with<S: PathSampler>(
    sampler: impl Fn() -> S + Sync,
    payoff: &Payoff,
    n: usize,
    horizon: usize,
    seed: u64,
    accumulate: bool,
) -> Vec<f64> {
    assert!(horizon >= 1, "horizon must be at least 1");
    let mut losses = vec![0.0; n];
    losses
        .par_chunks_mut(CHUNK)
        .enumerate()
        .for_each(|(stream, chunk)| {
            let mut rng = chunk_rng(seed, stream);
            let mut sampler = sampler();
            match payoff {
                Payoff::Linear { weights } if !accumulate => {
                    fill_linear(&mut sampler, weights, chunk, horizon, &mut rng)
                }
                _ => fill_accumulated(&mut sampler, payoff, chunk, horizon, &mut rng),
            }
        });
    losses
}

/// The loss of `payoff` for each row of the accumulated `returns`, row-major
/// `n x d` with `d = payoff.dim()` at least 1.
pub fn payoff_losses(payoff: &Payoff, returns: &[f64]) -> Vec<f64> {
    let d = payoff.dim();
    assert!(d >= 1 && returns.len() % d == 0, "returns must be n x d");
    let mut losses = vec![0.0; returns.len() / d];
    losses
        .par_chunks_mut(CHUNK)
        .enumerate()
        .for_each(|(i, chunk)| {
            let rows = returns[i * CHUNK * d..].chunks_exact(d);
            chunk
                .iter_mut()
                .zip(rows)
                .for_each(|(loss, r)| *loss = payoff.loss(r));
        });
    losses
}

/// Linear losses, summed period by period (no accumulated-return buffer).
fn fill_linear<S: PathSampler>(
    sampler: &mut S,
    weights: &[f64],
    out: &mut [f64],
    horizon: usize,
    rng: &mut ChaCha8Rng,
) {
    let mut ret = vec![0.0; weights.len()];
    for loss in out {
        sampler.start_path();
        let mut pnl = 0.0;
        for _ in 0..horizon {
            sampler.period(rng, &mut ret);
            for (w, r) in weights.iter().zip(&ret) {
                pnl += w * r;
            }
        }
        *loss = -pnl;
    }
}

/// General path: accumulate the return over the horizon, then apply the payoff once.
fn fill_accumulated<S: PathSampler>(
    sampler: &mut S,
    payoff: &Payoff,
    out: &mut [f64],
    horizon: usize,
    rng: &mut ChaCha8Rng,
) {
    let d = payoff.dim();
    let mut ret = vec![0.0; d];
    let mut acc = vec![0.0; d];
    for loss in out {
        sampler.start_path();
        acc.iter_mut().for_each(|a| *a = 0.0);
        for _ in 0..horizon {
            sampler.period(rng, &mut ret);
            acc.iter_mut().zip(&ret).for_each(|(a, r)| *a += r);
        }
        *loss = payoff.loss(&acc);
    }
}

/// Simulate `n` accumulated returns over `horizon` periods, row-major `n x d`.
///
/// Same chunk and stream scheme as [`simulate_losses`], so a seed gives the
/// same returns whatever the thread count.
pub fn simulate_returns(model: &Model, n: usize, horizon: usize, seed: u64) -> Vec<f64> {
    simulate_returns_from(model, 0, n, horizon, seed)
}

/// Scenarios `start..start + n` of [`simulate_returns`], row-major `n x d`.
///
/// `start` must be a multiple of the chunk size (2^14 scenarios), so the
/// result equals the matching rows of `simulate_returns` for any larger `n`.
pub fn simulate_returns_from(
    model: &Model,
    start: usize,
    n: usize,
    horizon: usize,
    seed: u64,
) -> Vec<f64> {
    returns_with(|| Sampler::new(model), model.dim(), start, n, horizon, seed)
}

/// Scenarios `start..start + n` of the returns accumulated over `horizon` periods
/// under the bootstrap `model`, row-major `n x dim`.
///
/// The draws are those of [`bootstrap_losses`] for the same seed; `start` is as in
/// [`simulate_returns_from`].
pub fn bootstrap_returns_from(
    model: &Bootstrap,
    start: usize,
    n: usize,
    horizon: usize,
    seed: u64,
) -> Vec<f64> {
    check_bootstrap(model);
    returns_with(
        || BootstrapSampler::new(model),
        model.dim,
        start,
        n,
        horizon,
        seed,
    )
}

/// Accumulated `d`-factor returns on the paths of `sampler` (one sampler per chunk).
fn returns_with<S: PathSampler>(
    sampler: impl Fn() -> S + Sync,
    d: usize,
    start: usize,
    n: usize,
    horizon: usize,
    seed: u64,
) -> Vec<f64> {
    assert!(horizon >= 1, "horizon must be at least 1");
    assert!(start % CHUNK == 0, "start must be a multiple of {CHUNK}");
    let first = start / CHUNK;
    let mut out = vec![0.0; n.checked_mul(d).expect("n x d overflows")];
    if d == 0 {
        return out;
    }
    out.par_chunks_mut(CHUNK * d)
        .enumerate()
        .for_each(|(i, chunk)| {
            let mut rng = chunk_rng(seed, first + i);
            let mut sampler = sampler();
            let mut ret = vec![0.0; d];
            for row in chunk.chunks_mut(d) {
                sampler.start_path();
                for _ in 0..horizon {
                    sampler.period(&mut rng, &mut ret);
                    row.iter_mut().zip(&ret).for_each(|(a, r)| *a += r);
                }
            }
        });
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::Rng;

    fn model(df: Option<f64>) -> Model<'static> {
        // Two assets, Sigma = [[1, 0.5], [0.5, 1]]: L = [[1, 0], [0.5, sqrt(0.75)]].
        const CHOL: [f64; 4] = [1.0, 0.0, 0.5, 0.866_025_403_784_438_6];
        Model {
            mu: &[0.1, -0.1],
            chol: &CHOL,
            df,
        }
    }

    const W: Payoff<'static> = Payoff::Linear {
        weights: &[1.0, 1.0],
    };

    fn pool(threads: usize) -> rayon::ThreadPool {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
    }

    fn run(p: &Model, horizon: usize, threads: usize) -> Vec<f64> {
        pool(threads).install(|| simulate_losses(p, &W, 100_000, horizon, 7))
    }

    fn mean_and_variance(x: &[f64]) -> (f64, f64) {
        let n = x.len() as f64;
        let mean = x.iter().sum::<f64>() / n;
        let var = x.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / n;
        (mean, var)
    }

    #[test]
    fn reproducible_across_thread_counts() {
        let p = model(Some(5.0));
        assert_eq!(run(&p, 1, 1), run(&p, 1, 4));
        assert_eq!(run(&p, 5, 1), run(&p, 5, 4));
    }

    #[test]
    fn gaussian_moments() {
        // Loss = -(z1 + 0.5 z1 + 0.866 z2) has mean 0 and variance w' Sigma w = 3.
        let (mean, var) = mean_and_variance(&run(&model(None), 1, 4));
        assert!(mean.abs() < 0.03, "mean {mean}");
        assert!((var - 3.0).abs() < 0.05, "var {var}");
    }

    #[test]
    fn multi_period_moments() {
        // Independent periods add up: variance 5 * 3 (Gaussian), 5 * 3 * df / (df - 2) (t).
        let (mean, var) = mean_and_variance(&run(&model(None), 5, 4));
        assert!(mean.abs() < 0.07, "mean {mean}");
        assert!((var - 15.0).abs() < 0.25, "var {var}");
        let (mean, var) = mean_and_variance(&run(&model(Some(5.0)), 5, 4));
        assert!(mean.abs() < 0.09, "mean {mean}");
        assert!((var - 25.0).abs() < 0.8, "var {var}");
    }

    #[test]
    fn accumulated_path_matches_linear_path() {
        // Same draws, different summation order: equal up to rounding.
        for df in [None, Some(5.0)] {
            for horizon in [1, 5] {
                let m = model(df);
                let fast = losses_with(|| Sampler::new(&m), &W, 50_000, horizon, 7, false);
                let slow = losses_with(|| Sampler::new(&m), &W, 50_000, horizon, 7, true);
                for (a, b) in fast.iter().zip(&slow) {
                    assert!((a - b).abs() < 1e-12, "{a} vs {b}");
                }
            }
        }
    }

    #[test]
    fn returns_are_reproducible_and_have_the_right_moments() {
        let m = model(None);
        let run = |threads| pool(threads).install(|| simulate_returns(&m, 100_000, 5, 7));
        let r = run(1);
        assert_eq!(r, run(4));
        assert_eq!(r.len(), 200_000);
        // Per factor: mean 5 mu, variance 5.
        let col0: Vec<f64> = r.chunks(2).map(|row| row[0]).collect();
        let (mean, var) = mean_and_variance(&col0);
        assert!((mean - 0.5).abs() < 0.03, "mean {mean}");
        assert!((var - 5.0).abs() < 0.1, "var {var}");
    }

    #[test]
    fn quadratic_with_zero_gamma_matches_linear() {
        let gamma = [0.0; 4];
        let q = Payoff::Quadratic {
            delta: &[1.0, 1.0],
            gamma: &gamma,
        };
        for df in [None, Some(5.0)] {
            for horizon in [1, 5] {
                let m = model(df);
                let lin = losses_with(|| Sampler::new(&m), &W, 50_000, horizon, 7, true);
                let quad = simulate_losses(&m, &q, 50_000, horizon, 7);
                for (a, b) in lin.iter().zip(&quad) {
                    assert!((a - b).abs() < 1e-12, "{a} vs {b}");
                }
            }
        }
    }

    #[test]
    fn quadratic_loss_value() {
        // P&L = 1*0.5 + 2*(-1) + 0.5 * (2*0.25 + 2*1*0.5*(-1) + 3*1) = -1.5 + 1.25
        let gamma = [2.0, 1.0, 1.0, 3.0];
        let q = Payoff::Quadratic {
            delta: &[1.0, 2.0],
            gamma: &gamma,
        };
        assert!((q.loss(&[0.5, -1.0]) - 0.25).abs() < 1e-15);
    }

    #[test]
    fn quadratic_gaussian_moments() {
        // R ~ N(mu, Sigma): E[loss] = -(delta.mu + mu'G mu / 2 + tr(G S) / 2).
        let gamma = [2.0, 0.5, 0.5, -1.0];
        let delta = [1.0, -2.0];
        let q = Payoff::Quadratic {
            delta: &delta,
            gamma: &gamma,
        };
        let (mu, s) = ([0.1, -0.1], [1.0, 0.5, 0.5, 1.0]);
        let gm = [
            gamma[0] * mu[0] + gamma[1] * mu[1],
            gamma[2] * mu[0] + gamma[3] * mu[1],
        ];
        let tr: f64 = (0..2)
            .map(|i| (0..2).map(|j| gamma[i * 2 + j] * s[j * 2 + i]).sum::<f64>())
            .sum();
        let expected = -(delta[0] * mu[0]
            + delta[1] * mu[1]
            + 0.5 * (mu[0] * gm[0] + mu[1] * gm[1])
            + 0.5 * tr);
        let losses = pool(4).install(|| simulate_losses(&model(None), &q, 400_000, 1, 3));
        let (mean, _) = mean_and_variance(&losses);
        assert!((mean - expected).abs() < 0.02, "{mean} vs {expected}");
        let a = pool(1).install(|| simulate_losses(&model(None), &q, 100_000, 3, 3));
        let b = pool(4).install(|| simulate_losses(&model(None), &q, 100_000, 3, 3));
        assert_eq!(a, b);
    }

    #[test]
    fn returns_agree_with_losses() {
        // Linear loss -(w . R) from the returns matches the simulated loss.
        let m = model(Some(5.0));
        let r = simulate_returns(&m, 20_000, 3, 9);
        let l = simulate_losses(&m, &W, 20_000, 3, 9);
        for (row, loss) in r.chunks(2).zip(&l) {
            assert!((W.loss(row) - loss).abs() < 1e-12);
        }
    }

    fn bs_book<'a>(
        v0: &'a [f64],
        returns: Returns,
        elapsed: f64,
        call: &'a [bool],
    ) -> OptionBook<'a> {
        OptionBook {
            dim: 2,
            factor: &[0, 1],
            spot: &[100.0, 50.0],
            strike: &[95.0, 55.0],
            vol: &[0.2, 0.3],
            rate: &[0.03, 0.01],
            expiry: &[0.5, 0.25],
            quantity: &[2.0, -3.0],
            call,
            v0,
            returns,
            elapsed,
        }
    }

    #[test]
    fn norm_cdf_values() {
        assert!((norm_cdf(0.0) - 0.5).abs() < 1e-16);
        assert!((norm_cdf(1.0) - 0.841_344_746_068_542_9).abs() < 1e-15);
        assert!((norm_cdf(-8.0) - 6.220_960_574_271_785e-16).abs() < 1e-28);
        assert_eq!(norm_cdf(-40.0), 0.0);
        assert_eq!(norm_cdf(40.0), 1.0);
    }

    #[test]
    fn option_value_known_price_and_parity() {
        // Hull: S=42, K=40, r=10%, vol=20%, T=0.5: call 4.759422, put 0.808599.
        let c = option_value(true, 42.0, 40.0, 0.2, 0.1, 0.5);
        let p = option_value(false, 42.0, 40.0, 0.2, 0.1, 0.5);
        assert!((c - 4.759_422_392_871_532).abs() < 1e-9, "{c}");
        assert!((p - 0.808_599_372_900_087).abs() < 1e-9, "{p}");
        assert!((c - p - (42.0 - 40.0 * (-0.05f64).exp())).abs() < 1e-12);
        // Intrinsic at expiry, and a worthless spot.
        assert_eq!(option_value(true, 50.0, 40.0, 0.2, 0.1, 0.0), 10.0);
        assert_eq!(option_value(false, 50.0, 40.0, 0.2, 0.1, -1.0), 0.0);
        assert_eq!(option_value(true, 0.0, 40.0, 0.2, 0.1, 0.5), 0.0);
        let put = option_value(false, 0.0, 40.0, 0.2, 0.1, 0.5);
        assert!((put - 40.0 * (-0.05f64).exp()).abs() < 1e-12);
    }

    #[test]
    fn black_scholes_zero_shock_is_theta() {
        let call = [true, false];
        let v0: Vec<f64> = (0..2)
            .map(|i| {
                let b = bs_book(&[0.0; 2], Returns::Log, 0.0, &call);
                option_value(
                    call[i],
                    b.spot[i],
                    b.strike[i],
                    b.vol[i],
                    b.rate[i],
                    b.expiry[i],
                )
            })
            .collect();
        let b = bs_book(&v0, Returns::Log, 0.1, &call);
        let loss = Payoff::BlackScholes(b).loss(&[0.0, 0.0]);
        let v1 = [
            option_value(true, 100.0, 95.0, 0.2, 0.03, 0.4),
            option_value(false, 50.0, 55.0, 0.3, 0.01, 0.15),
        ];
        let expected = -(2.0 * (v1[0] - v0[0]) - 3.0 * (v1[1] - v0[1]));
        assert!((loss - expected).abs() < 1e-12, "{loss} vs {expected}");
        // Past expiry: intrinsic value (call 100 vs 95; put 50 vs 55).
        let b = bs_book(&v0, Returns::Log, 1.0, &call);
        let loss = Payoff::BlackScholes(b).loss(&[0.0, 0.0]);
        let expected = -(2.0 * (5.0 - v0[0]) - 3.0 * (5.0 - v0[1]));
        assert!((loss - expected).abs() < 1e-12, "{loss} vs {expected}");
    }

    #[test]
    fn spot_conventions() {
        assert!((Returns::Log.spot(100.0, 0.1) - 100.0 * 0.1f64.exp()).abs() < 1e-12);
        assert!((Returns::Simple.spot(100.0, 0.1) - 110.0).abs() < 1e-12);
        assert_eq!(Returns::Simple.spot(100.0, -2.0), 0.0);
        assert_eq!(Returns::Absolute.spot(100.0, -150.0), 0.0);
        assert_eq!(Returns::Log.spot(100.0, 1e6), SPOT_MAX);
        assert_eq!(Returns::Log.spot(1e-300, 1e6), SPOT_MAX);
        assert_eq!(Returns::Simple.spot(100.0, 1e300), SPOT_MAX);
        assert_eq!(Returns::Absolute.spot(100.0, f64::MAX), SPOT_MAX);
        // A current spot above the cap is never moved down by a rise.
        assert_eq!(Returns::Log.spot(1e300, 5.0), 1e300);
        assert_eq!(Returns::Log.spot(1e300, 0.0), 1e300);
    }

    #[test]
    fn far_tail_option_losses_are_finite() {
        // Spot 40000 and x = 700: S0 exp(x) overflows; a put used to give inf * 0.
        for call in [[true, true], [false, false]] {
            let p = Payoff::BlackScholes(OptionBook {
                spot: &[4e4, 4e4],
                strike: &[4e4, 4e4],
                quantity: &[1e3, -1e3],
                ..bs_book(&[0.0; 2], Returns::Log, 0.1, &call)
            });
            for x in [700.0, 1e6, -1e6] {
                let loss = p.loss(&[x, x]);
                assert!(loss.is_finite(), "call {call:?}, x {x}: {loss}");
            }
        }
    }

    #[test]
    fn terminal_loss_value() {
        let b = TerminalBook {
            dim: 2,
            factor: &[1, 0, 1],
            strike: &[0.1, 0.0, -0.2],
            quantity: &[2.0, -1.0, 1.0],
            premium: &[0.05, 0.0, 0.5],
            call: &[true, false, false],
        };
        // call on r1=0.3: 2*(0.2-0.05)=0.3; put on r0=-0.1: -1*(0.1)=-0.1;
        // put on r1 strike -0.2: max(-(0.3+0.2),0)=0 -> 1*(0-0.5)=-0.5.
        let loss = Payoff::Terminal(b).loss(&[-0.1, 0.3]);
        assert!((loss - -(0.3 - 0.1 - 0.5)).abs() < 1e-14, "{loss}");
    }

    #[test]
    fn option_payoffs_are_reproducible_across_threads() {
        let call = [true, false];
        let v0 = [4.0, 2.0];
        let b = bs_book(&v0, Returns::Simple, 0.01, &call);
        let p = Payoff::BlackScholes(b);
        let m = model(Some(5.0));
        let a = pool(1).install(|| simulate_losses(&m, &p, 50_000, 3, 5));
        let c = pool(4).install(|| simulate_losses(&m, &p, 50_000, 3, 5));
        assert_eq!(a, c);
    }

    #[test]
    fn returns_from_an_offset_match_the_full_run() {
        let m = model(Some(5.0));
        let full = simulate_returns(&m, 3 * CHUNK + 5, 2, 11);
        let tail = simulate_returns_from(&m, 2 * CHUNK, CHUNK + 5, 2, 11);
        assert_eq!(&full[2 * CHUNK * 2..], &tail[..]);
    }

    // Rows of a one-factor history whose sums tell which rows were visited.
    const CODES: [f64; 5] = [1.0, 10.0, 100.0, 1000.0, 10_000.0];

    fn boot(history: &[f64], dim: usize, block: usize) -> Bootstrap<'_> {
        Bootstrap {
            history,
            dim,
            block,
        }
    }

    /// Rows visited over `horizon` periods by circular blocks with these starts.
    fn visited(starts: &[usize], t: usize, block: usize, horizon: usize) -> Vec<usize> {
        starts
            .iter()
            .flat_map(|s| (0..block).map(move |k| (s + k) % t))
            .take(horizon)
            .collect()
    }

    /// A history of `t` rows on two factors with no structure across rows or columns.
    fn two_factor_history(t: usize) -> Vec<f64> {
        (0..2 * t)
            .map(|i| ((i * i * 7 + 3 * i) % 101) as f64 / 101.0 - 0.4)
            .collect()
    }

    #[test]
    fn bootstrap_periods_follow_the_block_scheme() {
        // One u64 draw x per block gives the start x * t / 2^64 (pinned here, whatever
        // rand does): blocks wrap after the last row, the last one is truncated and
        // scenarios start anew.
        let cases: [(usize, usize, usize); 10] = [
            (1, 1, 1),
            (1, 1, 4),
            (5, 1, 1),
            (5, 1, 4),
            (5, 3, 2),
            (5, 3, 3),
            (5, 3, 7),
            (5, 5, 5),
            (5, 5, 12),
            (2, 2, 9),
        ];
        for (t, block, horizon) in cases {
            let rows: Vec<f64> = (0..t).flat_map(|i| [i as f64, -(i as f64)]).collect();
            let b = boot(&rows, 2, block);
            let mut sampler = BootstrapSampler::new(&b);
            let (mut rng, mut reference) = (chunk_rng(3, 0), chunk_rng(3, 0));
            let blocks = horizon.div_ceil(block);
            for scenario in 1..=200 {
                let starts: Vec<usize> = (0..blocks)
                    .map(|_| ((reference.next_u64() as u128 * t as u128) >> 64) as usize)
                    .collect();
                sampler.start_path();
                for row in visited(&starts, t, block, horizon) {
                    let mut ret = [f64::NAN; 2];
                    sampler.period(&mut rng, &mut ret);
                    assert_eq!(ret, [row as f64, -(row as f64)], "{t}, {block}, {horizon}");
                }
                // A u64 is two words of the stream.
                assert_eq!(rng.get_word_pos(), 2 * (scenario * blocks) as u128);
            }
        }
    }

    #[test]
    fn bootstrap_support_and_frequencies() {
        // Each choice of block starts is equally likely, and nothing else comes out.
        let n = 200_000;
        for (block, horizon) in [(1usize, 1usize), (1, 2), (2, 1), (2, 3), (3, 3), (5, 6)] {
            let mut starts = vec![vec![]];
            for _ in 0..horizon.div_ceil(block) {
                starts = starts
                    .into_iter()
                    .flat_map(|s: Vec<usize>| (0..5).map(move |i| [&s[..], &[i]].concat()))
                    .collect();
            }
            let mut law = std::collections::BTreeMap::new();
            for s in &starts {
                let sum: f64 = visited(s, 5, block, horizon)
                    .iter()
                    .map(|&i| CODES[i])
                    .sum();
                law.entry(sum as u64).or_insert((0.0, 0.0)).0 += n as f64 / starts.len() as f64;
            }
            for r in bootstrap_returns_from(&boot(&CODES, 1, block), 0, n, horizon, 7) {
                law.get_mut(&(r as u64)).expect("an impossible sum").1 += 1.0;
            }
            // Within 5 standard deviations of the exact frequency.
            for (sum, (expected, observed)) in law {
                assert!(
                    (observed - expected).abs() < 5.0 * f64::sqrt(expected),
                    "block {block}, horizon {horizon}, sum {sum}: {observed} vs {expected}"
                );
            }
        }
    }

    #[test]
    fn bootstrap_of_the_whole_history_is_constant() {
        let b = boot(&CODES, 1, 5);
        let returns = bootstrap_returns_from(&b, 0, 1000, 10, 7);
        assert_eq!(returns, vec![22_222.0; 1000]);
        let w = Payoff::Linear { weights: &[-1.0] };
        assert_eq!(bootstrap_losses(&b, &w, 1000, 10, 7), returns);
    }

    #[test]
    fn bootstrap_is_reproducible_across_thread_counts() {
        let rows = two_factor_history(30);
        let b = boot(&rows, 2, 4);
        let gamma = [2.0, 1.0, 1.0, 3.0];
        let q = Payoff::Quadratic {
            delta: &[1.0, 2.0],
            gamma: &gamma,
        };
        let n = 3 * CHUNK + 5;
        let run = |threads: usize| {
            pool(threads).install(|| {
                [
                    bootstrap_losses(&b, &W, n, 6, 7),
                    bootstrap_losses(&b, &q, n, 6, 7),
                    bootstrap_returns_from(&b, 0, n, 6, 7),
                ]
            })
        };
        assert_eq!(run(1), run(4));
    }

    #[test]
    fn bootstrap_linear_path_matches_accumulated_path() {
        let rows = two_factor_history(30);
        let n = CHUNK + 100;
        for (block, horizon) in [(1, 1), (1, 5), (4, 3), (4, 6), (30, 70)] {
            let b = boot(&rows, 2, block);
            let p = Payoff::Linear {
                weights: &[1.5, -0.7],
            };
            let fast = bootstrap_losses(&b, &p, n, horizon, 7);
            let slow = losses_with(|| BootstrapSampler::new(&b), &p, n, horizon, 7, true);
            let returns = bootstrap_returns_from(&b, 0, n, horizon, 7);
            assert_eq!(payoff_losses(&p, &returns), slow);
            for (a, b) in fast.iter().zip(&slow) {
                assert!((a - b).abs() < 1e-12, "{a} vs {b}");
            }
        }
    }

    #[test]
    fn bootstrap_returns_from_an_offset_match_the_full_run() {
        let rows = two_factor_history(30);
        let b = boot(&rows, 2, 4);
        let full = bootstrap_returns_from(&b, 0, 3 * CHUNK + 5, 6, 11);
        let tail = bootstrap_returns_from(&b, 2 * CHUNK, CHUNK + 5, 6, 11);
        assert_eq!(&full[2 * CHUNK * 2..], &tail[..]);
    }

    #[test]
    fn payoff_losses_apply_the_payoff_to_each_row() {
        let n = 3 * CHUNK + 5;
        let returns = simulate_returns(&model(Some(5.0)), n, 3, 9);
        let gamma = [2.0, 1.0, 1.0, 3.0];
        let q = Payoff::Quadratic {
            delta: &[1.0, 2.0],
            gamma: &gamma,
        };
        let expected: Vec<f64> = returns.chunks(2).map(|r| q.loss(r)).collect();
        for threads in [1, 4] {
            let losses = pool(threads).install(|| payoff_losses(&q, &returns));
            assert_eq!(losses, expected);
        }
        assert_eq!(expected, simulate_losses(&model(Some(5.0)), &q, n, 3, 9));
        assert!(payoff_losses(&q, &[]).is_empty());
    }

    #[test]
    fn no_scenarios_give_no_output() {
        let b = boot(&CODES, 1, 2);
        let w = Payoff::Linear { weights: &[1.0] };
        assert!(bootstrap_losses(&b, &w, 0, 3, 7).is_empty());
        assert!(bootstrap_returns_from(&b, 0, 0, 3, 7).is_empty());
    }
}
