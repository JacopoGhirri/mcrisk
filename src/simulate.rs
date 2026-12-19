//! Monte Carlo simulation of portfolio losses and returns.
//!
//! Asset returns are `R = mu + s * L z`, with `z ~ N(0, I)` and `L` the
//! Cholesky factor of the dispersion matrix. For the Gaussian model `s = 1`;
//! for the multivariate Student-t model `s = sqrt(df / W)` with `W ~ chi2(df)`.
//! The portfolio loss over one period is `-w . R`; over `horizon` periods it is
//! `-w . (R_1 + ... + R_horizon)`, with independent draws for each period.
//! Non-linear payoffs are applied once to the accumulated return.

use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use rand_distr::{ChiSquared, Distribution, StandardNormal};
use rayon::prelude::*;

/// Scenarios per RNG stream. Fixed so results do not depend on the thread count.
const CHUNK: usize = 1 << 14;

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
}

impl Payoff<'_> {
    /// Number of risk factors the payoff expects.
    pub fn dim(&self) -> usize {
        match self {
            Payoff::Linear { weights } => weights.len(),
            Payoff::Quadratic { delta, .. } => delta.len(),
        }
    }

    /// Loss for the accumulated return `r` (length `dim()`).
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
        }
    }
}

/// Draws one period of returns at a time from a [`Model`].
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

    /// Write one period of returns into `ret`.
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
    simulate_losses_with(model, payoff, n, horizon, seed, false)
}

fn simulate_losses_with(
    model: &Model,
    payoff: &Payoff,
    n: usize,
    horizon: usize,
    seed: u64,
    accumulate: bool,
) -> Vec<f64> {
    assert!(horizon >= 1, "horizon must be at least 1");
    assert_eq!(
        model.dim(),
        payoff.dim(),
        "model and payoff dimensions differ"
    );
    let mut losses = vec![0.0; n];
    losses
        .par_chunks_mut(CHUNK)
        .enumerate()
        .for_each(|(stream, chunk)| {
            let mut rng = chunk_rng(seed, stream);
            let mut sampler = Sampler::new(model);
            match payoff {
                Payoff::Linear { weights } if !accumulate => {
                    fill_linear(&mut sampler, weights, chunk, horizon, &mut rng)
                }
                _ => fill_accumulated(&mut sampler, payoff, chunk, horizon, &mut rng),
            }
        });
    losses
}

/// Linear losses, summed period by period (no accumulated-return buffer).
fn fill_linear(
    sampler: &mut Sampler,
    weights: &[f64],
    out: &mut [f64],
    horizon: usize,
    rng: &mut ChaCha8Rng,
) {
    let mut ret = vec![0.0; weights.len()];
    for loss in out {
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
fn fill_accumulated(
    sampler: &mut Sampler,
    payoff: &Payoff,
    out: &mut [f64],
    horizon: usize,
    rng: &mut ChaCha8Rng,
) {
    let d = payoff.dim();
    let mut ret = vec![0.0; d];
    let mut acc = vec![0.0; d];
    for loss in out {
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
    assert!(horizon >= 1, "horizon must be at least 1");
    let d = model.dim();
    let mut out = vec![0.0; n * d];
    if d == 0 {
        return out;
    }
    out.par_chunks_mut(CHUNK * d)
        .enumerate()
        .for_each(|(stream, chunk)| {
            let mut rng = chunk_rng(seed, stream);
            let mut sampler = Sampler::new(model);
            let mut ret = vec![0.0; d];
            for row in chunk.chunks_mut(d) {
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
                let fast = simulate_losses_with(&m, &W, 50_000, horizon, 7, false);
                let slow = simulate_losses_with(&m, &W, 50_000, horizon, 7, true);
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
                let lin = simulate_losses_with(&m, &W, 50_000, horizon, 7, true);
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
}
