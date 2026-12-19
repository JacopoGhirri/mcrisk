//! Monte Carlo simulation of linear-portfolio losses.
//!
//! Asset returns are `R = mu + s * L z`, with `z ~ N(0, I)` and `L` the
//! Cholesky factor of the dispersion matrix. For the Gaussian model `s = 1`;
//! for the multivariate Student-t model `s = sqrt(df / W)` with `W ~ chi2(df)`.
//! The portfolio loss over one period is `-w . R`; over `horizon` periods it is
//! `-w . (R_1 + ... + R_horizon)`, with independent draws for each period.

use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use rand_distr::{ChiSquared, Distribution, StandardNormal};
use rayon::prelude::*;

/// Scenarios per RNG stream. Fixed so results do not depend on the thread count.
const CHUNK: usize = 1 << 14;

pub struct Portfolio<'a> {
    pub weights: &'a [f64],
    pub mu: &'a [f64],
    /// Lower-triangular Cholesky factor, row-major `d x d`.
    pub chol: &'a [f64],
    /// Degrees of freedom; `None` means Gaussian.
    pub df: Option<f64>,
}

/// Simulate `n` portfolio losses over `horizon` periods (at least 1).
///
/// Chunk `i` draws from ChaCha stream `i` of `seed`. Each scenario draws its
/// periods in turn, so `horizon = 1` gives the one-period losses.
pub fn simulate_losses(p: &Portfolio, n: usize, horizon: usize, seed: u64) -> Vec<f64> {
    assert!(horizon >= 1, "horizon must be at least 1");
    let mut losses = vec![0.0; n];
    losses
        .par_chunks_mut(CHUNK)
        .enumerate()
        .for_each(|(stream, chunk)| {
            let mut rng = ChaCha8Rng::seed_from_u64(seed);
            rng.set_stream(stream as u64);
            fill_chunk(p, chunk, horizon, &mut rng);
        });
    losses
}

fn fill_chunk(p: &Portfolio, out: &mut [f64], horizon: usize, rng: &mut ChaCha8Rng) {
    let d = p.mu.len();
    let chi2 =
        p.df.map(|df| ChiSquared::new(df).expect("df must be positive"));
    let mut z = vec![0.0; d];
    for loss in out {
        let mut pnl = 0.0;
        for _ in 0..horizon {
            z.iter_mut().for_each(|zi| *zi = StandardNormal.sample(rng));
            let s = match (p.df, &chi2) {
                (Some(df), Some(chi2)) => (df / chi2.sample(rng)).sqrt(),
                _ => 1.0,
            };
            for j in 0..d {
                let row = &p.chol[j * d..j * d + j + 1];
                let lz: f64 = row.iter().zip(&z).map(|(l, zk)| l * zk).sum();
                pnl += p.weights[j] * (p.mu[j] + s * lz);
            }
        }
        *loss = -pnl;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn portfolio(df: Option<f64>) -> Portfolio<'static> {
        // Two assets, Sigma = [[1, 0.5], [0.5, 1]]: L = [[1, 0], [0.5, sqrt(0.75)]].
        const CHOL: [f64; 4] = [1.0, 0.0, 0.5, 0.866_025_403_784_438_6];
        Portfolio {
            weights: &[1.0, 1.0],
            mu: &[0.1, -0.1],
            chol: &CHOL,
            df,
        }
    }

    fn run(p: &Portfolio, horizon: usize, threads: usize) -> Vec<f64> {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        pool.install(|| simulate_losses(p, 100_000, horizon, 7))
    }

    fn mean_and_variance(x: &[f64]) -> (f64, f64) {
        let n = x.len() as f64;
        let mean = x.iter().sum::<f64>() / n;
        let var = x.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / n;
        (mean, var)
    }

    #[test]
    fn reproducible_across_thread_counts() {
        let p = portfolio(Some(5.0));
        assert_eq!(run(&p, 1, 1), run(&p, 1, 4));
        assert_eq!(run(&p, 5, 1), run(&p, 5, 4));
    }

    #[test]
    fn gaussian_moments() {
        // Loss = -(z1 + 0.5 z1 + 0.866 z2) has mean 0 and variance w' Sigma w = 3.
        let (mean, var) = mean_and_variance(&run(&portfolio(None), 1, 4));
        assert!(mean.abs() < 0.03, "mean {mean}");
        assert!((var - 3.0).abs() < 0.05, "var {var}");
    }

    #[test]
    fn multi_period_moments() {
        // Independent periods add up: variance 5 * 3 (Gaussian), 5 * 3 * df / (df - 2) (t).
        let (mean, var) = mean_and_variance(&run(&portfolio(None), 5, 4));
        assert!(mean.abs() < 0.07, "mean {mean}");
        assert!((var - 15.0).abs() < 0.25, "var {var}");
        let (mean, var) = mean_and_variance(&run(&portfolio(Some(5.0)), 5, 4));
        assert!(mean.abs() < 0.09, "mean {mean}");
        assert!((var - 25.0).abs() < 0.8, "var {var}");
    }
}
