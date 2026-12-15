//! Monte Carlo simulation of linear-portfolio losses.
//!
//! Asset returns are `R = mu + s * L z`, with `z ~ N(0, I)` and `L` the
//! Cholesky factor of the dispersion matrix. For the Gaussian model `s = 1`;
//! for the multivariate Student-t model `s = sqrt(df / W)` with `W ~ chi2(df)`.
//! The portfolio loss is `-w . R`.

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

/// Simulate `n` portfolio losses. Chunk `i` draws from ChaCha stream `i` of `seed`.
pub fn simulate_losses(p: &Portfolio, n: usize, seed: u64) -> Vec<f64> {
    let mut losses = vec![0.0; n];
    losses
        .par_chunks_mut(CHUNK)
        .enumerate()
        .for_each(|(stream, chunk)| {
            let mut rng = ChaCha8Rng::seed_from_u64(seed);
            rng.set_stream(stream as u64);
            fill_chunk(p, chunk, &mut rng);
        });
    losses
}

fn fill_chunk(p: &Portfolio, out: &mut [f64], rng: &mut ChaCha8Rng) {
    let d = p.mu.len();
    let chi2 =
        p.df.map(|df| ChiSquared::new(df).expect("df must be positive"));
    let mut z = vec![0.0; d];
    for loss in out {
        z.iter_mut().for_each(|zi| *zi = StandardNormal.sample(rng));
        let s = match (p.df, &chi2) {
            (Some(df), Some(chi2)) => (df / chi2.sample(rng)).sqrt(),
            _ => 1.0,
        };
        let mut pnl = 0.0;
        for j in 0..d {
            let row = &p.chol[j * d..j * d + j + 1];
            let lz: f64 = row.iter().zip(&z).map(|(l, zk)| l * zk).sum();
            pnl += p.weights[j] * (p.mu[j] + s * lz);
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

    fn run(p: &Portfolio, threads: usize) -> Vec<f64> {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        pool.install(|| simulate_losses(p, 100_000, 7))
    }

    #[test]
    fn reproducible_across_thread_counts() {
        let p = portfolio(Some(5.0));
        assert_eq!(run(&p, 1), run(&p, 4));
    }

    #[test]
    fn gaussian_moments() {
        // Loss = -(z1 + 0.5 z1 + 0.866 z2) has mean 0 and variance w' Sigma w = 3.
        let x = run(&portfolio(None), 4);
        let n = x.len() as f64;
        let mean = x.iter().sum::<f64>() / n;
        let var = x.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / n;
        assert!(mean.abs() < 0.03, "mean {mean}");
        assert!((var - 3.0).abs() < 0.05, "var {var}");
    }
}
