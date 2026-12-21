//! Samplers: the return models and the draws of the returns of a scenario.
//!
//! Asset returns are `R = mu + s * L z`, with `z ~ N(0, I)` and `L` the
//! Cholesky factor of the dispersion matrix. For the Gaussian model `s = 1`;
//! for the multivariate Student-t model `s = sqrt(df / W)` with `W ~ chi2(df)`.
//!
//! The bootstrap model draws the periods from the rows of a history instead, in
//! circular blocks of consecutive rows (see [`Bootstrap`]).

use rand::distr::Uniform;
use rand_chacha::ChaCha8Rng;
use rand_distr::{ChiSquared, Distribution, StandardNormal};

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

/// Draws the returns of a scenario one period at a time.
pub(crate) trait PathSampler {
    /// Begin a new scenario; called once before its periods.
    fn start_path(&mut self);

    /// Write the next period of returns into `ret`.
    fn period(&mut self, rng: &mut ChaCha8Rng, ret: &mut [f64]);
}

/// Draws independent periods from a [`Model`].
pub(crate) struct Sampler<'a> {
    model: &'a Model<'a>,
    chi2: Option<ChiSquared<f64>>,
    z: Vec<f64>,
}

impl<'a> Sampler<'a> {
    pub(crate) fn new(model: &'a Model<'a>) -> Self {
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
pub(crate) struct BootstrapSampler<'a> {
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
    pub(crate) fn new(model: &Bootstrap<'a>) -> Self {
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

#[cfg(test)]
pub(crate) mod test_support {
    use super::*;

    pub(crate) fn boot(history: &[f64], dim: usize, block: usize) -> Bootstrap<'_> {
        Bootstrap {
            history,
            dim,
            block,
        }
    }

    /// Rows visited over `horizon` periods by circular blocks with these starts.
    pub(crate) fn visited(starts: &[usize], t: usize, block: usize, horizon: usize) -> Vec<usize> {
        starts
            .iter()
            .flat_map(|s| (0..block).map(move |k| (s + k) % t))
            .take(horizon)
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::test_support::{boot, visited};
    use super::*;
    use crate::simulate::chunk_rng;
    use rand::Rng;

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
}
