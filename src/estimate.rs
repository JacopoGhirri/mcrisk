//! Tail statistics needed for VaR/ES estimates and their confidence intervals.

/// Order statistics at 0-based ranks `k_lo <= k <= k_hi`, plus the sample mean
/// and variance of the excess `max(L - q, 0)` over `q = L_(k)`.
///
/// Returns `(q_lo, q, q_hi, excess_mean, excess_var)`. Runs in O(n) by selection.
pub fn tail_stats(losses: &[f64], k_lo: usize, k: usize, k_hi: usize) -> (f64, f64, f64, f64, f64) {
    assert!(
        k_lo <= k && k <= k_hi && k_hi < losses.len(),
        "invalid ranks"
    );
    let mut v = losses.to_vec();
    let (below, &mut q, above) = v.select_nth_unstable_by(k, f64::total_cmp);
    let q_lo = if k_lo < k {
        *below.select_nth_unstable_by(k_lo, f64::total_cmp).1
    } else {
        q
    };
    let q_hi = if k_hi > k {
        *above.select_nth_unstable_by(k_hi - k - 1, f64::total_cmp).1
    } else {
        q
    };

    let n = losses.len() as f64;
    let excess = || losses.iter().map(|&x| (x - q).max(0.0));
    let mean = excess().sum::<f64>() / n;
    let var = excess().map(|e| (e - mean).powi(2)).sum::<f64>() / (n - 1.0);
    (q_lo, q, q_hi, mean, var)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn order_stats_and_excess() {
        let x: Vec<f64> = (0..10).rev().map(f64::from).collect(); // 9, 8, ..., 0
        let (lo, q, hi, mean, _) = tail_stats(&x, 2, 7, 9);
        assert_eq!((lo, q, hi), (2.0, 7.0, 9.0));
        assert_eq!(mean, (1.0 + 2.0) / 10.0); // excess over 7: only 8 and 9
    }
}
