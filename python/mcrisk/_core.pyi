import numpy as np

def simulate_losses(
    weights: np.ndarray,
    mu: np.ndarray,
    chol: np.ndarray,
    df: float | None,
    n: int,
    seed: int,
    threads: int | None = None,
    horizon: int = 1,
) -> np.ndarray: ...
def tail_stats(
    losses: np.ndarray, k_lo: int, k: int, k_hi: int
) -> tuple[float, float, float, float, float]: ...
