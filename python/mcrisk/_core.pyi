import numpy as np

SPOT_MAX: float

def simulate_losses(
    kind: str,
    payload: dict[str, np.ndarray],
    mu: np.ndarray,
    chol: np.ndarray,
    df: float | None,
    n: int,
    seed: int,
    threads: int | None = None,
    horizon: int = 1,
) -> np.ndarray: ...
def simulate_returns(
    mu: np.ndarray,
    chol: np.ndarray,
    df: float | None,
    n: int,
    seed: int,
    threads: int | None = None,
    horizon: int = 1,
    start: int = 0,
) -> np.ndarray: ...
def tail_stats(
    losses: np.ndarray, k_lo: int, k: int, k_hi: int
) -> tuple[float, float, float, float, float]: ...
