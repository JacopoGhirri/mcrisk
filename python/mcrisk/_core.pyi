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
def bootstrap_losses(
    kind: str,
    payload: dict[str, np.ndarray],
    history: np.ndarray,
    block: int,
    n: int,
    seed: int,
    threads: int | None = None,
    horizon: int = 1,
) -> np.ndarray: ...
def bootstrap_returns(
    history: np.ndarray,
    block: int,
    n: int,
    seed: int,
    threads: int | None = None,
    horizon: int = 1,
    start: int = 0,
) -> np.ndarray: ...
def payoff_losses(
    kind: str,
    payload: dict[str, np.ndarray],
    returns: np.ndarray,
    threads: int | None = None,
) -> np.ndarray: ...
def tail_stats(
    losses: np.ndarray, k_lo: int, k: int, k_hi: int
) -> tuple[float, float, float, float, float]: ...
