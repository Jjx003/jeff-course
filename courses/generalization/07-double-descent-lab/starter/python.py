"""Double descent in a linear model with weakly informative features.

Each feature is the target plus independent noise. Sweep the feature count
past the number of training points and watch the test error fall, spike, and
fall again -- then measure what actually changes during the second descent.

Deterministic. Graded output goes to stdout; do not change the constants or
the printed labels.
"""

import numpy as np

N = 100
N_TEST = 2000
ALPHA = 1e-3
SEEDS = 20
BASE_SEED = 1000
DIMENSIONS = (1, 2, 5, 10, 25, 50, 75, 90, 100, 110, 125, 150, 200, 300, 500)


def make_data(n: int, d: int, rng) -> tuple[np.ndarray, np.ndarray]:
    """Targets y ~ N(0,1), and d features each equal to y plus fresh noise."""
    # TODO 1: y = rng.standard_normal(n)
    #         X = y[:, None] + rng.standard_normal((n, d))
    # The broadcast adds the same y to every column, with independent noise
    # per entry. Draw y first — the rng order affects the expected numbers.
    raise NotImplementedError


def fit(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Least squares. When d > n this is the minimum-norm interpolant."""
    # TODO 2: np.linalg.pinv(X) @ y
    raise NotImplementedError


def n_eff(X: np.ndarray, alpha: float = ALPHA) -> float:
    """Soft count of the large eigenvalues of X^T X (module 6's formula)."""
    # TODO 3: eigvalsh on X.T @ X, then sum(lam / (lam + alpha)).
    # Use eigvalsh rather than eigvals: the matrix is symmetric, and eigvalsh
    # returns sorted real values instead of possibly-complex ones.
    raise NotImplementedError


def mse(pred: np.ndarray, target: np.ndarray) -> float:
    return float(np.mean((pred - target) ** 2))


def main() -> None:
    print("== Part 1: sweep the feature count ==")
    print(f"{'d':>5} {'train MSE':>11} {'test MSE':>11} {'||w||':>9} {'N_eff':>8}")
    results = {}
    for d in DIMENSIONS:
        # TODO 4: average over SEEDS runs. For each seed s:
        #   rng = np.random.default_rng(BASE_SEED + s)
        #   training data, then test data, from the SAME rng in that order
        #   w = fit(...)
        #   accumulate train mse, test mse, ||w||, n_eff(X)
        row = (0.0, 0.0, 0.0, 0.0)
        results[d] = row
        print(f"{d:>5} {row[0]:>11.4f} {row[1]:>11.4f} {row[2]:>9.4f} {row[3]:>8.2f}")

    print()
    print("== Part 2: locate the three regimes ==")
    classical = min((v[1], k) for k, v in results.items() if k < N)
    peak = max((v[1], k) for k, v in results.items())
    modern = min((v[1], k) for k, v in results.items() if k > N)
    print(f"best classical (d < n): {classical[0]:.4f} at d={classical[1]}")
    print(f"peak: {peak[0]:.4f} at d={peak[1]}")
    print(f"best interpolating (d > n): {modern[0]:.4f} at d={modern[1]}")
    print(f"second descent beats the classical best by {classical[0] / modern[0]:.1f}x")

    print()
    print("== Part 3: what saturates and what does not ==")
    for d in (100, 125, 200, 500):
        print(f"d={d:>4}  parameters {d:>4}  N_eff {results[d][3]:>7.2f}  "
              f"||w|| {results[d][2]:.4f}")

    print()
    print("== Part 4: the verdict ==")
    print(f"test error peaks at the interpolation threshold: {peak[1] == N}")
    print(f"second descent goes below the classical best: {modern[0] < classical[0]}")
    print(f"training error is zero throughout the second descent: "
          f"{all(results[d][0] < 1e-20 for d in DIMENSIONS if d > N)}")
    print(f"N_eff saturates at n while d keeps growing: "
          f"{abs(results[500][3] - N) < 1.0 and abs(results[125][3] - N) < 1.0}")
    print(f"||w|| peaks at the threshold and falls after: "
          f"{results[100][2] > results[90][2] and results[100][2] > results[110][2]}")


if __name__ == "__main__":
    main()
