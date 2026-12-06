"""Compute a non-vacuous generalization bound, and use it to tell learning
from memorizing.

Recipe from module 4: train, measure empirical risk, compress the model,
substitute into the countable hypothesis bound.

Deterministic under seed 0; graded output goes to stdout.
"""

import gzip
import math

import numpy as np

SEED = 0
N = 50_000
D = 100
N_SIGNAL = 5
DELTA = 0.05
BIT_WIDTHS = (32, 16, 8, 4, 2, 1)


def make_data(rng):
    """A linearly separable problem: only the first N_SIGNAL features matter."""
    w_true = np.zeros(D)
    w_true[:N_SIGNAL] = 1.0
    X = rng.standard_normal((N, D))
    y = np.sign(X @ w_true)
    return X, y


def train(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Least-squares fit to the +-1 targets; predict with the sign."""
    return np.linalg.lstsq(X, y, rcond=None)[0]


def error_01(w: np.ndarray, X: np.ndarray, y: np.ndarray) -> float:
    return float(np.mean(np.sign(X @ w) != y))


def quantize(w: np.ndarray, bits: int):
    """Uniform quantization to `bits`, returning the dequantized weights and
    the bytes that would have to be stored to reconstruct them."""
    if bits >= 32:
        return w.astype(np.float32).astype(np.float64), w.astype(np.float32).tobytes()
    scale = float(np.abs(w).max())
    levels = 2 ** bits - 1
    codes = np.rint((w / scale + 1.0) / 2.0 * levels).astype(np.int32)
    dequantized = (codes / levels * 2.0 - 1.0) * scale
    payload = codes.astype(np.int16).tobytes() + np.float32(scale).tobytes()
    return dequantized, payload


def complexity_bits(payload: bytes) -> int:
    """An upper bound on K(h): the size of a program that outputs h."""
    return 8 * len(gzip.compress(payload, 9))


def bound(train_err: float, n_bits: int, n: int, delta: float = DELTA):
    """Countable hypothesis bound with a Solomonoff prior, 0/1 loss so Delta=1."""
    penalty = math.sqrt((n_bits * math.log(2) + math.log(1.0 / delta)) / (2 * n))
    return min(1.0, train_err + penalty), penalty


def sweep(X, y, target, title):
    w = train(X, target)
    print(f"== {title} ==")
    print(f"unquantized train error: {error_01(w, X, target):.4f}")
    print(" bits  train err  gzip bytes   penalty    bound")
    best = (1.0, None)
    for bits in BIT_WIDTHS:
        wq, payload = quantize(w, bits)
        nbits = complexity_bits(payload)
        err = error_01(wq, X, target)
        b, pen = bound(err, nbits, N)
        print(f"{bits:>5} {err:>10.4f} {nbits // 8:>11} {pen:>9.4f} {b:>8.4f}")
        if b < best[0]:
            best = (b, bits)
    print(f"best bound: {best[0]:.4f} at {best[1]} bits per weight")
    return best


def main() -> None:
    rng = np.random.default_rng(SEED)
    X, y = make_data(rng)
    y_shuffled = rng.permutation(y.copy())

    best_real = sweep(X, y, y, "Part 2: real labels")
    print()
    best_shuffled = sweep(X, y, y_shuffled, "Part 3: shuffled labels")

    print()
    print("== Part 4: the verdict ==")
    print(f"real-label bound is non-vacuous: {best_real[0] < 0.5}")
    print(f"shuffled-label bound is not: {best_shuffled[0] >= 0.5}")
    print(f"the bound separates them by: {best_shuffled[0] - best_real[0]:.4f}")
    print(f"compression helps rather than hurts: {best_real[1] < 32}")


if __name__ == "__main__":
    main()
