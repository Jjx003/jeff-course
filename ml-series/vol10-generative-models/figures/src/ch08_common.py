"""Chapter 8: shared helpers (imported by the other ch08_*.py scripts).

fid(X, Y)            Frechet distance between Gaussian fits to two clouds
fid_stats(...)       the same from means and covariances, split into its
                     mean term and covariance term
prec_rec(R, F, k)    k-nearest-neighbour precision and recall
                     (Kynkaanniemi et al. 2019)
ring_*               the eight-bump ring used as a toy "feature space"
Running this file directly only prints a self-test.
"""
import numpy as np


def _sqrt_psd(S):
    w, V = np.linalg.eigh(S)
    return (V * np.sqrt(np.clip(w, 0, None))) @ V.T


def fid_stats(m1, S1, m2, S2):
    """Return (total, mean_term, cov_term)."""
    r = _sqrt_psd(S1)
    w = np.linalg.eigvalsh(r @ S2 @ r)        # eigenvalues of S1^1/2 S2 S1^1/2
    cross = np.sqrt(np.clip(w, 0, None)).sum()
    mean_term = float(((m1 - m2) ** 2).sum())
    cov_term = float(np.trace(S1) + np.trace(S2) - 2 * cross)
    return mean_term + cov_term, mean_term, cov_term


def fid(X, Y):
    return fid_stats(X.mean(0), np.cov(X.T), Y.mean(0), np.cov(Y.T))[0]


def _pdist(A, B):
    d2 = (A ** 2).sum(1)[:, None] + (B ** 2).sum(1)[None] - 2 * A @ B.T
    return np.sqrt(np.clip(d2, 0, None))


def knn_radii(A, k=3):
    D = _pdist(A, A)
    return np.sort(D, 1)[:, k]          # column 0 is the point itself


def prec_rec(R, F, k=3):
    """precision: share of F inside some real ball; recall: share of R inside some fake ball."""
    rR, rF = knn_radii(R, k), knn_radii(F, k)
    prec = (_pdist(F, R) <= rR[None]).any(1).mean()
    rec = (_pdist(R, F) <= rF[None]).any(1).mean()
    return float(prec), float(rec)


ANG = 2 * np.pi * np.arange(8) / 8
RING_MU = 2 * np.c_[np.cos(ANG), np.sin(ANG)]
RING_S = 0.15


def ring_sample(n, rng, which=None, s=RING_S, w=None):
    mus = RING_MU if which is None else RING_MU[list(which)]
    idx = rng.choice(len(mus), size=n, p=w)
    return mus[idx] + s * rng.standard_normal((n, 2))


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    R = ring_sample(2000, rng)
    F = ring_sample(2000, rng)
    print("self-test fid(real, real') =", round(fid(R, F), 4), " P/R =", prec_rec(R, F))
