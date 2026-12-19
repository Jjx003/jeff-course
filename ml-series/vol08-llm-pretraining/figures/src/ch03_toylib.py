"""Chapter 3 helper: an exactly solvable toy 'language model' used to watch
scaling laws appear.

Toy: linear regression y = sum_k w_k x_k + noise, with independent Gaussian
features x_k ~ N(0, lam_k), lam_k = k^-(1+a) (a power-law spectrum), teacher
weights w_k ~ N(0,1), noise variance SIG2.  A 'model with N parameters'
learns the first N weights by one-pass minibatch SGD on fresh samples
(D samples = D 'tokens').  Features beyond N act as extra noise.

We track the *exact* expected squared error of every learned weight,
v_k = E[(w_hat_k - w_k)^2], averaged over teachers and data.  For Gaussian
features one SGD step with batch size B maps
    v_k <- (1 - eta lam_k)^2 v_k + (eta^2/B) [lam_k^2 v_k + lam_k (S + s2)],
with S = sum_j lam_j v_j and s2 = SIG2 + sum_{j>N} lam_j (the tail).
The expected test loss is L = s2 + S.  Steps are advanced in short chunks in
which S is frozen (chunk = 1% of elapsed steps), so the result is the exact
recursion up to a tiny chunking error.
"""
import numpy as np

A_EXP = 0.5          # spectrum exponent a: lam_k = k^-(1+a)
SIG2 = 0.05          # irreducible noise ("entropy of the text")
KMAX = 1 << 18
LAM = np.arange(1, KMAX + 1, dtype=float) ** -(1.0 + A_EXP)
# TAIL[N] = sum_{k>N} lam_k; the part beyond KMAX is added from the integral
# int_{KMAX+1/2}^inf k^-(1+a) dk = (KMAX+1/2)^-a / a  (error < 1e-9 here).
_REST = (KMAX + 0.5) ** -A_EXP / A_EXP
TAIL = np.concatenate([np.cumsum(LAM[::-1])[::-1], [0.0]]) + _REST


def floor(N):
    """Loss of a perfectly trained N-parameter model: noise + unlearned tail."""
    return SIG2 + TAIL[N]


def learning_curve(N, Dmax, eta=0.3, B=16):
    """Expected test loss vs number of training samples D for model size N."""
    lam = LAM[:N]
    s2 = floor(N)
    v = np.ones(N)
    t = 0
    Ds, Ls = [], []
    while t * B < Dmax:
        m = max(1, int(0.01 * t))
        S = (lam * v).sum()
        r = (1 - eta * lam) ** 2 + eta ** 2 * lam ** 2 / B
        c = eta ** 2 / B * lam * (S + s2)
        rm = r ** m
        v = rm * v + c * (1 - rm) / (1 - r)
        t += m
        Ds.append(t * B)
        Ls.append(s2 + (lam * v).sum())
    return np.array(Ds, float), np.array(Ls)


def frontier(curves, Cs):
    """Lowest loss reachable with compute C = 6 N D, and the N achieving it."""
    best, nbest = [], []
    for C in Cs:
        vals = {}
        for N, (D, L) in curves.items():
            d = C / (6 * N)
            if D[0] <= d <= D[-1]:
                vals[N] = np.exp(np.interp(np.log(d), np.log(D), np.log(L)))
        n = min(vals, key=vals.get)
        best.append(vals[n]); nbest.append(n)
    return np.array(best), np.array(nbest)
