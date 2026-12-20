"""Chapter 8: the Frechet distance is biased upwards at finite N (Figure ch08_bias).

Synthetic Gaussian "features" (not real Inception features): dimension d,
zero mean, covariance eigenvalues proportional to 1/i (i = 1..d), scaled so
that the total variance is 1.  Units are therefore arbitrary; the shapes of
the curves are the point.
(a) Two independent samples of size N from the SAME distribution, for
    d = 64, 512, 2048: the true distance is 0, every bit of FD is bias.
(b) d = 2048. Model A and model B differ from the real distribution only by
    a mean shift with true FD 0.25 and 0.45. FD estimated with N samples
    from each, plotted against 1/N, with least-squares lines extrapolated
    to 1/N = 0 (the idea behind Chong & Forsyth's FD_infinity, 2020).
"""
import os
# Single-threaded BLAS: the 2048x2048 eigendecompositions run many times
# faster this way on a busy machine (threads oversubscribe the cores).
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np
import matplotlib.pyplot as plt
import lmstyle as lm
from ch08_common import fid_stats

lm.setup(accent="C2185B")
Ns = np.array([1000, 2000, 5000, 10000, 20000, 50000])


def spectrum(d):
    lam = 1.0 / np.arange(1, d + 1)
    return lam / lam.sum()


def prefix_stats(X, Ns):
    """Mean and covariance of X[:N] for each N in the increasing list Ns.

    The prefixes are nested, so the sums are accumulated block by block
    (each row is touched once) instead of recomputed for every N.
    """
    d = X.shape[1]
    s1 = np.zeros(d); s2 = np.zeros((d, d)); prev = 0; out = []
    for N in Ns:
        B = X[prev:N]
        s1 += B.sum(0, dtype=np.float64)
        s2 += (B.T @ B).astype(float)
        prev = N
        m = s1 / N
        out.append((m, (s2 - N * np.outer(m, m)) / (N - 1)))
    return out


rng = np.random.default_rng(0)
curves = {}
big = {}
for d in [64, 512, 2048]:
    sd = np.sqrt(spectrum(d)).astype(np.float32)
    X = rng.standard_normal((Ns[-1], d), dtype=np.float32) * sd
    Y = rng.standard_normal((Ns[-1], d), dtype=np.float32) * sd
    vals = []
    for N, (mx, Sx), (my, Sy) in zip(Ns, prefix_stats(X, Ns), prefix_stats(Y, Ns)):
        tot, _, cov_term = fid_stats(mx, Sx, my, Sy)
        vals.append(tot)
        if d == 2048:
            big[N] = (mx, my, cov_term)
    curves[d] = np.array(vals)
    print(d, np.round(curves[d], 4))

# (b) two models in d = 2048: shift the generated mean along the first axis.
# A mean shift leaves both covariances, hence the covariance term, unchanged,
# so only the mean term needs recomputing.
fd_true = {"A": 0.25, "B": 0.45}
est = {}
for name, t in fd_true.items():
    shift = np.zeros(2048); shift[0] = np.sqrt(t)
    est[name] = np.array([((big[N][0] - big[N][1] - shift) ** 2).sum() + big[N][2] for N in Ns])
    print(name, np.round(est[name], 4))

fig, axs = plt.subplots(1, 2, figsize=(lm.WIDTHS["text"], 2.05), gridspec_kw=dict(wspace=0.38))
ax = axs[0]
for d, col in zip([64, 512, 2048], [lm.GOLD, lm.PURPLE, lm.ACCENT]):
    ax.loglog(Ns, curves[d], color=col, lw=1.4, marker="o", ms=2.6)
    ax.text(Ns[-1] * 1.25, curves[d][-1], f"$d={d}$", color=col, fontsize=7.5, ha="left", va="center")
ax.set_xlim(700, 3.2e5)
ax.set_xlabel("samples per set, $N$", fontsize=8); ax.set_ylabel("FD (true value 0)", fontsize=8)
ax.set_title("(a) identical distributions", fontsize=8, loc="left", pad=3)

ax = axs[1]
inv = 1.0 / Ns
xx = np.linspace(0, inv.max() * 1.05, 50)
for name, col in [("A", lm.BLUE), ("B", lm.ACCENT)]:
    a, b = np.polyfit(inv, est[name], 1)
    ax.plot(xx * 1e3, a * xx + b, color=col, lw=0.8, ls="--")
    ax.plot(inv * 1e3, est[name], "o", color=col, ms=3)
    ax.plot([0], [b], marker="*", color=col, ms=7)
    print(f"model {name}: intercept {b:.3f} (true {fd_true[name]})")
ax.text(0.74, 0.36, "model A", color=lm.BLUE, fontsize=7.5, ha="center")
ax.text(0.30, 0.64, "model B", color=lm.ACCENT, fontsize=7.5, ha="center")
lm.annotate(ax, "extrapolated\nto $N=\\infty$", (0.02, 0.24), (0.3, 0.07))
ax.set_xlim(-0.04, 1.08); ax.set_ylim(0, 0.88)
ax.set_xlabel(r"$1/N$ ($\times 10^{-3}$)", fontsize=8); ax.set_ylabel("FD", fontsize=8)
ax.set_title(r"(b) two models, $d = 2048$", fontsize=8, loc="left", pad=3)
lm.save(fig, __file__, "ch08_bias")
