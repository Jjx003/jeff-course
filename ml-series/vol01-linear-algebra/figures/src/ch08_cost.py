"""Chapter 8: what a matrix product costs, measured.

Produces
  ch08_timing.pdf  (a) seconds per n x n matrix product: a pure-Python triple
                   loop vs NumPy's '@' (one CPU thread), with an n^3 guide;
                   (b) useful arithmetic per second (GFLOP/s) for '@',
                   for a matrix-vector product and for an element-wise add.
Timings are real measurements on whatever machine runs this script (best of
several repeats, BLAS restricted to one thread); numbers vary by machine,
the shapes of the curves are the point.
"""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
import sys, pathlib, time
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import lmstyle as lm
import matplotlib.pyplot as plt

lm.setup(accent="1A5276")
rng = np.random.default_rng(0)


def best_time(f, min_total=0.15, max_rep=200):
    """Best-of-several wall time of f(), repeating until min_total seconds."""
    f()                                     # warm up
    best, total, rep = np.inf, 0.0, 0
    while (total < min_total or rep < 3) and rep < max_rep:
        t0 = time.perf_counter(); f(); dt = time.perf_counter() - t0
        best = min(best, dt); total += dt; rep += 1
    return best


def py_matmul(A, B):
    n, k, m = len(A), len(B), len(B[0])
    C = [[0.0] * m for _ in range(n)]
    for i in range(n):
        Ai, Ci = A[i], C[i]
        for j in range(m):
            s = 0.0
            for p in range(k):
                s += Ai[p] * B[p][j]
            Ci[j] = s
    return C


def main():
    ns_py = np.array([8, 12, 16, 24, 32, 48, 64, 96])
    t_py = []
    for n in ns_py:
        A = rng.standard_normal((n, n)).tolist(); B = rng.standard_normal((n, n)).tolist()
        t_py.append(best_time(lambda: py_matmul(A, B), min_total=0.3, max_rep=5))
    t_py = np.array(t_py)

    ns = np.unique(np.round(np.geomspace(8, 1536, 18)).astype(int))
    t_mm, t_mv, t_add = [], [], []
    for n in ns:
        A = rng.standard_normal((n, n)); B = rng.standard_normal((n, n))
        x = rng.standard_normal(n); out = np.empty((n, n))
        t_mm.append(best_time(lambda: A @ B))
        t_mv.append(best_time(lambda: A @ x))
        t_add.append(best_time(lambda: np.add(A, B, out=out)))
    t_mm, t_mv, t_add = map(np.array, (t_mm, t_mv, t_add))
    print("python loop n=64: %.3g s ; numpy n=64: %.3g s ; ratio %.0f"
          % (t_py[ns_py == 64][0], np.interp(64, ns, t_mm),
             t_py[ns_py == 64][0] / np.interp(64, ns, t_mm)))
    print("peak GFLOP/s matmul %.1f, matvec %.2f, add %.2f"
          % ((2 * ns**3 / t_mm).max() / 1e9, (2 * ns**2 / t_mv).max() / 1e9,
             (ns**2 / t_add).max() / 1e9))

    fig, axes = plt.subplots(1, 2, figsize=(lm.WIDTHS["wide"], 2.6),
                             gridspec_kw=dict(wspace=0.32))
    ax = axes[0]
    ax.loglog(ns_py, t_py, "o-", color=lm.CORAL, ms=3.2, lw=1.4)
    ax.loglog(ns, t_mm, "o-", color=lm.ACCENT, ms=3.2, lw=1.4)
    # n^3 guide through the numpy curve's large-n end
    ref = t_mm[-1] / ns[-1] ** 3
    g = np.geomspace(64, 1536, 10)
    ax.loglog(g, ref * g ** 3 * 2.2, color=lm.GRAY, lw=0.9, ls="--")
    ax.text(1000, 2.5e-6, "dashed guide:\nslope 3, time $\\propto n^3$",
            fontsize=7.5, color=lm.GRAY, ha="center", va="center")
    # the gap at n = 64
    tp, tn = t_py[ns_py == 64][0], np.interp(np.log(64), np.log(ns), t_mm)
    ax.annotate("", xy=(64, tn * 1.4), xytext=(64, tp / 1.4),
                arrowprops=dict(arrowstyle="<|-|>", color=lm.INK, lw=0.7,
                                shrinkA=0, shrinkB=0))
    ax.text(70, np.sqrt(tp * tn), r"%d$\times$" % int(round(tp / tn, -1)),
            fontsize=8, ha="left", va="center")
    ax.text(ns_py[-1] * 1.15, t_py[-1], "Python\nloops", fontsize=8,
            color=lm.CORAL, va="center", ha="left")
    ax.text(500, np.interp(np.log(500), np.log(ns), t_mm) * 0.2, "NumPy @",
            fontsize=8, color=lm.ACCENT, ha="left", va="top")
    ax.set_xlabel("matrix size $n$")
    ax.set_ylabel("seconds per product")
    ax.set_title("(a) time for one $n\\times n$ product", fontsize=8.5)
    ax.set_xlim(6, 2500)

    ax = axes[1]
    ax.semilogx(ns, 2 * ns ** 3 / t_mm / 1e9, "o-", color=lm.ACCENT, ms=3, lw=1.4)
    ax.semilogx(ns, 2 * ns ** 2 / t_mv / 1e9, "s-", color=lm.GREEN, ms=2.8, lw=1.2)
    ax.semilogx(ns, ns ** 2 / t_add / 1e9, "^-", color=lm.GOLD, ms=3, lw=1.2)
    top = (2 * ns ** 3 / t_mm / 1e9)
    ax.text(ns[-1], top[-1] * 1.04, "matrix $\\times$ matrix", color=lm.ACCENT,
            fontsize=8, ha="right", va="bottom")
    mv = 2 * ns ** 2 / t_mv / 1e9
    ad = ns ** 2 / t_add / 1e9
    k = int(np.argmax(mv))
    ax.text(ns[k], mv[k] + 0.04 * top.max(), "matrix $\\times$ vector",
            color=lm.GREEN, fontsize=8, ha="center", va="bottom")
    lm.annotate(ax, "element-wise add", xy=(700, np.interp(700, ns, ad)),
                xytext=(200, 0.45 * top.max()), color=lm.WARN, va="bottom")
    ax.set_ylim(0, top.max() * 1.18)
    ax.set_xlabel("matrix size $n$")
    ax.set_ylabel("useful GFLOP/s")
    ax.set_title("(b) arithmetic actually achieved", fontsize=8.5)
    lm.save(fig, __file__, "ch08_timing")


if __name__ == "__main__":
    main()
