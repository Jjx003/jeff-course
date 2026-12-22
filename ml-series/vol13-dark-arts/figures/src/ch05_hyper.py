"""Figure: composing residual mixing matrices across depth, as in hyper-connections.
Unconstrained near-identity matrices vs. Sinkhorn-projected (doubly stochastic)
ones, as in manifold-constrained hyper-connections. Random matrices only."""
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "shared"))
import numpy as np  # noqa: E402
import lmstyle as lm  # noqa: E402

lm.setup(accent="9A6B12")
rng = np.random.default_rng(0)
n, L, R, eps = 4, 64, 300, 0.3


def sinkhorn(A, iters=30):
    for _ in range(iters):
        A = A / A.sum(1, keepdims=True)
        A = A / A.sum(0, keepdims=True)
    return A


res = {"free": np.zeros((R, L, 2)), "ds": np.zeros((R, L, 2))}
for r in range(R):
    Pf = np.eye(n)
    Pd = np.eye(n)
    for l in range(L):
        G = rng.normal(size=(n, n))
        Hf = np.eye(n) + eps * G
        Hd = sinkhorn(np.exp(3.0 * np.eye(n) + eps * G))
        Pf = Hf @ Pf
        Pd = Hd @ Pd
        sf = np.linalg.svd(Pf, compute_uv=False)
        sd = np.linalg.svd(Pd, compute_uv=False)
        res["free"][r, l] = sf[0], sf[-1]
        res["ds"][r, l] = sd[0], sd[-1]

fig, ax = lm.figure("text", aspect=0.6)
ls = np.arange(1, L + 1)
for key, col, name in (("free", lm.CORAL, "unconstrained"), ("ds", lm.ACCENT, "doubly stochastic")):
    for j, lsty in ((0, "-"), (1, "--")):
        v = res[key][:, :, j]
        lo, med, hi = np.percentile(v, [10, 50, 90], axis=0)
        ax.fill_between(ls, lo, hi, color=col, alpha=0.15, lw=0)
        ax.plot(ls, med, color=col, ls=lsty, lw=1.6)
ax.set_yscale("log")
ax.axhline(1, color=lm.GRAY, lw=0.7, ls=":")
ax.set_xlim(1, L)
ax.set_xlabel(r"depth $L$ (number of mixing matrices multiplied)")
ax.set_ylabel(r"singular values of $\mathbf{H}_L\cdots\mathbf{H}_1$")
ax.text(40, res["free"][:, 39, 0].mean() * 2.2, "unconstrained, largest", color=lm.CORAL, fontsize=8, ha="center")
ax.text(46, np.median(res["free"][:, 45, 1]) / 400, "unconstrained, smallest", color=lm.CORAL, fontsize=8, ha="center")
ax.text(40, 1.6, "doubly stochastic, largest = 1 exactly", color=lm.ACCENT, fontsize=8, ha="center")
lm.annotate(ax, "doubly stochastic,\nsmallest", (24, np.median(res["ds"][:, 23, 1])), (6, 1e-8), color=lm.ACCENT)
print("free max median at L", np.median(res["free"][:, -1, 0]), "min", np.median(res["free"][:, -1, 1]))
print("ds max", res["ds"][:, :, 0].max(), "min median", np.median(res["ds"][:, -1, 1]), np.median(res["ds"][:, 9, 1]))
lm.save(fig, __file__, "ch05_hyper")
