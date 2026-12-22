"""Ch07: sample-wise double descent in isotropic least squares (theory + simulation)."""
import sys, pathlib
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import lmstyle as lm
lm.setup(accent="9A6B12")

P, S2, R2 = 100, 0.25, 1.0
rng = np.random.default_rng(7)


def theory(n):
    """Expected test MSE of min-norm least squares (Hastie et al. 2019 form)."""
    if n > P + 1:
        return S2 + S2 * P / (n - P - 1)
    if P > n + 1:
        return S2 + R2 * (1 - n / P) + S2 * n / (P - n - 1)
    return np.inf


def simulate(n, trials=300):
    errs = []
    for _ in range(trials):
        w = rng.standard_normal(P)
        w *= np.sqrt(R2) / np.linalg.norm(w)
        X = rng.standard_normal((n, P))
        y = X @ w + np.sqrt(S2) * rng.standard_normal(n)
        wh = np.linalg.pinv(X) @ y
        errs.append(np.sum((wh - w) ** 2) + S2)
    return np.mean(errs)


fig, (ax, bx) = lm.figure("wide", aspect=0.36, ncols=2)
ns = np.arange(5, 401)
th = np.array([theory(n) for n in ns])
left, right = ns < P - 1, ns > P + 1
for m in (left, right):
    ax.plot(ns[m], th[m], color=lm.ACCENT, lw=1.8, zorder=2)
ns_sim = [10, 25, 40, 50, 60, 70, 80, 90, 120, 140, 170, 200, 250, 300, 400]
ax.plot(ns_sim, [simulate(n) for n in ns_sim], "o", ms=3.6, color=lm.INK,
        mfc="white", mew=0.9, zorder=3)
ax.axvline(P, color=lm.GRAY, lw=0.7, ls=":")
ax.axhline(S2, color=lm.GRAY, lw=0.7, ls="--")
ax.text(398, S2 * 0.92, r"noise floor $\sigma^2$", ha="right", va="top", fontsize=7.5, color=lm.GRAY)
ax.text(P + 4, 0.165, r"$N=D$", fontsize=7.5, color=lm.GRAY, va="bottom")
ax.set_yscale("log")
ax.set_ylim(0.15, 10)
ax.set_xlim(0, 400)
ax.set_yticks([0.25, 0.5, 1, 2, 5, 10])
ax.set_yticklabels(["0.25", "0.5", "1", "2", "5", "10"])
ax.set_xlabel(r"number of training examples $N$")
ax.set_ylabel("test mean squared error")
ax.set_title(r"(a) $D=100$ features, more and more data", loc="left")
for n, xt, yt in ((50, 8, 0.38), (90, 135, 4.6)):
    lm.annotate(ax, f"$N={n}$: {theory(n):.2f}", (n, theory(n)), (xt, yt), color=lm.CORAL)
ax.plot([50, 90], [theory(50), theory(90)], "o", color=lm.CORAL, ms=4.5, zorder=4)
ax.text(230, 1.6, "theory (curve)\nsimulation (dots)", fontsize=7.5, color=lm.INK)

# (b) decomposition for n < p
nb = np.arange(2, P - 1)
bias = R2 * (1 - nb / P)
var = S2 * nb / (P - nb - 1)
bx.fill_between(nb, 0, bias, color=lm.BLUE, alpha=0.25, lw=0)
bx.plot(nb, bias, color=lm.BLUE, lw=1.5)
bx.plot(nb, var, color=lm.CORAL, lw=1.5)
bx.plot(nb, bias + var, color=lm.ACCENT, lw=1.8)
bx.set_ylim(0, 2.5)
bx.set_xlim(0, 100)
bx.text(3, 0.3, "bias: unseen part of $\\mathbf{w}^\\star$", color=lm.BLUE, fontsize=7.5)
bx.text(70, 1.35, "variance:\nnoise blown up", color=lm.CORAL, fontsize=7.5, ha="right")
bx.text(85, 2.3, "sum", color=lm.ACCENT, fontsize=7.5, ha="right")
bx.set_xlabel(r"$N$ (still fewer than $D=100$)")
bx.set_ylabel("excess test error")
bx.set_title("(b) where the error comes from, $N<D$", loc="left")
fig.tight_layout(w_pad=2.0)
lm.save(fig, __file__, "ch07_double_descent")
