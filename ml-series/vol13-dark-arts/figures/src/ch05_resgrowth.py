"""Figure: how the residual stream grows with depth at initialisation, and the
'ensemble of paths' view of a residual network. Random networks only (NumPy)."""
import pathlib
import sys
from math import comb

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "shared"))
import numpy as np  # noqa: E402
import lmstyle as lm  # noqa: E402

lm.setup(accent="9A6B12")
rng = np.random.default_rng(0)
N, L, B = 256, 48, 64


def rms(x):
    return np.sqrt((x ** 2).mean())


def ln(x):
    x = x - x.mean(1, keepdims=True)
    return x / np.sqrt((x ** 2).mean(1, keepdims=True) + 1e-5)


def branch(x, W1, W2):
    # a He-initialised two-layer ReLU MLP: keeps the scale of its input
    return np.maximum(x @ W1, 0) @ W2


def simulate(kind, alpha):
    x = rng.normal(size=(B, N))
    out = [rms(x) ** 2]
    for _ in range(L):
        W1 = rng.normal(size=(N, N)) * np.sqrt(2 / N)
        W2 = rng.normal(size=(N, N)) * np.sqrt(1 / N)
        if kind == "none":
            x = x + alpha * branch(x, W1, W2)
        elif kind == "pre":
            x = x + alpha * branch(ln(x), W1, W2)
        elif kind == "post":
            x = ln(x + alpha * branch(x, W1, W2))
        out.append(rms(x) ** 2)
    return np.array(out)


fig, axes = lm.figure("wide", aspect=0.36, ncols=2)
fig.subplots_adjust(wspace=0.32)
ax = axes[0]
ls = np.arange(L + 1)
cases = [("none", 1.0, lm.CORAL, r"no norm, $\alpha=1$", 2.0 ** ls),
         ("none", 1 / np.sqrt(L), lm.PURPLE, r"no norm, $\alpha=1/\sqrt{L}$", (1 + 1 / L) ** ls),
         ("pre", 1.0, lm.ACCENT, r"pre-norm, $\alpha=1$", 1 + ls),
         ("post", 1.0, lm.BLUE, r"post-norm", np.ones_like(ls, dtype=float))]
for kind, a, col, lab, theory in cases:
    sim = simulate(kind, a)
    ax.plot(ls, theory, color=col, lw=1.2, ls="--", alpha=0.8)
    ax.plot(ls[::3], sim[::3], "o", color=col, ms=3, mfc="white", mew=0.9)
ax.set_yscale("log")
ax.set_xlabel(r"block $\ell$")
ax.set_ylabel(r"stream variance $\mathrm{Var}(x^{(\ell)})$")
ax.set_xlim(0, L)
ax.text(12.5, 1200, r"no norm, $\alpha=1$:  $2^{\ell}$", color=lm.CORAL, fontsize=8, ha="left", va="center")
ax.text(28, 110, r"pre-norm: $1+\ell$", color=lm.ACCENT, fontsize=8)
ax.text(26, 4.6, r"no norm, $\alpha=1/\sqrt{L}$: $\to e$", color=lm.PURPLE, fontsize=8)
ax.text(30, 0.62, "post-norm: 1", color=lm.BLUE, fontsize=8)
ax.set_ylim(0.45, 3e3)
ax.set_title("(a) the stream at initialisation", loc="left")

# (b) ensemble of paths: L blocks, a path picks a subset of k branches
ax = axes[1]
Lb = 54
ks = np.arange(Lb + 1)
counts = np.array([comb(Lb, k) for k in ks], dtype=float)
frac = counts / counts.sum()
ax.bar(ks, frac, width=0.85, color=lm.GRAY, alpha=0.45, label="share of paths")
# gradient carried by length-k paths in a random linear residual net,
# x <- x + a W x (W Gaussian, std 1/sqrt(N)): track the k-th order term
Nw, a = 128, 0.5
P = [np.eye(Nw)] + [np.zeros((Nw, Nw)) for _ in range(Lb)]
for _ in range(Lb):
    W = rng.normal(size=(Nw, Nw)) * a / np.sqrt(Nw)
    for k in range(Lb, 0, -1):
        P[k] = P[k] + W @ P[k - 1]
contrib = np.array([np.linalg.norm(Pk) for Pk in P])
contrib = contrib / contrib.sum()
ax.plot(ks, contrib, "-", color=lm.ACCENT, lw=1.8)
ax.plot(ks, contrib, "o", color=lm.ACCENT, ms=2.5)
ax.set_xlabel(r"path length $k$ (branches the path goes through)")
ax.set_ylabel("fraction")
ax.set_xlim(-0.5, 54.5)
kpk = ks[np.argmax(contrib)]
lm.annotate(ax, "where the signal\nactually flows", (kpk + 1.5, contrib.max() * 0.93), (kpk + 9, contrib.max() * 0.95), color=lm.ACCENT)
ax.text(39, frac.max() * 0.62, "how many\npaths exist", color=lm.GRAY, fontsize=8, ha="left")
ax.set_title(r"(b) 54 blocks as an ensemble of $2^{54}$ paths", loc="left")
print("peak path length", kpk, "binomial peak", ks[np.argmax(frac)])
lm.save(fig, __file__, "ch05_resgrowth")
