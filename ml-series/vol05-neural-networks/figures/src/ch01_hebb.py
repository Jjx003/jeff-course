"""Chapter 1: Hebbian learning on a linear neuron y = w.x.  The weight vector
swings round to the principal direction of the data and its length grows
exponentially; Oja's normalised variant keeps the length at 1.
Synthetic data: a seeded, correlated 2-D Gaussian cloud."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib.pyplot as plt
import lmstyle as lm

lm.setup(accent="283593")
rng = np.random.default_rng(3)
C = np.array([[1.0, 0.75], [0.75, 0.8]])
X = rng.multivariate_normal([0, 0], C, size=400)
evals, evecs = np.linalg.eigh(np.cov(X.T, bias=True))
pc1 = evecs[:, -1]
pc1 = pc1 if pc1[0] > 0 else -pc1   # draw it pointing up and to the right

eta, T = 0.01, 600
w = np.array([-0.5, 0.4]); v = w / np.linalg.norm(w)
W, V = [w.copy()], [v.copy()]
order = rng.integers(0, len(X), size=T)
for t in range(T):
    x = X[order[t]]
    y = w @ x
    w = w + eta * y * x                      # Hebb
    yv = v @ x
    v = v + eta * yv * (x - yv * v)          # Oja (1982)
    W.append(w.copy()); V.append(v.copy())
W, V = np.array(W), np.array(V)

fig, (a1, a2) = plt.subplots(1, 2, figsize=(lm.WIDTHS["text"], 2.55),
                             gridspec_kw=dict(width_ratios=[1, 1]))
a1.scatter(X[:, 0], X[:, 1], s=4, color=lm.GRAY, alpha=0.22, lw=0)
s = 2.6
a1.plot([-s * pc1[0], s * pc1[0]], [-s * pc1[1], s * pc1[1]], color=lm.GRAY,
        lw=0.8, ls=(0, (3, 2)))
steps = [0, 80, 160, 600]
shades = [0.35, 0.55, 0.78, 1.0]
for t, al in zip(steps, shades):
    d = W[t] / np.linalg.norm(W[t]) * 2.0
    a1.annotate("", xy=d, xytext=(0, 0),
                arrowprops=dict(arrowstyle="-|>", color=lm.ACCENT, lw=1.6, alpha=al,
                                shrinkA=0, shrinkB=0, mutation_scale=9))
    a1.text(d[0] * 1.24, d[1] * 1.24, f"$t={t}$", fontsize=7.5, color=lm.ACCENT,
            ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.85))
a1.text(s * pc1[0] * 0.75, s * pc1[1] * 0.75 + 0.3, "top eigenvector", fontsize=7.5, color=lm.GRAY,
        ha="right", va="bottom")
a1.set_xlim(-3.0, 3.0); a1.set_ylim(-3.0, 3.0); a1.set_aspect("equal")
a1.set_xticks([]); a1.set_yticks([])
a1.spines["left"].set_visible(False); a1.spines["bottom"].set_visible(False)
a1.set_title("(a) direction of $\\mathbf{w}$", loc="left", fontsize=9)

t = np.arange(T + 1)
a2.semilogy(t, np.linalg.norm(W, axis=1), color=lm.CORAL)
a2.semilogy(t, np.linalg.norm(V, axis=1), color=lm.GREEN)
a2.text(330, np.linalg.norm(W[330]) * 2.5, "Hebb", color=lm.CORAL, fontsize=8.5, ha="right")
a2.text(560, 1.6, "Oja", color=lm.GREEN, fontsize=8.5, ha="right")
a2.set_xlabel("update step $t$")
a2.set_ylabel(r"length $\|\mathbf{w}\|$")
a2.set_title("(b) length of $\\mathbf{w}$", loc="left", fontsize=9)
fig.subplots_adjust(wspace=0.35)
print("final Hebb norm", np.linalg.norm(W[-1]), "cos with pc1", abs(W[-1] @ pc1) / np.linalg.norm(W[-1]))
print("lambda1", evals[-1], "pred growth per step ~", 1 + eta * evals[-1])
lm.save(fig, __file__, "ch01_hebb")
