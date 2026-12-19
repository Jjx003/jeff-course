"""Chapter 4: softmax regression with three classes.
Synthetic 2D data (seeded): three isotropic Gaussian blobs, 50 points each.
Model p(k | x) = softmax(W x + b)_k, fitted by gradient descent on the mean
cross-entropy (+ a tiny L2 penalty 1e-3/2 ||W||^2 to keep it tidy).
Figure: ch04_softmax: (a) decision regions with data; (b)-(d) p(k | x)."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, ListedColormap
import lmstyle as lm

lm.setup(accent="A93226")


def softmax(A):
    A = A - A.max(axis=-1, keepdims=True)     # the log-sum-exp shift
    E = np.exp(A)
    return E / E.sum(axis=-1, keepdims=True)


def fit(X, y, K, steps=3000, eta=0.5, lam=1e-3):
    N, D = X.shape
    W = np.zeros((K, D)); b = np.zeros(K)
    Y = np.eye(K)[y]
    for _ in range(steps):
        P = softmax(X @ W.T + b)
        G = (P - Y) / N                        # dL/da for every example
        W -= eta * (G.T @ X + lam * W)
        b -= eta * G.sum(0)
    P = softmax(X @ W.T + b)
    print("train acc", (P.argmax(1) == y).mean(), " mean CE", -np.log(P[np.arange(N), y]).mean())
    return W, b


def fig_softmax():
    rng = np.random.default_rng(11)
    mus = np.array([[-1.5, -0.6], [1.5, -0.8], [0.0, 1.5]])
    X = np.vstack([rng.normal(m, 0.8, (50, 2)) for m in mus])
    y = np.repeat(np.arange(3), 50)
    W, b = fit(X, y, 3)
    print("W =", W.round(2), " b =", b.round(2))
    g1 = np.linspace(-4, 4, 400); g2 = np.linspace(-3.5, 4, 400)
    G1, G2 = np.meshgrid(g1, g2)
    G = np.stack([G1, G2], -1)
    P = softmax(G @ W.T + b)
    cols = [lm.BLUE, lm.CORAL, lm.GREEN]
    names = ["class 1", "class 2", "class 3"]
    fig, axs = plt.subplots(1, 4, figsize=(lm.WIDTHS["wide"], 1.95),
                            gridspec_kw=dict(wspace=0.08, width_ratios=[1.25, 1, 1, 1]))
    ax = axs[0]
    region = P.argmax(-1)
    ax.contourf(G1, G2, region, levels=[-0.5, 0.5, 1.5, 2.5],
                colors=[c + "30" for c in cols])
    ax.contour(G1, G2, region, levels=[0.5, 1.5], colors=lm.INK, linewidths=1.2)
    for k in range(3):
        ax.scatter(X[y == k, 0], X[y == k, 1], s=6, color=cols[k], lw=0, alpha=0.9)
    ax.set_title("(a) regions", fontsize=8.5, loc="left")
    for k in range(3):
        ax2 = axs[k + 1]
        cm = LinearSegmentedColormap.from_list("c", ["#FFFFFF", cols[k]])
        ax2.contourf(G1, G2, P[..., k], levels=np.linspace(0, 1, 11), cmap=cm)
        ax2.contour(G1, G2, P[..., k], levels=[0.5], colors=lm.INK, linewidths=0.7, linestyles="dashed")
        ax2.set_title(f"({'bcd'[k]}) $p(y{{=}}{k+1} \\mid \\mathbf{{x}})$", fontsize=8.5, loc="left")
    for a in axs:
        a.set_xlim(-4, 4); a.set_ylim(-3.5, 4); a.set_aspect("equal")
        a.set_xticks([]); a.set_yticks([])
        for sp in a.spines.values():
            sp.set_visible(True); sp.set_color("#BBBBBB"); sp.set_linewidth(0.6)
    lm.save(fig, __file__, "ch04_softmax")


if __name__ == "__main__":
    fig_softmax()
