"""Chapter 1: learning a filter by gradient descent.

The input is the (mean-centred, greyscale) photograph; the target is the same
photograph filtered with the Sobel-x kernel. A 3x3 kernel starts random and
is trained by plain gradient descent on the mean squared error, using the
gradient dL/dK = (X cross-correlated with the error map) / M derived in the text.

ch01_learn : kernel snapshots and the training loss.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import lmstyle as lm
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import matplotlib.cbook as cbook

lm.setup(accent="AF601A")
DIV = lm.cmap("diverging")
SOBEL_X = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], float)


def xcorr2d(X, K):
    kh, kw = K.shape
    H, W = X.shape
    Y = np.zeros((H - kh + 1, W - kw + 1))
    for a in range(kh):
        for b in range(kw):
            Y += K[a, b] * X[a:a + H - kh + 1, b:b + W - kw + 1]
    return Y


def grey_photo(step=2):
    rgb = mpimg.imread(cbook.get_sample_data("grace_hopper.jpg", asfileobj=False))
    g = (rgb @ np.array([0.299, 0.587, 0.114])) / 255.0
    H, W = g.shape
    g = g[: H // step * step, : W // step * step]
    return g.reshape(H // step, step, W // step, step).mean(axis=(1, 3))


def train(steps=3001, snaps=(0, 10, 100, 3000)):
    X = grey_photo(2)
    X = X - X.mean()
    T = xcorr2d(X, SOBEL_X)
    M = T.size
    oh, ow = T.shape
    # patches as rows: dL/dK[a,b] = sum_ij E[i,j] X[i+a, j+b] / M  ==  P @ E / M
    P = np.stack([X[a:a + oh, b:b + ow].ravel() for a in range(3) for b in range(3)])
    lam_max = np.linalg.eigvalsh(P @ P.T / M).max()
    eta = 1.0 / lam_max
    rng = np.random.default_rng(1)
    K = rng.normal(0, 0.5, (3, 3))
    E = xcorr2d(X, K) - T
    assert np.allclose((P @ E.ravel() / M).reshape(3, 3),
                       xcorr2d(X, E) / M)            # the formula in the text
    losses, kept = [], {}
    for t in range(steps):
        E = xcorr2d(X, K) - T
        losses.append(0.5 * np.sum(E ** 2) / M)
        if t in snaps:
            kept[t] = K.copy()
        K = K - eta * (P @ E.ravel() / M).reshape(3, 3)
    print("eta = %.3f; loss %.4f -> %.2e" % (eta, losses[0], losses[-1]))
    print("final kernel:\n", np.round(K, 2))
    return np.array(losses), kept


def fig_learn():
    losses, kept = train()
    fig = plt.figure(figsize=(lm.WIDTHS["wide"], 2.05))
    w = 0.108
    for k, (t, K) in enumerate(list(kept.items()) + [("target", SOBEL_X)]):
        ax = fig.add_axes([0.0 + k * (w + 0.016), 0.30, w, w * 6.4 / 2.05])
        ax.imshow(K, cmap=DIV, vmin=-2.6, vmax=2.6, interpolation="nearest")
        for (a, b), v in np.ndenumerate(K):
            ax.text(b, a, (f"{v:.1f}" if t != "target" else f"{v:g}").replace("-0.0", "0.0"), ha="center",
                    va="center", fontsize=7.2, color=lm.INK)
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(True)
            sp.set_color(lm.ACCENT if t == "target" else "#AAAAAA")
            sp.set_linewidth(1.2 if t == "target" else 0.5)
        ax.set_title(f"step {t}" if t != "target" else "Sobel $x$ (target)",
                     fontsize=7.5, pad=3, color=lm.ACCENT if t == "target" else lm.INK)
    axL = fig.add_axes([0.725, 0.2, 0.275, 0.68])
    steps = np.arange(len(losses))
    axL.semilogy(steps, losses, color=lm.ACCENT)
    for t in kept:
        axL.plot(t, losses[t], "o", ms=3.5, color=lm.CORAL, zorder=3)
    axL.set_xlabel("gradient-descent step", fontsize=7.5)
    axL.set_xticks([0, 1000, 2000, 3000])
    axL.set_ylabel("loss $\\mathcal{L}$", fontsize=7.5)
    axL.set_title("training loss (log scale)", fontsize=7.5, pad=3)
    lm.save(fig, __file__, "ch01_learn")


if __name__ == "__main__":
    fig_learn()
