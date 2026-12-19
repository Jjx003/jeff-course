"""Chapter 6: SVD of a photograph.

Produces
  ch06_opening.pdf   rank-k approximations of a 600 x 512 photograph
  ch06_layers.pdf    individual rank-one layers u_i v_i^T as "plaid" outer products
  ch06_spectrum.pdf  singular values and rank-k error: photograph vs. random static
The photograph is the official U.S. Navy portrait of Grace Hopper (public
domain), shipped with matplotlib as sample data, converted to greyscale.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib
import lmstyle as lm
import matplotlib.pyplot as plt
from PIL import Image

lm.setup(accent="1A5276")

path = pathlib.Path(matplotlib.get_data_path()) / "sample_data" / "grace_hopper.jpg"
X = np.asarray(Image.open(path).convert("L"), dtype=float) / 255.0   # 600 x 512
m, n = X.shape
U, s, Vt = np.linalg.svd(X, full_matrices=False)


def approx(k):
    return (U[:, :k] * s[:k]) @ Vt[:k]


def fig_opening():
    ks = [1, 5, 20, 50, None]
    fig, axes = plt.subplots(1, 5, figsize=(lm.WIDTHS["wide"], 1.95))
    plt.subplots_adjust(left=0, right=1, bottom=0.0, top=0.80, wspace=0.05)
    for ax, k in zip(axes, ks):
        img = X if k is None else np.clip(approx(k), 0, 1)
        ax.imshow(img, cmap="gray", vmin=0, vmax=1, interpolation="lanczos")
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
        if k is None:
            ax.set_title("original\n307,200 numbers", fontsize=8)
        else:
            stored = k * (m + n + 1)
            ax.set_title(f"rank {k}\n{stored:,} numbers ({100 * stored / (m * n):.1f}%)",
                         fontsize=8)
    lm.save(fig, __file__, "ch06_opening")


def fig_layers():
    idx = [0, 1, 2, 9]
    fig = plt.figure(figsize=(lm.WIDTHS["wide"], 2.05))
    outer = fig.add_gridspec(1, len(idx), wspace=0.12, left=0.0, right=1.0,
                             bottom=0.02, top=0.86)
    cm = lm.cmap("diverging")
    for j, i in enumerate(idx):
        g = outer[j].subgridspec(2, 2, width_ratios=[0.22, 1], height_ratios=[0.22, 1],
                                 wspace=0.04, hspace=0.04)
        axu = fig.add_subplot(g[1, 0]); axv = fig.add_subplot(g[0, 1])
        axm = fig.add_subplot(g[1, 1])
        u, v = U[:, i], Vt[i]
        sgn = 1.0 if v.sum() >= 0 else -1.0      # sign is arbitrary: fix one
        u, v = sgn * u, sgn * v
        L = np.outer(u, v)
        lim = np.abs(L).max()
        axm.imshow(L, cmap=cm, vmin=-lim, vmax=lim, aspect="auto", interpolation="nearest")
        axu.plot(u, np.arange(m), color=lm.ACCENT, lw=0.8)
        axu.axvline(0, color="#CCCCCC", lw=0.5)
        axu.set_ylim(m, 0)
        axv.plot(np.arange(n), v, color=lm.ACCENT, lw=0.8)
        axv.axhline(0, color="#CCCCCC", lw=0.5)
        axv.set_xlim(0, n)
        axm.set_xlim(-0.5, n - 0.5)
        for a in (axu, axv, axm):
            a.set_xticks([]); a.set_yticks([])
            for sp in a.spines.values():
                sp.set_visible(False)
        axv.set_title(rf"layer {i + 1}:  $\sigma_{{{i + 1}}} = {s[i]:.0f}$" if s[i] >= 10 else
                      rf"layer {i + 1}:  $\sigma_{{{i + 1}}} = {s[i]:.1f}$",
                      fontsize=8, loc="left", x=-0.2)
        if j == 0:
            axu.text(0.5, -0.04, r"$\mathbf{u}_i$", transform=axu.transAxes, ha="center",
                     va="top", fontsize=8, color=lm.ACCENT)
            axv.text(-0.04, 0.3, r"$\mathbf{v}_i^{\mathsf{T}}$", transform=axv.transAxes,
                     ha="right", va="center", fontsize=8, color=lm.ACCENT)
    lm.save(fig, __file__, "ch06_layers")


def fig_spectrum():
    rng = np.random.default_rng(6)
    N = rng.uniform(-0.5, 0.5, size=(m, n))
    N *= np.linalg.norm(X) / np.linalg.norm(N)          # same total size as the photo
    sN = np.linalg.svd(N, compute_uv=False)
    ks = np.arange(0, n + 1)
    def rel_err(sv):
        tail = np.concatenate([np.cumsum((sv ** 2)[::-1])[::-1], [0.0]])
        return np.sqrt(tail / tail[0])
    eX, eN = rel_err(s), rel_err(sN)

    fig, (a0, a1) = plt.subplots(1, 2, figsize=(lm.WIDTHS["text"], 2.2))
    plt.subplots_adjust(wspace=0.42, left=0.12, right=0.99, bottom=0.2, top=0.9)
    i = np.arange(1, n + 1)
    a0.semilogy(i, s, color=lm.ACCENT, lw=1.5)
    a0.semilogy(i, sN, color=lm.CORAL, lw=1.5)
    a0.text(30, 0.03, "photograph", color=lm.ACCENT, fontsize=8.5)
    a0.text(170, sN[169] * 1.8, "random static", color=lm.CORAL, fontsize=8.5)
    a0.set_xlabel(r"index $i$", fontsize=8)
    a0.set_ylabel(r"singular value $\sigma_i$", fontsize=8)
    a0.set_xlim(0, n)
    a0.set_title("(a) singular values (log scale)", fontsize=8.5, loc="left")

    a1.plot(ks, eX, color=lm.ACCENT, lw=1.5)
    a1.plot(ks, eN, color=lm.CORAL, lw=1.5)
    a1.plot([20], [eX[20]], "o", color=lm.ACCENT, ms=3.5)
    a1.plot([20], [eN[20]], "o", color=lm.CORAL, ms=3.5)
    lm.annotate(a1, f"rank 20:\n{100 * eX[20]:.0f}% error", (20, eX[20]), (75, 0.36),
                color=lm.ACCENT)
    lm.annotate(a1, f"rank 20: {100 * eN[20]:.0f}% error", (20, eN[20]), (80, 0.98),
                color=lm.CORAL)
    a1.set_xlim(0, 300); a1.set_ylim(0, 1.08)
    a1.set_xlabel(r"rank $k$ kept", fontsize=8)
    a1.set_ylabel("relative error", fontsize=8)
    a1.set_title(r"(b) error of the best rank-$k$ copy", fontsize=8.5, loc="left")
    lm.save(fig, __file__, "ch06_spectrum")
    print("rank-20 errors", eX[20], eN[20], "sN range", sN[0], sN[-1])


if __name__ == "__main__":
    fig_opening()
    fig_layers()
    fig_spectrum()
