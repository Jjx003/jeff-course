"""Chapter 2: depth versus width.
 - ch02_sawtooth: composing the tent map t(x) = 2ReLU(x) - 4ReLU(x - 1/2)
   with itself. k layers of 2 units give 2^k linear pieces; a single hidden
   layer of n ReLUs gives at most n+1 pieces. Panel (e) compares the counts.
 - ch02_regions: a small random ReLU network on the plane. Layer-1 units cut
   along straight lines; layer-2 units cut along bent lines that kink where
   they cross layer-1 lines; the output is a piecewise-planar surface.
Piece/region counts are computed numerically here."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import lmstyle as lm
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

lm.setup(accent="283593")
plt.rcParams["savefig.dpi"] = 300      # for the rasterised 3-D surface
relu = lambda z: np.maximum(z, 0)
tent = lambda x: 2 * relu(x) - 4 * relu(x - 0.5)


def count_pieces(x, y):
    s = np.diff(y) / np.diff(x)
    return 1 + int(np.sum(np.abs(np.diff(s)) > 1e-6))


def fig_sawtooth():
    x = np.linspace(0, 1, 2 ** 12 + 1)     # dyadic grid: kinks land on grid points
    fig, axes = plt.subplots(1, 5, figsize=(lm.WIDTHS["wide"], 1.75),
                             gridspec_kw=dict(width_ratios=[1, 1, 1, 1, 1.25]))
    y = x.copy()
    for k, ax, lab in zip([1, 2, 3, 5], axes[:4], "abcd"):
        y = x.copy()
        for _ in range(k):
            y = tent(y)
        p = count_pieces(x, y)
        print(f"depth {k}: {p} pieces with {2*k} ReLUs")
        ax.plot(x, y, color=lm.ACCENT, lw=1.1 if k < 5 else 0.6)
        ax.set_title(f"({lab}) {k} layer{'s' if k > 1 else ''}, {2*k} units", fontsize=8)
        ax.text(0.5, -0.33, f"{p} pieces", ha="center", fontsize=8, color=lm.CORAL)
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_ylim(-0.05, 1.08); ax.set_xlim(0, 1)
        ax.spines["left"].set_visible(False)
    ax = axes[4]
    units = np.arange(2, 21)
    deep = 2.0 ** (units / 2)
    ax.semilogy(units, deep, color=lm.ACCENT, lw=1.4)
    ax.semilogy(units, units + 1, color=lm.CORAL, lw=1.4)
    ax.text(2.3, 2 ** 7.7, "deep, width 2:\n$2^{n/2}$ pieces", fontsize=7, color=lm.ACCENT)
    ax.text(12, 3.6, "one layer: $\\leq n{+}1$", fontsize=7, color=lm.CORAL)
    ax.set_xlabel("ReLU units $n$", labelpad=0)
    ax.set_ylabel("linear pieces", labelpad=1)
    ax.set_xticks([2, 10, 20])
    ax.set_title("(e) pieces vs. units", fontsize=8)
    fig.tight_layout(w_pad=0.7)
    lm.save(fig, __file__, "ch02_sawtooth")


SEED = 125


def region_colors(r, seed=0):
    import colorsys
    rng = np.random.default_rng(seed)
    hues = (np.arange(r) * 0.618034 + rng.random()) % 1.0
    rng.shuffle(hues)
    return [colorsys.hsv_to_rgb(h, 0.18, 0.97) for h in hues]


def fig_regions():
    rng = np.random.default_rng(SEED)
    n1, n2 = 6, 6
    th = rng.uniform(0, np.pi, n1)
    W1 = np.stack([np.cos(th), np.sin(th)], 1) * np.where(rng.random(n1) < 0.5, -1, 1)[:, None]
    b1 = rng.uniform(-1.2, 1.2, n1)
    W2 = rng.normal(0, 1, (n2, n1)); b2 = rng.normal(0, 0.5, n2)
    w3 = rng.normal(0, 1, n2); b3 = 0.0
    L = 2.2
    g = np.linspace(-L, L, 700)
    X, Y = np.meshgrid(g, g)
    P = np.stack([X.ravel(), Y.ravel()], 1)
    A1 = P @ W1.T + b1; H1 = relu(A1)
    A2 = H1 @ W2.T + b2; H2 = relu(A2)
    out = (H2 @ w3 + b3).reshape(X.shape)

    def pattern_ids(*As):
        bits = np.concatenate([(A > 0) for A in As], 1).astype(np.int64)
        keys = bits @ (1 << np.arange(bits.shape[1]))
        _, ids = np.unique(keys, return_inverse=True)
        return ids.reshape(X.shape), ids.max() + 1

    id1, r1 = pattern_ids(A1)
    id2, r2 = pattern_ids(A1, A2)
    print("regions after layer 1:", r1, " after layer 2:", r2)
    pastel = ["#DDE3F3", "#F6DCD3", "#DCEFE0", "#E6E1F2", "#F7ECCF", "#E4E6EA",
              "#CFE3EE", "#F2D7E3", "#E9F0D2", "#D9E9EC"]
    rng2 = np.random.default_rng(3)
    fig = plt.figure(figsize=(lm.WIDTHS["wide"], 2.25))
    ax1 = fig.add_axes([0.0, 0.04, 0.3, 0.84])
    ax2 = fig.add_axes([0.33, 0.04, 0.3, 0.84])
    ax3 = fig.add_axes([0.64, -0.06, 0.38, 1.04], projection="3d")
    for ax, ids, r, title in [(ax1, id1, r1, f"(a) layer 1: {n1} straight cuts"),
                              (ax2, id2, r2, f"(b) layer 2: {n2} bent cuts")]:
        cols = ListedColormap(region_colors(r, seed=r))
        ax.imshow(ids, origin="lower", extent=[-L, L, -L, L], cmap=cols, interpolation="nearest")
        for j in range(n1):
            ax.contour(X, Y, A1[:, j].reshape(X.shape), levels=[0], colors=lm.ACCENT,
                       linewidths=0.9 if ax is ax1 else 0.6, alpha=1 if ax is ax1 else 0.45)
        if ax is ax2:
            for j in range(n2):
                ax.contour(X, Y, A2[:, j].reshape(X.shape), levels=[0], colors=lm.CORAL, linewidths=1.0)
        ax.set_xlim(-L, L); ax.set_ylim(-L, L); ax.set_aspect("equal")
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_title(title, fontsize=8)
        ax.text(0.5, -0.07, f"{r} regions", transform=ax.transAxes, ha="center", fontsize=7.5,
                color=lm.GRAY)
    # (c) piecewise-planar output surface, each facet tinted by its region colour
    s = 3
    rc = np.array(region_colors(r2, seed=r2))
    Xs, Ys, Zs = X[::s, ::s], Y[::s, ::s], out[::s, ::s]
    # gentle Lambertian shading, computed here so the pastel region colours stay light
    gy, gx = np.gradient(Zs, Ys[:, 0], Xs[0, :])
    nrm = np.stack([-gx, -gy, np.ones_like(Zs)], -1)
    nrm /= np.linalg.norm(nrm, axis=-1, keepdims=True)
    light = np.array([-0.4, -0.6, 0.7]); light /= np.linalg.norm(light)
    lam = np.clip(nrm @ light, 0, 1)
    fc = rc[id2[::s, ::s]] * (0.72 + 0.28 * lam[..., None])
    fc = np.clip(fc, 0, 1)
    ax3.plot_surface(Xs, Ys, Zs, facecolors=fc, linewidth=0,
                     antialiased=False, rstride=1, cstride=1, shade=False, rasterized=True)
    ax3.view_init(elev=48, azim=-62)
    ax3.set_xticks([]); ax3.set_yticks([]); ax3.set_zticks([])
    ax3.xaxis.pane.set_alpha(0); ax3.yaxis.pane.set_alpha(0); ax3.zaxis.pane.set_alpha(0)
    for a in (ax3.xaxis, ax3.yaxis, ax3.zaxis):
        a.line.set_color("#BBBBBB"); a.line.set_linewidth(0.5)
    ax3.set_title("(c) output: flat facets", fontsize=8, y=0.93)
    lm.save(fig, __file__, "ch02_regions")


if __name__ == "__main__":
    fig_sawtooth()
    fig_regions()
