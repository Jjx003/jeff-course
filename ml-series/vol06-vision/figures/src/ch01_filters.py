"""Chapter 1 filter figures (all computed with a plain NumPy cross-correlation).

ch01_signal1d   : smoothing and differencing a noisy 1D step (synthetic signal).
ch01_gallery    : hand-designed 2D filters applied to a real photograph
                  (matplotlib's public-domain sample image of Grace Hopper).
ch01_gradient   : Sobel gradients: arrows on a synthetic blob; edge orientation
                  map of the photograph.
ch01_flip       : cross-correlation vs. convolution on a single bright pixel.
ch01_dice       : the distribution of a sum of dice is a repeated convolution.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import lmstyle as lm
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import matplotlib.cbook as cbook
from matplotlib.colors import LinearSegmentedColormap, hsv_to_rgb
from matplotlib.patches import Rectangle

lm.setup(accent="AF601A")
DIV = lm.cmap("diverging")


def xcorr2d(X, K):
    """'Valid' 2D cross-correlation: Y[i,j] = sum_ab K[a,b] X[i+a, j+b]."""
    kh, kw = K.shape
    H, W = X.shape
    Y = np.zeros((H - kh + 1, W - kw + 1))
    for a in range(kh):
        for b in range(kw):
            Y += K[a, b] * X[a:a + H - kh + 1, b:b + W - kw + 1]
    return Y


def conv2d_true(X, K):
    """True convolution = cross-correlation with the kernel rotated 180 degrees."""
    return xcorr2d(X, K[::-1, ::-1])


def grey_photo(step=2):
    rgb = mpimg.imread(cbook.get_sample_data("grace_hopper.jpg", asfileobj=False))
    g = (rgb @ np.array([0.299, 0.587, 0.114])) / 255.0
    H, W = g.shape
    g = g[: H // step * step, : W // step * step]
    return g.reshape(H // step, step, W // step, step).mean(axis=(1, 3))


SOBEL_X = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], float)
SOBEL_Y = SOBEL_X.T.copy()


def gaussian_kernel(sigma):
    r = int(np.ceil(3 * sigma))
    t = np.arange(-r, r + 1)
    g = np.exp(-t ** 2 / (2 * sigma ** 2))
    g /= g.sum()
    return np.outer(g, g)


# --------------------------------------------------------------- 1D signal
def xcorr1d(x, k):
    n = len(x) - len(k) + 1
    return np.array([np.dot(k, x[i:i + len(k)]) for i in range(n)])


def fig_signal1d():
    rng = np.random.default_rng(3)
    n = np.arange(60)
    clean = np.where(n < 30, 50.0, 190.0)
    x = clean + rng.normal(0, 14, size=n.size)
    box = np.ones(5) / 5
    diff = np.array([-1.0, 0.0, 1.0]) / 2
    xs = xcorr1d(x, box)          # output index i is centred at n = i + 2
    ns = n[2:-2]
    d_raw = xcorr1d(x, diff)      # centred at n = i + 1
    d_smooth = xcorr1d(xs, diff)  # centred at n = i + 3
    fig, axs = plt.subplots(3, 1, figsize=(lm.WIDTHS["text"], 3.35), sharex=True,
                            gridspec_kw=dict(hspace=0.35))
    ax = axs[0]
    ax.plot(n, x, "o", ms=2.6, color=lm.GRAY, zorder=3)
    ax.plot(n, x, color=lm.GRAY, lw=0.6, alpha=0.6)
    i0 = 12
    ax.add_patch(Rectangle((i0 - 0.5, 0), 5, 240, color=lm.GOLD, alpha=0.18, lw=0))
    ax.text(i0 + 2, 228, "window of 5", ha="center", va="top", fontsize=7.5,
            color=lm.GOLD)
    ax.set_ylim(0, 240); ax.set_ylabel("brightness")
    ax.set_title("(a) a noisy row of pixels crossing an edge, $x[n]$", loc="left",
                 fontsize=8.5)
    ax = axs[1]
    ax.plot(n, x, "o", ms=2.0, color=lm.GRAY, alpha=0.35)
    ax.plot(ns, xs, color=lm.ACCENT, lw=1.8)
    ax.set_ylim(0, 240); ax.set_ylabel("brightness")
    ax.set_title(r"(b) smoothed with $\mathbf{k}=(\frac{1}{5},\frac{1}{5},\frac{1}{5},\frac{1}{5},\frac{1}{5})$",
                 loc="left", fontsize=8.5)
    ax = axs[2]
    ax.axhline(0, color="#BBBBBB", lw=0.6)
    ax.plot(n[1:-1], d_raw, color=lm.GRAY, lw=0.9, alpha=0.8)
    ax.plot(n[3:-3], d_smooth, color=lm.CORAL, lw=1.8)
    ax.set_ylabel("change")
    ax.set_xlabel("pixel position $n$")
    ax.set_title(r"(c) differenced with $\mathbf{k}=(-\frac{1}{2},0,\frac{1}{2})$", loc="left",
                 fontsize=8.5)
    ax.text(6, 38, "raw signal: jagged", color=lm.GRAY, fontsize=7.5)
    lm.annotate(ax, "smoothed first:\none clean peak at the edge", (30.5, d_smooth.max() * 0.93),
                (37, 70), color=lm.CORAL)
    ax.set_ylim(-45, 100)
    for a in axs:
        a.set_xlim(-1, 60)
    lm.save(fig, __file__, "ch01_signal1d")


# --------------------------------------------------------------- gallery
def draw_kernel(ax, K, text=None):
    """Tiny inset showing kernel values."""
    ins = ax.inset_axes([0.02, 0.66, 0.32, 0.32])
    m = np.abs(K).max()
    if text is None:
        ins.imshow(K, cmap=DIV, vmin=-1.6 * m, vmax=1.6 * m, interpolation="nearest")
        for (a, b), v in np.ndenumerate(K):
            s = f"{v:g}"
            ins.text(b, a, s, ha="center", va="center", fontsize=6.0, color=lm.INK)
    else:
        ins.imshow(np.ones((1, 1)), cmap=DIV, vmin=-1, vmax=4)
        ins.text(0.5, 0.5, text, transform=ins.transAxes, ha="center",
                 va="center", fontsize=6.0, color=lm.INK)
    ins.set_xticks([]); ins.set_yticks([])
    for sp in ins.spines.values():
        sp.set_visible(True); sp.set_color("#666666"); sp.set_linewidth(0.5)


def fig_gallery():
    X = grey_photo(step=2)          # 300 x 256, values in [0, 1]
    crop = lambda Y, r: Y[r:Y.shape[0] - r, r:Y.shape[1] - r] if r else Y
    G = gaussian_kernel(2.0)        # 13 x 13
    box = np.ones((5, 5)) / 25
    sharpen = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], float)
    gx, gy = xcorr2d(X, SOBEL_X), xcorr2d(X, SOBEL_Y)
    mag = np.hypot(gx, gy)
    R = 6  # common crop so all panels have the same size
    panels = [
        ("(a) original", crop(X, R), "gray", (0, 1), None, None),
        ("(b) box blur, $5\\times5$", crop(xcorr2d(X, box), R - 2), "gray", (0, 1), box * 25, "all $\\frac{1}{25}$"),
        ("(c) Gaussian blur, $\\sigma=2$", xcorr2d(X, G), "gray", (0, 1), G, "$13\\times13$\nbell"),
        ("(d) sharpen", crop(xcorr2d(X, sharpen), R - 1), "gray", (0, 1), sharpen, None),
        ("(e) Sobel $x$ ($G_x$)", crop(gx, R - 1), DIV, (-0.9, 0.9), SOBEL_X, None),
        ("(f) Sobel $y$ ($G_y$)", crop(gy, R - 1), DIV, (-0.9, 0.9), SOBEL_Y, None),
        ("(g) edge strength", crop(mag, R - 1),
         LinearSegmentedColormap.from_list("e", ["#FFFFFF", "#1B1B1B"]), (0, 1.6), None, None),
        ("(h) Laplacian", None, DIV, (-0.35, 0.35),
         np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], float), None),
    ]
    lap = crop(xcorr2d(X, panels[7][4]), R - 1)
    panels[7] = panels[7][:1] + (lap,) + panels[7][2:]
    fig, axs = plt.subplots(2, 4, figsize=(lm.WIDTHS["wide"], 4.25),
                            gridspec_kw=dict(wspace=0.04, hspace=0.16))
    for ax, (title, Y, cm, (lo, hi), K, ktext) in zip(axs.ravel(), panels):
        assert Y.shape == crop(X, R).shape, (title, Y.shape)
        ax.imshow(Y, cmap=cm, vmin=lo, vmax=hi, interpolation="bilinear")
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_title(title, fontsize=7.5, pad=2.5)
        if K is not None:
            draw_kernel(ax, K, ktext)
    lm.save(fig, __file__, "ch01_gallery")


# --------------------------------------------------------------- gradients
def fig_gradient():
    # (a) synthetic soft blob: gradient arrows
    S = 40
    yy, xx = np.mgrid[0:S, 0:S].astype(float)
    r = np.hypot((xx - 19.5) / 1.25, (yy - 19.5) / 0.9)
    blob = 1 / (1 + np.exp((r - 11) / 1.2))
    gx, gy = xcorr2d(blob, SOBEL_X), xcorr2d(blob, SOBEL_Y)
    mag = np.hypot(gx, gy)

    X = grey_photo(step=2)
    Px, Py = xcorr2d(X, SOBEL_X), xcorr2d(X, SOBEL_Y)
    Pm = np.hypot(Px, Py)
    ang = np.arctan2(Py, Px)              # angle in image coords (y down)
    hue = (ang + np.pi) / (2 * np.pi)
    strength = np.clip((Pm - 0.08) / 0.6, 0, 1) ** 0.9
    rgb = hsv_to_rgb(np.dstack([hue, np.full_like(hue, 0.85), np.full_like(hue, 0.85)]))
    img = 1 - strength[..., None] * (1 - rgb)   # fade to white where weak

    fig = plt.figure(figsize=(lm.WIDTHS["text"], 2.55))
    axA = fig.add_axes([0.0, 0.02, 0.44, 0.86])
    axA.imshow(blob[1:-1, 1:-1], cmap=LinearSegmentedColormap.from_list(
        "b", ["#2B2B2B", "#F4E7D8"]), vmin=0, vmax=1, interpolation="bilinear")
    sel = (mag > 0.35 * mag.max())
    ys, xs = np.nonzero(sel)
    keep = ((ys % 4 == 1) & (xs % 4 == 1))
    ys, xs = ys[keep], xs[keep]
    U, V = gx[ys, xs], gy[ys, xs]
    hues = (np.arctan2(V, U) + np.pi) / (2 * np.pi)
    cols = hsv_to_rgb(np.column_stack([hues, np.full_like(hues, 0.9), np.full_like(hues, 0.8)]))
    axA.quiver(xs, ys, U, V, color=cols, angles="xy",
               scale_units="xy", scale=0.33, width=0.011, headwidth=3.5, headlength=3.5,
               headaxislength=3.2)
    axA.set_xticks([]); axA.set_yticks([])
    axA.set_title("(a) gradient arrows $(G_x, G_y)$", fontsize=8, pad=3)
    for sp in axA.spines.values():
        sp.set_visible(False)

    axB = fig.add_axes([0.48, 0.02, 0.44, 0.86])
    r0, r1, c0, c1 = 55, 200, 40, 215
    axB.imshow(img[r0:r1, c0:c1], interpolation="bilinear")
    axB.set_xticks([]); axB.set_yticks([])
    axB.set_title("(b) edges coloured by direction", fontsize=8, pad=3)
    for sp in axB.spines.values():
        sp.set_visible(False)
    # colour wheel legend (directions in image coordinates, y down)
    axW = fig.add_axes([0.905, 0.55, 0.11, 0.11 * 4.6 / 2.55], projection="polar")
    th = np.linspace(-np.pi, np.pi, 256)
    rr = np.linspace(0.55, 1, 2)
    T, Rr = np.meshgrid(th, rr)
    axW.pcolormesh(-T, Rr, (T + np.pi) / (2 * np.pi), cmap="hsv", shading="auto",
                   vmin=0, vmax=1, alpha=0.85)
    axW.set_ylim(0, 1); axW.set_xticks([]); axW.set_yticks([])
    axW.spines["polar"].set_visible(False)
    fig.text(0.96, 0.53, "gradient\ndirection", ha="center", va="top", fontsize=7,
             color=lm.GRAY)
    lm.save(fig, __file__, "ch01_gradient")


# --------------------------------------------------------------- flip
def fig_flip():
    K = np.arange(1, 10, dtype=float).reshape(3, 3)
    X = np.zeros((7, 7)); X[3, 3] = 1.0
    Xp = np.pad(X, 1)                       # so outputs stay 7 x 7
    C = xcorr2d(Xp, K)
    V = conv2d_true(Xp, K)
    assert np.allclose(C[2:5, 2:5], K[::-1, ::-1]) and np.allclose(V[2:5, 2:5], K)
    seq = LinearSegmentedColormap.from_list("s", ["#FFFFFF", lm.ACCENT])
    fig, axs = plt.subplots(1, 4, figsize=(lm.WIDTHS["text"], 1.6),
                            gridspec_kw=dict(width_ratios=[4, 7, 7, 7], wspace=0.25))
    data = [(K, "kernel $\\mathbf{K}$"), (X, "input: one bright pixel"),
            (C, "cross-correlation"), (V, "true convolution")]
    for ax, (M, t) in zip(axs, data):
        ax.imshow(M, cmap=seq, vmin=0, vmax=12, interpolation="nearest")
        for (a, b), v in np.ndenumerate(M):
            if v:
                ax.text(b, a, f"{v:g}", ha="center", va="center", fontsize=6.5,
                        color="white" if v > 6 else lm.INK)
        ax.set_xticks(np.arange(-0.5, M.shape[1], 1), minor=True)
        ax.set_yticks(np.arange(-0.5, M.shape[0], 1), minor=True)
        ax.grid(which="minor", color="#DDDDDD", lw=0.4)
        ax.tick_params(which="both", length=0)
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(True); sp.set_color("#AAAAAA"); sp.set_linewidth(0.5)
        ax.set_title(t, fontsize=7.5, pad=3)
    lm.save(fig, __file__, "ch01_flip")


# --------------------------------------------------------------- dice
def fig_dice():
    die = np.ones(6) / 6
    pmfs = {1: die}
    p = die
    for k in range(2, 5):
        p = np.convolve(p, die)
        pmfs[k] = p
    assert np.isclose(pmfs[2][5], 6 / 36)
    fig, axs = plt.subplots(1, 3, figsize=(lm.WIDTHS["text"], 1.75),
                            gridspec_kw=dict(wspace=0.35, width_ratios=[1, 1.5, 2.2]))
    titles = ["(a) one die", "(b) two dice: $p * p$", "(c) four dice: $p*p*p*p$"]
    for ax, k, t in zip(axs, [1, 2, 4], titles):
        v = pmfs[k]
        s = np.arange(k, 6 * k + 1)
        ax.bar(s, v, width=0.72, color=lm.ACCENT, alpha=0.85, lw=0)
        ax.set_title(t, fontsize=8, pad=3)
        ax.set_xlabel("total", fontsize=7.5)
        ax.set_ylim(0, 0.19)
        ax.set_yticks([0, 0.1]) if k == 1 else ax.set_yticks([])
        if k == 4:
            mu, var = 14, 4 * 35 / 12
            t_ = np.linspace(3.5, 24.5, 300)
            ax.plot(t_, np.exp(-(t_ - mu) ** 2 / (2 * var)) / np.sqrt(2 * np.pi * var),
                    color=lm.CORAL, lw=1.2)
            ax.text(3.6, 0.135, "Gaussian with\nsame mean\nand variance", fontsize=6.5,
                    color=lm.CORAL, va="center", ha="left")
            ax.set_xticks([4, 9, 14, 19, 24])
        elif k == 2:
            ax.set_xticks([2, 7, 12])
        else:
            ax.set_xticks([1, 6])
    axs[0].set_ylabel("probability", fontsize=7.5)
    lm.save(fig, __file__, "ch01_dice")


if __name__ == "__main__":
    fig_signal1d()
    fig_gallery()
    fig_gradient()
    fig_flip()
    fig_dice()
