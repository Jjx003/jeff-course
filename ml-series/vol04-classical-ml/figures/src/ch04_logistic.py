"""Chapter 4: logistic regression.
(1) ch04_lr_geometry: (a) p(y=1|x) = sigmoid(w.x + b) over the plane for
    w = (1.5, 1), b = -1.5, with w drawn normal to the boundary and the signed
    distance a / ||w|| of a point; (b) slices along w for scaled copies c*w.
(2) ch04_losses: per-example losses as functions of the margin z = (2y-1) a,
    and the size of their gradients with respect to a.
(3) ch04_fit8: gradient descent (eta = 1, mean cross-entropy) on the eight
    points of Chapter 1, Eq. (ch01-eight). MLE (w, b) ~ (1.659, -0.138); the
    true posterior of that world is sigmoid(2x).
(4) ch04_separable: on linearly separable 1D data the weight grows without
    bound under plain gradient descent; an L2 penalty stops it."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib.pyplot as plt
import lmstyle as lm

lm.setup(accent="A93226")


def sigmoid(a):
    return 0.5 * (1 + np.tanh(0.5 * a))   # numerically safe form of 1/(1+e^-a)


# ---------------------------------------------------------------- geometry
def fig_geometry():
    w = np.array([1.5, 1.0]); b = -1.5
    fig, axs = plt.subplots(1, 2, figsize=(lm.WIDTHS["wide"], 2.75),
                            gridspec_kw=dict(wspace=0.3, width_ratios=[1.0, 1.05]))
    ax = axs[0]
    g = np.linspace(-2.5, 3.5, 400)
    G1, G2 = np.meshgrid(g, g)
    A = w[0] * G1 + w[1] * G2 + b
    P = sigmoid(A)
    ax.contourf(G1, G2, P, levels=np.linspace(0, 1, 21), cmap=lm.cmap("diverging"), alpha=0.35)
    cs = ax.contour(G1, G2, P, levels=[0.1, 0.25, 0.75, 0.9], colors="#777777", linewidths=0.6,
                    linestyles="dashed")
    for pv in (0.1, 0.25, 0.5, 0.75, 0.9):
        x1 = (np.log(pv / (1 - pv)) - b - w[1] * 3.15) / w[0]
        ax.text(x1, 3.15, f"{pv:g}", fontsize=6.5, ha="center", va="center", color="#444444",
                bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.85))
    ax.contour(G1, G2, P, levels=[0.5], colors=lm.INK, linewidths=1.6)
    # foot of the perpendicular from the origin to the boundary
    foot = -b * w / (w @ w)
    ax.annotate("", xy=foot + 0.75 * w / np.linalg.norm(w) * 1.6, xytext=foot,
                arrowprops=dict(arrowstyle="-|>", color=lm.ACCENT, lw=1.6))
    ax.text(*(foot + np.array([1.05, 0.95])), "$\\mathbf{w}$", color=lm.ACCENT, fontsize=10)
    ax.plot([0, foot[0]], [0, foot[1]], color=lm.INK, lw=0.8, ls=":")
    ax.scatter([0], [0], s=10, color=lm.INK, zorder=5)
    ax.text(-0.12, -0.32, "origin", fontsize=7, ha="right", color="#555555")
    lm.annotate(ax, "distance\n$|b| / \\|\\mathbf{w}\\|$", (0.4, 0.27), (-2.35, 1.2), color="#444444")
    # a point and its signed distance
    xq = np.array([0.3, 2.55])
    aq = w @ xq + b
    proj = xq - aq * w / (w @ w)
    ax.plot([xq[0], proj[0]], [xq[1], proj[1]], color=lm.CORAL, lw=1.1)
    ax.scatter(*xq, s=18, color=lm.CORAL, zorder=6, edgecolor="white", lw=0.5)
    ax.text(xq[0] - 0.42, xq[1] - 0.05, "$\\mathbf{x}$", color=lm.CORAL, fontsize=9)
    print("signed distance of x:", aq / np.linalg.norm(w), " p =", sigmoid(aq))
    ang = np.degrees(np.arctan2(-w[0], w[1]))          # direction of the boundary line
    lp = np.array([1.75, 1.5 - 1.5 * 1.75]) + 0.24 * w / np.linalg.norm(w)
    ax.text(*lp, "boundary $\\mathbf{w}\\cdot\\mathbf{x} + b = 0$", fontsize=7.5, color=lm.INK,
            rotation=ang, rotation_mode="anchor", ha="center", va="center")
    ax.set_xlim(-2.5, 3.5); ax.set_ylim(-2.5, 3.5); ax.set_aspect("equal")
    ax.set_xlabel("$x_1$"); ax.set_ylabel("$x_2$", labelpad=1)
    ax.set_title("(a) $p(y{=}1 \\mid \\mathbf{x})$ over the plane", fontsize=8.5, loc="left")

    ax = axs[1]
    s = np.linspace(-3, 3, 400)     # signed distance from the boundary
    nw = np.linalg.norm(w)
    for c, col, lab in ((0.4, lm.GOLD, "0.4"), (1.0, lm.ACCENT, "1"), (3.0, lm.PURPLE, "3")):
        ax.plot(s, sigmoid(c * nw * s), color=col, lw=1.8)
    ax.text(2.95, 0.7, "$0.4\\,\\mathbf{w}$", color=lm.WARN, fontsize=8, ha="right")
    ax.text(1.3, 0.8, "$\\mathbf{w}$", color=lm.ACCENT, fontsize=8, ha="left")
    ax.text(0.2, 0.97, "$3\\,\\mathbf{w}$", color=lm.PURPLE, fontsize=8, ha="left")
    ax.axvline(0, color=lm.GRAY, lw=0.7, ls=":")
    ax.axhline(0.5, color=lm.GRAY, lw=0.7, ls=":")
    ax.set_xlim(-3, 3); ax.set_ylim(-0.02, 1.05)
    ax.set_xlabel("signed distance from the boundary")
    ax.set_ylabel("$p(y{=}1 \\mid \\mathbf{x})$")
    ax.set_title("(b) longer $\\mathbf{w}$, steeper step", fontsize=8.5, loc="left")
    lm.save(fig, __file__, "ch04_lr_geometry")


# ---------------------------------------------------------------- losses
def fig_losses():
    z = np.linspace(-4, 4, 800)
    ce = np.logaddexp(0, -z)
    sq = (1 - sigmoid(z)) ** 2
    zo = (z <= 0).astype(float)
    hinge = np.maximum(0, 1 - z)
    fig, axs = plt.subplots(1, 2, figsize=(lm.WIDTHS["wide"], 2.35), gridspec_kw=dict(wspace=0.28))
    ax = axs[0]
    ax.plot(z, hinge, color=lm.GRAY, lw=1.0, ls="--")
    ax.plot(z[z <= 0], zo[z <= 0], color=lm.INK, lw=1.4)
    ax.plot(z[z > 0], zo[z > 0], color=lm.INK, lw=1.4)
    ax.plot(z, sq, color=lm.GOLD, lw=1.8)
    ax.plot(z, ce, color=lm.ACCENT, lw=2.0)
    ax.text(-2.95, 3.75, "cross-entropy", color=lm.ACCENT, fontsize=8)
    ax.text(-0.75, 2.9, "hinge (Chapter 5)", color="#777777", fontsize=7.5)
    ax.text(-3.9, 1.12, "0\u20131", color=lm.INK, fontsize=8)
    ax.text(-3.9, 0.22, "squared error", color=lm.WARN, fontsize=8)
    ax.set_xlim(-4, 4); ax.set_ylim(0, 4.2)
    ax.set_xlabel("margin $z$ ($z > 0$: right side, $z < 0$: wrong side)")
    ax.set_ylabel("loss on one example")
    ax.set_title("(a) the losses", fontsize=8.5, loc="left")

    ax = axs[1]
    gce = sigmoid(-z)
    gsq = 2 * sigmoid(z) * (1 - sigmoid(z)) ** 2
    ax.plot(z, gce, color=lm.ACCENT, lw=2.0)
    ax.plot(z, gsq, color=lm.GOLD, lw=1.8)
    ax.text(-1.9, 0.97, "cross-entropy", color=lm.ACCENT, fontsize=8)
    ax.text(1.35, 0.3, "squared error", color=lm.WARN, fontsize=8)
    ax.annotate("confidently wrong,\nyet squared error\nbarely pushes", xy=(-3.4, 0.045), xytext=(-3.85, 0.37),
                color="#555555", fontsize=7.5, va="bottom",
                arrowprops=dict(arrowstyle="-|>", color="#555555", lw=0.8, shrinkA=2, shrinkB=3))
    ax.set_xlim(-4, 4); ax.set_ylim(0, 1.05)
    ax.set_xlabel("margin $z$")
    ax.set_ylabel("$|\\partial \\ell / \\partial a|$")
    ax.set_title("(b) how hard each one pushes", fontsize=8.5, loc="left")
    lm.save(fig, __file__, "ch04_losses")


# ---------------------------------------------------------------- the eight points
X8 = np.array([-1.8, -1.1, -0.2, 0.4, -0.6, 0.7, 1.3, 2.0])
Y8 = np.array([0, 0, 0, 0, 1, 1, 1, 1.0])


def loss8(w, b):
    a = w * X8[:, None, None] + b if np.ndim(w) == 2 else w * X8 + b
    return np.mean(np.logaddexp(0, a) - Y8.reshape((-1,) + (1,) * (np.ndim(a) - 1)) * a, axis=0)


def grad8(w, b):
    p = sigmoid(w * X8 + b)
    return np.mean((p - Y8) * X8), np.mean(p - Y8)


def fig_fit8():
    path = [(0.0, 0.0)]
    w, b = 0.0, 0.0
    for t in range(200):
        gw, gb = grad8(w, b)
        w, b = w - gw, b - gb
        path.append((w, b))
    path = np.array(path)
    print("after 1 step:", path[1], " after 200:", path[-1], " loss:", loss8(*path[-1]))
    fig, axs = plt.subplots(1, 2, figsize=(lm.WIDTHS["wide"], 2.4), gridspec_kw=dict(wspace=0.28))
    ax = axs[0]
    x = np.linspace(-3, 3, 400)
    ax.plot(x, sigmoid(2 * x), color=lm.INK, lw=1.1, ls="--")
    shades = [(1, "#E8B4A8"), (3, "#D98572"), (10, "#C25A47"), (200, lm.ACCENT)]
    for t, col in shades:
        ax.plot(x, sigmoid(path[t, 0] * x + path[t, 1]), color=col, lw=1.4 if t < 200 else 2.0)
    ax.text(-2.95, 0.30, "step 1", color="#D49686", fontsize=7)
    ax.text(-2.95, 0.125, "step 3", color="#C9735F", fontsize=7)
    lm.annotate(ax, "fitted:\n$w{=}1.66$, $b{=}{-}0.14$", (1.2, 0.86), (0.75, 0.28), color=lm.ACCENT)
    lm.annotate(ax, "truth $\\sigma(2x)$", (0.5, 0.73), (-2.4, 0.83), color=lm.INK)
    ax.scatter(X8[Y8 == 0], np.zeros(4), s=20, color=lm.BLUE, zorder=5, clip_on=False)
    ax.scatter(X8[Y8 == 1], np.ones(4), s=20, color=lm.CORAL, zorder=5, clip_on=False)
    ax.set_xlim(-3, 3); ax.set_ylim(-0.04, 1.06)
    ax.set_yticks([0, 0.5, 1])
    ax.set_xlabel("$x$"); ax.set_ylabel("$\\hat p = \\sigma(wx + b)$")
    ax.set_title("(a) the fitted probability, step by step", fontsize=8.5, loc="left")

    ax = axs[1]
    W, B = np.meshgrid(np.linspace(-0.5, 3.5, 300), np.linspace(-1.5, 1.5, 300))
    Lg = loss8(W, B)
    ax.contourf(W, B, Lg, levels=np.linspace(0.44, 1.0, 15), cmap=lm.cmap(), alpha=0.8, extend="max")
    ax.contour(W, B, Lg, levels=np.linspace(0.44, 1.0, 15)[1::2], colors="white", linewidths=0.4)
    ax.plot(path[:40, 0], path[:40, 1], color=lm.INK, lw=0.9, marker="o", ms=2.2, mfc=lm.INK)
    ax.plot(*path[-1], marker="*", ms=10, color=lm.GOLD, mec=lm.INK, mew=0.5, zorder=6)
    ax.plot(2, 0, marker="P", ms=7, color="white", mec=lm.INK, mew=0.7, zorder=6)
    ax.text(0.05, 0.12, "start", fontsize=7.5)
    lm.annotate(ax, "minimum of $\\mathcal{L}$", tuple(path[-1]), (1.85, -1.15), color=lm.INK)
    lm.annotate(ax, "truth (2, 0)", (2.02, 0.03), (2.45, 0.85), color=lm.INK)
    ax.set_xlabel("$w$"); ax.set_ylabel("$b$", labelpad=1)
    ax.set_title("(b) descending the cross-entropy bowl", fontsize=8.5, loc="left")
    lm.save(fig, __file__, "ch04_fit8")


# ---------------------------------------------------------------- separable data
def fig_separable():
    x = np.array([-2.0, -1.3, -0.7, -0.2, 0.3, 0.9, 1.4, 2.1])
    y = np.array([0, 0, 0, 0, 1, 1, 1, 1.0])
    T = 100000
    snaps = {10, 100, 1000, 100000}
    hist = {}
    fig, axs = plt.subplots(1, 2, figsize=(lm.WIDTHS["text"], 2.15), gridspec_kw=dict(wspace=0.38))
    for lam, key in ((0.0, "plain"), (0.01, "l2")):
        w, b = 0.0, 0.0
        ws = []
        curves = {}
        for t in range(1, T + 1):
            p = sigmoid(w * x + b)
            gw = np.mean((p - y) * x) + lam * w
            gb = np.mean(p - y)
            w -= gw; b -= gb
            ws.append(w)
            if t in snaps:
                curves[t] = (w, b)
        hist[key] = (np.array(ws), curves)
        print(key, "final w, b:", w, b)
    ax = axs[0]
    xx = np.linspace(-2.6, 2.6, 600)
    cols = {10: "#E8B4A8", 100: "#D98572", 1000: "#C25A47", 100000: lm.ACCENT}
    for t, (w, b) in hist["plain"][1].items():
        ax.plot(xx, sigmoid(w * xx + b), color=cols[t], lw=1.5)
    ax.text(-2.5, 0.73, "$t = 10$", color="#D49686", fontsize=7.5)
    ax.text(-0.78, 0.92, "$t = 10^5$", color=lm.ACCENT, fontsize=7.5, ha="right")
    ax.scatter(x[y == 0], np.zeros(4), s=20, color=lm.BLUE, zorder=5, clip_on=False)
    ax.scatter(x[y == 1], np.ones(4), s=20, color=lm.CORAL, zorder=5, clip_on=False)
    ax.set_xlim(-2.6, 2.6); ax.set_ylim(-0.04, 1.06); ax.set_yticks([0, 0.5, 1]); ax.set_xticks([-2, 0, 2])
    ax.set_xlabel("$x$"); ax.set_ylabel("$\\hat p$")
    ax.set_title("(a) the curve becomes a cliff", fontsize=8.5, loc="left")
    ax = axs[1]
    t = np.arange(1, T + 1)
    ax.plot(t, hist["plain"][0], color=lm.ACCENT, lw=1.8)
    ax.plot(t, hist["l2"][0], color=lm.GREEN, lw=1.8)
    ax.set_xscale("log")
    ax.text(2.5e3, hist["plain"][0][2499] + 1.5, "no penalty:\nkeeps growing", color=lm.ACCENT, fontsize=7.5,
            ha="right")
    ax.text(1.5e4, hist["l2"][0][-1] + 1.5, "L2 penalty", color=lm.GREEN, fontsize=7.5, ha="center")
    ax.set_xticks([1, 1e1, 1e2, 1e3, 1e4, 1e5]); ax.set_xlim(1, T); ax.set_ylim(0, hist["plain"][0][-1] * 1.08)
    ax.set_xlabel("gradient-descent step $t$")
    ax.set_ylabel("weight $w$")
    ax.set_title("(b) the weight never settles", fontsize=8.5, loc="left")
    lm.save(fig, __file__, "ch04_separable")


if __name__ == "__main__":
    fig_geometry()
    fig_losses()
    fig_fit8()
    fig_separable()
