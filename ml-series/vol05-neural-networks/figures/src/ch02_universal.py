"""Chapter 2: universal approximation, built from bumps.
 - ch02_bumps:       (a) steep sigmoids approach a step; (b) two steps make a
                     bump; (c,d) sums of bumps approximate a target curve.
 - ch02_relu_approx: (a) a hat from three ReLUs; (b) piecewise-linear ReLU
                     approximation; (c) max error vs number of hidden units for
                     both constructions (log-log).
 - ch02_towers:      2-D: ridge, cross, tower (needs a second layer), and a
                     surface built from towers.
Every curve is the exact output of the network described."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import lmstyle as lm
import matplotlib.pyplot as plt

lm.setup(accent="283593")


def sig(z):
    return 0.5 * (1 + np.tanh(0.5 * z))          # numerically safe logistic


def target(x):
    return 0.45 + 0.25 * np.sin(2 * np.pi * x) + 0.18 * np.sin(5 * np.pi * x) * x


def relu(z):
    return np.maximum(z, 0)


def bump_net(x, N, w):
    """One hidden layer, 2N sigmoid units: sum_k f(c_k)[sig(w(x-e_k)) - sig(w(x-e_{k+1}))]."""
    e = np.linspace(0, 1, N + 1)
    c = 0.5 * (e[:-1] + e[1:])
    h = target(c)
    e = e.copy(); e[0], e[-1] = -1.0, 2.0     # push the outermost steps off the interval
    out = np.zeros_like(x)
    for k in range(N):
        out += h[k] * (sig(w * (x - e[k])) - sig(w * (x - e[k + 1])))
    return out


def relu_net(x, N):
    """One hidden layer, N ReLU units: the piecewise-linear interpolant of target at N+1 knots."""
    k = np.linspace(0, 1, N + 1)
    fk = target(k)
    slopes = np.diff(fk) / np.diff(k)
    c = np.concatenate([[slopes[0]], np.diff(slopes)])   # output weights
    out = np.full_like(x, fk[0])                          # output bias
    for j in range(N):
        out += c[j] * relu(x - k[j])
    return out


def fig_bumps():
    x = np.linspace(0, 1, 2000)
    fig, axes = plt.subplots(1, 4, figsize=(lm.WIDTHS["wide"], 1.85))
    # (a) steepening
    ax = axes[0]
    for w, a in zip([5, 15, 50, 400], [0.3, 0.5, 0.75, 1.0]):
        ax.plot(x, sig(w * (x - 0.5)), color=lm.ACCENT, alpha=a, lw=1.4)
    ax.text(0.03, 0.62, "$w=5$", fontsize=7.5, color=lm.ACCENT, alpha=0.6)
    lm.annotate(ax, "$w=400$", xy=(0.505, 0.9), xytext=(0.6, 0.45), color=lm.ACCENT)
    ax.set_title(r"(a) $\mathrm{sigmoid}(w(x-0.5))$", fontsize=8)
    ax.set_ylim(-0.08, 1.12)
    # (b) bump
    ax = axes[1]
    w = 60
    s1, s2 = sig(w * (x - 0.35)), sig(w * (x - 0.65))
    ax.plot(x, s1, color=lm.GREEN, lw=1.0, ls="--")
    ax.plot(x, -s2, color=lm.PURPLE, lw=1.0, ls="--")
    ax.plot(x, s1 - s2, color=lm.ACCENT, lw=1.9)
    ax.axhline(0, color="#CCCCCC", lw=0.6, zorder=0)
    ax.text(0.02, 0.35, "step up\nat 0.35", fontsize=7, color=lm.GREEN, ha="left")
    ax.text(0.02, -0.75, "step down\nat 0.65", fontsize=7, color=lm.PURPLE, ha="left")
    ax.text(0.5, 1.07, "bump", fontsize=8, color=lm.ACCENT, ha="center")
    ax.set_ylim(-1.15, 1.3)
    ax.set_title("(b) two units make a bump", fontsize=8)
    # (c,d) staircases
    for ax, N in zip(axes[2:], [6, 24]):
        ax.plot(x, target(x), color=lm.GRAY, lw=2.6, alpha=0.45)
        ax.plot(x, bump_net(x, N, w=40 * N), color=lm.CORAL, lw=1.2)
        ax.set_title(f"({'c' if N == 6 else 'd'}) {N} bumps = {2*N} units", fontsize=8)
        ax.set_ylim(-0.05, 0.95)
    axes[2].text(0.62, 0.78, "target", fontsize=7.5, color=lm.GRAY)
    for ax in axes:
        ax.set_xticks([0, 1]); ax.set_xlim(0, 1)
        ax.set_xlabel("$x$", labelpad=0)
    fig.tight_layout(w_pad=0.9)
    lm.save(fig, __file__, "ch02_bumps")


def fig_relu_approx():
    x = np.linspace(0, 1, 4001)
    fig, axes = plt.subplots(1, 3, figsize=(lm.WIDTHS["wide"], 2.0),
                             gridspec_kw=dict(width_ratios=[1, 1, 1.05]))
    # (a) hat from 3 ReLUs, knots 0.25, 0.5, 0.75, height 1
    ax = axes[0]
    a, b, c = 0.25, 0.5, 0.75
    r1, r2, r3 = relu(x - a) / 0.25, -2 * relu(x - b) / 0.25, relu(x - c) / 0.25
    ax.plot(x, r1, color=lm.GREEN, ls="--", lw=1.0)
    ax.plot(x, r2, color=lm.PURPLE, ls="--", lw=1.0)
    ax.plot(x, r3, color=lm.GOLD, ls="--", lw=1.0)
    ax.plot(x, r1 + r2 + r3, color=lm.ACCENT, lw=2.0)
    ax.axhline(0, color="#CCCCCC", lw=0.6, zorder=0)
    ax.set_ylim(-2.2, 2.2)
    ax.text(0.02, 1.75, "$4\\,\\mathrm{ReLU}(x-\\frac{1}{4})$", fontsize=7, color=lm.GREEN, ha="left")
    ax.text(0.02, -1.95, "$-8\\,\\mathrm{ReLU}(x-\\frac{1}{2})$", fontsize=7, color=lm.PURPLE, ha="left")
    ax.text(1.0, -0.75, "$4\\,\\mathrm{ReLU}(x-\\frac{3}{4})$", fontsize=7, color=lm.GOLD, ha="right")
    ax.text(0.5, 1.22, "hat", fontsize=8, color=lm.ACCENT, ha="center")
    ax.set_title("(a) three ReLUs make a hat", fontsize=8)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1]); ax.set_xticklabels(["0", "", "", "", "1"])
    # (b) piecewise linear interpolation
    ax = axes[1]
    ax.plot(x, target(x), color=lm.GRAY, lw=2.6, alpha=0.45)
    for N, col, ls in [(4, lm.GOLD, "-"), (12, lm.ACCENT, "-")]:
        k = np.linspace(0, 1, N + 1)
        ax.plot(x, relu_net(x, N), color=col, lw=1.2, ls=ls)
        ax.plot(k, target(k), "o", ms=2.6, color=col)
    ax.text(0.03, 0.03, "4 units", color=lm.GOLD, fontsize=7.5)
    ax.text(0.62, 0.80, "12 units", color=lm.ACCENT, fontsize=7.5)
    ax.set_ylim(-0.05, 0.95); ax.set_xticks([0, 1])
    ax.set_title("(b) ReLU network = connect the dots", fontsize=8)
    # (c) error vs units
    ax = axes[2]
    xs = np.linspace(0, 1, 20001)
    units = np.array([4, 8, 16, 32, 64, 128, 256])
    e_bump = [np.max(np.abs(bump_net(xs, n // 2, w=400 * n) - target(xs))) for n in units]
    e_relu = [np.max(np.abs(relu_net(xs, n) - target(xs))) for n in units]
    print("units", units)
    print("bump max err", np.round(e_bump, 4))
    print("relu max err", np.round(e_relu, 5))
    ax.loglog(units, e_bump, "o-", color=lm.CORAL, ms=3, lw=1.3)
    ax.loglog(units, e_relu, "o-", color=lm.ACCENT, ms=3, lw=1.3)
    ax.text(30, e_bump[3] * 1.5, "sigmoid bumps\n(error $\\propto 1/n$)", fontsize=7, color=lm.CORAL)
    ax.text(5, e_relu[4] * 0.6, "ReLU dots\n(error $\\propto 1/n^2$)", fontsize=7, color=lm.ACCENT)
    ax.set_xlabel("hidden units $n$", labelpad=0)
    ax.set_ylabel("max error", labelpad=1)
    ax.set_title("(c) how fast the error shrinks", fontsize=8)
    for ax in axes[:2]:
        ax.set_xlim(0, 1); ax.set_xlabel("$x$", labelpad=0)
    fig.tight_layout(w_pad=0.8)
    lm.save(fig, __file__, "ch02_relu_approx")


def fig_towers():
    n = 240                      # cell-centred grid: no sample sits exactly on a tile edge
    g = (np.arange(n) + 0.5) / n
    X, Y = np.meshgrid(g, g)
    w = 60
    ridge_x = sig(w * (X - 0.4)) - sig(w * (X - 0.6))
    ridge_y = sig(w * (Y - 0.4)) - sig(w * (Y - 0.6))
    cross = ridge_x + ridge_y
    tower = sig(30 * (cross - 1.5))
    # surface from towers: 2nd hidden layer of tower units, heights = f(centres)
    f2 = lambda x, y: 0.15 + 0.85 * np.exp(-((x - 0.55) ** 2 + (y - 0.45) ** 2) / 0.08) \
        + 0.35 * np.exp(-((x - 0.2) ** 2 + (y - 0.8) ** 2) / 0.02)
    M = 8
    e = np.linspace(0, 1, M + 1)
    c = 0.5 * (e[:-1] + e[1:])
    wt = 1500
    e = e.copy(); e[0], e[-1] = -1.0, 2.0
    RX = [sig(wt * (X - e[i])) - sig(wt * (X - e[i + 1])) for i in range(M)]
    RY = [sig(wt * (Y - e[j])) - sig(wt * (Y - e[j + 1])) for j in range(M)]
    surf = np.zeros_like(X)
    for i in range(M):
        for j in range(M):
            surf += f2(c[i], c[j]) * sig(60 * (RX[i] + RY[j] - 1.5))
    panels = [(ridge_x, "(a) 2 units: a ridge", 1.05),
              (cross, "(b) 4 units: a cross", 2.1),
              (tower, "(c) threshold: a tower", 1.05),
              (surf, f"(d) {M*M} towers", 1.05)]
    fig = plt.figure(figsize=(lm.WIDTHS["wide"], 1.95))
    cmap = lm.cmap()
    for i, (Z, title, zmax) in enumerate(panels):
        ax = fig.add_subplot(1, 4, i + 1, projection="3d")
        stride = 2 if i < 3 else 1
        ax.plot_surface(X, Y, Z, cmap=cmap, vmin=-0.3 * zmax, vmax=zmax, rstride=stride, cstride=stride,
                        linewidth=0, antialiased=True, shade=True)
        ax.set_zlim(0, zmax)
        ax.view_init(elev=28, azim=-58)
        ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])
        ax.xaxis.pane.set_alpha(0); ax.yaxis.pane.set_alpha(0); ax.zaxis.pane.set_alpha(0)
        for a in (ax.xaxis, ax.yaxis, ax.zaxis):
            a.line.set_color("#BBBBBB"); a.line.set_linewidth(0.5)
        ax.set_box_aspect((1, 1, 0.6), zoom=1.05)
        ax.set_title(title, fontsize=8, y=0.98)
    fig.subplots_adjust(left=0, right=1, bottom=0, top=0.92, wspace=0.0)
    lm.save(fig, __file__, "ch02_towers")


if __name__ == "__main__":
    fig_bumps()
    fig_relu_approx()
    fig_towers()
