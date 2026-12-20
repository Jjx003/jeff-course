"""Chapter 2: two random variables at once.
Figures: ch02_joint_table (an illustrative joint PMF of 'free'-count and spam,
with marginals in the margins and one conditional slice), ch02_joint_density
(a continuous joint density with its marginals and two conditional slices),
ch02_cov_quadrants (the sign of (x - mean)(y - mean)), ch02_corr_gallery."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import lmstyle as lm

lm.setup(accent="1E8449")
A = lm.ACCENT
rng = np.random.default_rng(7)

J = np.array([[0.52, 0.12, 0.04, 0.02],   # ham  (Y = 0)
              [0.09, 0.08, 0.07, 0.06]])  # spam (Y = 1)


def fig_table():
    fig = plt.figure(figsize=(lm.WIDTHS["wide"], 2.25))
    ax = fig.add_axes([0.02, 0.02, 0.58, 0.86])
    cm = lm.cmap()
    nr, nc = J.shape
    for i in range(nr):
        for j in range(nc):
            v = J[i, j]
            ax.add_patch(Rectangle((j, nr - 1 - i), 1, 1, fc=cm(0.12 + 1.3 * v), ec="white", lw=2))
            ax.text(j + 0.5, nr - 1 - i + 0.5, f"{v:.2f}", ha="center", va="center",
                    fontsize=9, color="white" if v > 0.3 else lm.INK)
    # marginals
    px, py = J.sum(0), J.sum(1)
    for j in range(nc):
        ax.add_patch(Rectangle((j, -1.0), 1, 0.8, fc="#F3F3F3", ec="white", lw=2))
        ax.text(j + 0.5, -0.6, f"{px[j]:.2f}", ha="center", va="center", fontsize=9, color=lm.CORAL)
    for i in range(nr):
        ax.add_patch(Rectangle((nc + 0.2, nr - 1 - i), 0.9, 1, fc="#F3F3F3", ec="white", lw=2))
        ax.text(nc + 0.65, nr - 1 - i + 0.5, f"{py[i]:.2f}", ha="center", va="center", fontsize=9,
                color=lm.BLUE)
    ax.text(nc + 0.65, -0.6, "1.00", ha="center", va="center", fontsize=9, color="#555555")
    for j in range(nc):
        ax.text(j + 0.5, 2.15, ["0", "1", "2", "3"][j], ha="center", va="bottom", fontsize=9)
    ax.text(nc / 2, 2.55, "$x$ = times the word \u2018free\u2019 appears", ha="center", va="bottom", fontsize=8.5)
    ax.text(-0.12, 1.5, "ham ($y=0$)", ha="right", va="center", fontsize=8.5)
    ax.text(-0.12, 0.5, "spam ($y=1$)", ha="right", va="center", fontsize=8.5)
    ax.text(-0.12, -0.6, r"$p(x)$: column sums", ha="right", va="center", fontsize=8, color=lm.CORAL)
    ax.text(nc + 0.65, 2.15, "$p(y)$:\nrow sums", ha="center", va="bottom", fontsize=8, color=lm.BLUE)
    # highlight column x = 3
    ax.add_patch(Rectangle((3.03, 0.03), 0.94, 1.94, fill=False, ec=lm.CORAL, lw=1.6, ls=(0, (3, 1.5))))
    ax.set_xlim(-2.4, nc + 1.2); ax.set_ylim(-1.1, 3.0)
    ax.set_aspect("equal"); ax.axis("off")

    # conditional slice: p(y | x = 3)
    ax2 = fig.add_axes([0.72, 0.2, 0.26, 0.6])
    cond = J[:, 3] / px[3]
    off, w = 0.19, 0.34
    ax2.bar(np.arange(2) - off, J[:, 3], width=w, color=lm.GRAY, alpha=0.55, zorder=2)
    ax2.bar(np.arange(2) + off, cond, width=w, color=lm.CORAL, zorder=3)
    for k in range(2):
        ax2.text(k + off, cond[k] + 0.02, f"{cond[k]:.2f}", fontsize=8.5, color=lm.CORAL,
                 va="bottom", ha="center")
        ax2.text(k - off, J[k, 3] + 0.02, f"{J[k, 3]:.2f}", fontsize=7.5, color="#666666",
                 va="bottom", ha="center")
    ax2.text(-0.55, 0.66, "grey: the column\nas it sits in the\ntable (total 0.08)", fontsize=7,
             color="#666666", va="center", ha="left")
    ax2.annotate("", xy=(1 + off - 0.12, 0.62), xytext=(1 - off, 0.12),
                 arrowprops=dict(arrowstyle="-|>", color=lm.CORAL, lw=0.8,
                                 connectionstyle="arc3,rad=-0.3"))
    ax2.text(0.74, 0.44, r"$\div\,0.08$", fontsize=8, color=lm.CORAL, ha="right")
    ax2.set_xticks([0, 1]); ax2.set_xticklabels(["ham", "spam"])
    ax2.set_ylim(0, 0.95); ax2.set_yticks([0, 0.5])
    ax2.set_xlim(-0.6, 1.6)
    ax2.set_title("$p(y\\mid x=3)$: slice the dashed\ncolumn, divide by its total 0.08",
                  fontsize=8, loc="left")
    lm.save(fig, __file__, "ch02_joint_table")


def banana(x, y):
    return np.exp(-x**2 / 2 - (y - 0.6 * x**2 + 0.6) ** 2 / (2 * 0.35**2))


def fig_joint_density():
    xs = np.linspace(-3, 3, 601); ys = np.linspace(-2, 4.5, 651)
    X, Y = np.meshgrid(xs, ys)
    P = banana(X, Y)
    dx, dy = xs[1] - xs[0], ys[1] - ys[0]
    P /= P.sum() * dx * dy
    px = P.sum(0) * dy
    py = P.sum(1) * dx
    fig = plt.figure(figsize=(lm.WIDTHS["wide"], 2.85))
    gs = fig.add_gridspec(2, 3, width_ratios=[3.2, 0.9, 2.8], height_ratios=[0.85, 3.2],
                          wspace=0.06, hspace=0.06)
    axm = fig.add_subplot(gs[1, 0])
    axt = fig.add_subplot(gs[0, 0], sharex=axm)
    axr = fig.add_subplot(gs[1, 1], sharey=axm)
    axc = fig.add_subplot(gs[:, 2])
    lev = np.linspace(P.max() * 0.03, P.max(), 12)
    axm.contourf(X, Y, P, levels=lev, cmap=lm.cmap(), zorder=1, extend="max")
    axm.contour(X, Y, P, levels=lev, colors=[A], linewidths=0.35, alpha=0.5, zorder=2)
    x1, x2 = 0.0, 1.6
    for xv, col in [(x1, lm.BLUE), (x2, lm.CORAL)]:
        axm.axvline(xv, color=col, lw=1.2, ls=(0, (4, 2)), zorder=3)
    axm.set_xlim(-2.7, 2.7); axm.set_ylim(-1.6, 2.9)
    axm.set_xlabel("$x$"); axm.set_ylabel("$y$")
    axm.text(x1 + 0.08, 2.6, "$x=0$", color=lm.BLUE, fontsize=8)
    axm.text(x2 + 0.08, 2.6, "$x=1.6$", color=lm.CORAL, fontsize=8)
    axt.fill_between(xs, 0, px, color=A, alpha=0.3, lw=0)
    axt.plot(xs, px, color=A, lw=1.2)
    axt.set_ylim(0, px.max() * 1.25); axt.axis("off")
    axt.text(-2.6, px.max() * 0.7, "$p(x)$", fontsize=8.5, color=A)
    axr.fill_betweenx(ys, 0, py, color=A, alpha=0.3, lw=0)
    axr.plot(py, ys, color=A, lw=1.2)
    axr.set_xlim(0, py.max() * 1.25); axr.axis("off")
    axr.text(py.max() * 0.25, 2.55, "$p(y)$", fontsize=8.5, color=A)
    # conditionals
    for xv, col in [(x1, lm.BLUE), (x2, lm.CORAL)]:
        j = np.argmin(np.abs(xs - xv))
        sl = P[:, j]
        cond = sl / (sl.sum() * dy)
        axc.plot(ys, cond, color=col, lw=1.6)
        axc.fill_between(ys, 0, cond, color=col, alpha=0.12, lw=0)
        print("slice height ratio", xv, sl.max(), "joint total", sl.sum() * dy, "-> p(x)", px[j])
    axc.text(-0.6, 1.2, "$p(y\\mid x=0)$", color=lm.BLUE, fontsize=8.5, ha="center")
    axc.text(0.94, 1.2, "$p(y\\mid x=1.6)$", color=lm.CORAL, fontsize=8.5, ha="center")
    axc.set_xlim(-1.6, 2.4); axc.set_ylim(0, 1.35)
    axc.set_xlabel("$y$"); axc.set_yticks([0, 0.5, 1])
    axc.set_title("conditionals: slices, rescaled\nto have area 1", fontsize=8.2, loc="left")
    lm.save(fig, __file__, "ch02_joint_density")
    # covariance of this joint (should be 0 by symmetry)
    EX = (px * xs).sum() * dx; EY = (py * ys).sum() * dy
    EXY = (P * X * Y).sum() * dx * dy
    print("banana cov", EXY - EX * EY)


def fig_quadrants():
    n = 60
    x = rng.normal(5, 1.6, n)
    y = 52 + 6 * (x - 5) + rng.normal(0, 8, n)
    mx, my = x.mean(), y.mean()
    prod = (x - mx) * (y - my)
    fig, ax = lm.figure("text", aspect=0.6)
    ax.axvline(mx, color=lm.GRAY, lw=0.8); ax.axhline(my, color=lm.GRAY, lw=0.8)
    pos = prod > 0
    ax.scatter(x[pos], y[pos], s=16, color=A, zorder=3, lw=0)
    ax.scatter(x[~pos], y[~pos], s=16, color=lm.CORAL, zorder=3, lw=0)
    # rectangles for two points
    ip = np.argmax(prod); ineg = np.argmin(prod)
    for i, col in [(ip, A), (ineg, lm.CORAL)]:
        ax.add_patch(Rectangle((mx, my), x[i] - mx, y[i] - my, fc=col, alpha=0.15, ec=col, lw=0.8))
    xl = ax.get_xlim(); yl = ax.get_ylim()
    ax.text(xl[1] - 0.1, yl[1] - 1, "$+$", color=A, fontsize=14, ha="right", va="top")
    ax.text(xl[0] + 0.1, yl[0] + 1, "$+$", color=A, fontsize=14, ha="left", va="bottom")
    ax.text(xl[0] + 0.1, yl[1] - 1, "$-$", color=lm.CORAL, fontsize=14, ha="left", va="top")
    ax.text(xl[1] - 0.1, yl[0] + 1, "$-$", color=lm.CORAL, fontsize=14, ha="right", va="bottom")
    ax.set_xlim(xl); ax.set_ylim(yl)
    lm.annotate(ax, "signed area\n$(x-\\bar x)(y-\\bar y)>0$", xy=(mx + 0.6 * (x[ip] - mx), my + 0.6 * (y[ip] - my)),
                xytext=(mx + 1.25, my - 15), color=A)
    lm.annotate(ax, "signed area $<0$", xy=(mx + 0.5 * (x[ineg] - mx), my + 0.5 * (y[ineg] - my)),
                xytext=(xl[0] + 0.4, my + 12), color=lm.CORAL)
    ax.text(mx + 0.05, yl[0] + 0.5, r"$\bar x$", fontsize=8.5, color="#555555", va="bottom")
    ax.text(xl[1], my + 0.5, r"$\bar y$", fontsize=8.5, color="#555555", ha="right", va="bottom")
    ax.set_xlabel("hours of practice per week (synthetic)")
    ax.set_ylabel("test score (synthetic)")
    print("quadrant cov", np.mean(prod), "corr", np.corrcoef(x, y)[0, 1], "frac pos", pos.mean())
    lm.save(fig, __file__, "ch02_cov_quadrants")


def fig_gallery():
    n = 400
    fig, axes = plt.subplots(1, 6, figsize=(lm.WIDTHS["wide"], 1.45))
    z1, z2 = rng.normal(size=(2, n))
    z1 = (z1 - z1.mean()) / z1.std()
    z2 = z2 - z2.mean()
    z2 = z2 - (z2 @ z1) / (z1 @ z1) * z1          # make the sample exactly uncorrelated
    z2 = z2 / z2.std()
    sets = []
    for r in [0.95, 0.6, 0.0, -0.6]:
        sets.append((z1, r * z1 + np.sqrt(1 - r**2) * z2))
    h = rng.uniform(-1.6, 1.6, n // 2)
    u = np.concatenate([h, -h])                      # symmetric about 0
    e = 0.12 * rng.normal(size=n // 2)
    sets.append((u, u**2 + np.concatenate([e, e])))
    th = rng.uniform(0, 2 * np.pi, n // 2)
    th = np.concatenate([th, np.pi - th])            # mirror x -> -x
    rad = 1 + 0.06 * rng.normal(size=n // 2)
    rad = np.concatenate([rad, rad])
    sets.append((rad * np.cos(th), rad * np.sin(th)))
    for k, (ax, (a, b)) in enumerate(zip(axes, sets)):
        r = np.corrcoef(a, b)[0, 1]
        col = A if k < 4 else lm.PURPLE
        ax.scatter(a, b, s=1.6, color=col, lw=0, alpha=0.8)
        ax.set_xticks([]); ax.set_yticks([])
        for s_ in ["left", "bottom"]:
            ax.spines[s_].set_color("#BBBBBB")
        ax.set_title(f"$\\rho = {abs(r):.2f}$" if r > -0.005 else f"$\\rho = -{abs(r):.2f}$", fontsize=8.5)
        ax.set_box_aspect(1)
    axes[4].set_xlabel("$y\\approx x^2$", fontsize=8)
    axes[5].set_xlabel("a ring", fontsize=8)
    fig.tight_layout(w_pad=0.4)
    lm.save(fig, __file__, "ch02_corr_gallery")


if __name__ == "__main__":
    fig_table(); fig_joint_density(); fig_quadrants(); fig_gallery()
