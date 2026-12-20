"""Chapter 2: the running ice-cream example.
(1) ch02_squares: residuals drawn as literal squares, for a flat line and the
    least-squares line.
(2) ch02_bowl: the sum-of-squares loss as a function of (intercept, slope),
    for raw temperatures and for centred temperatures.
Data: five made-up (temperature, sales) pairs, used throughout the chapter."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import lmstyle as lm
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

lm.setup(accent="A93226")

x = np.array([15, 20, 25, 30, 35.])
y = np.array([22, 30, 41, 44, 58.])
X = np.c_[np.ones_like(x), x]
w_ls = np.linalg.solve(X.T @ X, X.T @ y)          # (-4, 1.72)


def sse(b, w):
    return ((y - b - w * x) ** 2).sum()


def fig_squares():
    fig, axs = plt.subplots(1, 2, figsize=(lm.WIDTHS["wide"], 2.65), sharey=True)
    lines = [(y.mean(), 0.0, "(a) a flat line at the mean"),
             (w_ls[0], w_ls[1], "(b) the least-squares line")]
    xlim, ylim = (10, 42), (10, 70)
    # 1) everything that affects layout first, then freeze the layout
    for ax, (b, w, title) in zip(axs, lines):
        ax.set_xlim(*xlim); ax.set_ylim(*ylim)
        ax.set_title(title, loc="left", fontsize=9)
        ax.set_xlabel("temperature (°C)")
    axs[0].set_ylabel("ice creams sold")
    fig.tight_layout(w_pad=1.2)
    fig.canvas.draw()
    # 2) now the axes sizes are final, so squares can be drawn truly square
    for ax, (b, w, title) in zip(axs, lines):
        bbox = ax.get_window_extent().transformed(fig.dpi_scale_trans.inverted())
        xu_per_in = (xlim[1] - xlim[0]) / bbox.width
        yu_per_in = (ylim[1] - ylim[0]) / bbox.height
        ratio = xu_per_in / yu_per_in      # x-units per y-unit of equal length
        xx = np.linspace(*xlim, 50)
        ax.plot(xx, b + w * xx, color=lm.ACCENT, lw=1.8, zorder=3)
        for xi, yi in zip(x, y):
            yh = b + w * xi
            side = abs(yi - yh)
            # square sits to the right of the residual stick
            ax.add_patch(Rectangle((xi, min(yi, yh)), side * ratio, side,
                                   facecolor=lm.GOLD, alpha=0.28, edgecolor=lm.GOLD,
                                   lw=0.8, zorder=1))
            ax.plot([xi, xi], [yh, yi], color=lm.INK, lw=0.9, zorder=2)
        ax.scatter(x, y, s=26, color=lm.BLUE, zorder=5, edgecolor="white", lw=0.6)
        ax.text(0.04, 0.93, f"total area = {sse(b, w):.1f}", transform=ax.transAxes,
                fontsize=8.5, color="#9A6E0E", va="top")
    lm.annotate(axs[0], "residual $r_n$", xy=(35, 49), xytext=(23.5, 62))
    lm.annotate(axs[1], r"$\hat y = -4 + 1.72\,x$", xy=(21, 32.1), xytext=(11.5, 50),
                color=lm.ACCENT)
    lm.save(fig, __file__, "ch02_squares")


def fig_bowl():
    fig, axs = plt.subplots(1, 2, figsize=(lm.WIDTHS["wide"], 2.6))
    # (a) raw x
    B, W = np.meshgrid(np.linspace(-34, 26, 400), np.linspace(0.5, 2.95, 400))
    Z = ((y[None, None, :] - B[..., None] - W[..., None] * x[None, None, :]) ** 2).sum(-1)
    levels = [40, 100, 250, 600, 1500, 3500, 8000]
    ax = axs[0]
    ax.contourf(B, W, np.log10(Z), levels=40, cmap=lm.cmap(), alpha=0.55, vmin=1.0, vmax=4.6)
    cs = ax.contour(B, W, Z, levels=levels, colors=lm.ACCENT, linewidths=0.6, alpha=0.8)
    ax.plot(*w_ls, marker="*", ms=10, color=lm.GOLD, mec=lm.INK, mew=0.5, zorder=5)
    ax.set_xlabel("intercept $w_0$"); ax.set_ylabel("slope $w_1$")
    ax.set_title("(a) raw temperature $x$", loc="left", fontsize=9)
    lm.annotate(ax, "minimum\n$(-4,\\ 1.72)$", xy=tuple(w_ls), xytext=(6, 2.45))
    ax.text(13, 1.05, "a long, narrow valley", fontsize=8, color=lm.INK, rotation=-36, ha="center", va="center", bbox=dict(fc="white", ec="none", alpha=0.85, pad=1.2))
    # (b) centred x
    xc = x - x.mean()
    b_c = y.mean()
    B2, W2 = np.meshgrid(np.linspace(b_c - 30, b_c + 30, 400), np.linspace(0.5, 2.95, 400))
    Z2 = ((y[None, None, :] - B2[..., None] - W2[..., None] * xc[None, None, :]) ** 2).sum(-1)
    ax = axs[1]
    ax.contourf(B2, W2, np.log10(Z2), levels=40, cmap=lm.cmap(), alpha=0.55, vmin=1.0, vmax=4.6)
    ax.contour(B2, W2, Z2, levels=levels, colors=lm.ACCENT, linewidths=0.6, alpha=0.8)
    ax.plot(b_c, w_ls[1], marker="*", ms=10, color=lm.GOLD, mec=lm.INK, mew=0.5, zorder=5)
    ax.set_xlabel("intercept $w_0'$  (sales at 25 °C)")
    ax.set_title(r"(b) centred temperature $x-\bar x$", loc="left", fontsize=9)
    lm.annotate(ax, "minimum\n$(39,\\ 1.72)$", xy=(b_c, w_ls[1]), xytext=(47, 2.45))
    fig.tight_layout(w_pad=1.5)
    lm.save(fig, __file__, "ch02_bowl")


if __name__ == "__main__":
    print("w_ls", w_ls, "SSE", sse(*w_ls), "flat SSE", sse(y.mean(), 0))
    fig_squares()
    fig_bowl()
