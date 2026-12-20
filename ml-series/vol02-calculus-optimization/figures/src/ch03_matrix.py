"""Chapter 3, Section 5: matrix calculus.
Figures: ch03_pullback (J pushes nudges forward, J^T pulls gradients back),
ch03_outer (the gradient of a weight matrix is an outer product)."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import lmstyle as lm

lm.setup(accent="6C3483")


def arrow(ax, start, end, color, lw=1.7, z=6, hw=0.3, hl=0.6):
    ax.annotate("", xy=end, xytext=start,
                arrowprops=dict(arrowstyle=f"-|>,head_length={hl},head_width={hw}",
                                color=color, lw=lw, shrinkA=0, shrinkB=0), zorder=z)


def fig_pullback():
    J = np.array([[1.2, 0.8], [-0.3, 1.0]])
    g = np.array([1.0, 0.5])            # gradient of L with respect to the output u
    pg = J.T @ g                         # pulled back: gradient with respect to x
    h = np.array([1.0, 0.6])             # a nudge of the input
    Jh = J @ h
    fig, axes = plt.subplots(1, 2, figsize=(lm.WIDTHS["wide"], 2.85))
    plt.subplots_adjust(left=0.05, right=0.99, bottom=0.11, top=0.88, wspace=0.28)
    lim = 2.3
    levels = np.arange(-4, 4.01, 0.5)
    s = np.linspace(-6, 6, 2)
    for ax, grad, step, name in [(axes[0], pg, h, "x"), (axes[1], g, Jh, "u")]:
        # level lines {v : grad . v = c}
        perp = np.array([-grad[1], grad[0]]) / np.linalg.norm(grad)
        for c in levels:
            base = c * grad / (grad @ grad)
            P = base[None, :] + s[:, None] * perp[None, :]
            strong = abs(c - round(c)) < 1e-9
            ax.plot(P[:, 0], P[:, 1], color=lm.CORAL, lw=1.1 if strong else 0.45,
                    alpha=0.75 if strong else 0.25, zorder=1)
        ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_aspect("equal")
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ("left", "bottom"):
            ax.spines[sp].set_visible(False)
        ax.axhline(0, color="#bbbbbb", lw=0.5, zorder=0); ax.axvline(0, color="#bbbbbb", lw=0.5, zorder=0)
        arrow(ax, (0, 0), step, lm.BLUE, lw=1.9)
        arrow(ax, (0, 0), grad, lm.CORAL, lw=1.9)
        ax.plot(0, 0, "o", ms=3.5, color=lm.INK, zorder=8)
    # faint image of the unit square under J, to show the map
    sq = np.array([[0, 0], [1, 0], [1, 1], [0, 1], [0, 0]], float)
    axes[0].fill(sq[:, 0] * 0.8 - 1.9, sq[:, 1] * 0.8 - 1.9, color=lm.ACCENT, alpha=0.12, lw=0)
    img = (sq * 0.8) @ J.T
    axes[1].fill(img[:, 0] - 1.9, img[:, 1] - 1.9, color=lm.ACCENT, alpha=0.12, lw=0)
    axes[0].text(-1.5, -2.2, "a unit square", fontsize=7.5, ha="center", color=lm.ACCENT, zorder=5, bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.9))
    axes[1].text(-1.3, -2.2, "its image under $\\mathbf{J}$", fontsize=7.5, ha="center", color=lm.ACCENT, zorder=5, bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.9))
    axes[0].text(h[0] + 0.08, h[1] - 0.22, r"nudge $\mathbf{h}$", color=lm.BLUE, fontsize=8.5, zorder=5, bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.9))
    axes[0].text(pg[0] - 0.15, pg[1] + 0.12, r"$\mathbf{J}^{\top}\nabla_{\mathbf{u}}\mathcal{L}$",
                 color=lm.CORAL, fontsize=8.5, ha="right", zorder=5, bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.9))
    axes[1].text(Jh[0] - 0.05, Jh[1] - 0.33, r"$\mathbf{J}\mathbf{h}$", color=lm.BLUE, fontsize=8.5,
                 ha="center", zorder=5, bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.9))
    axes[1].text(g[0] - 0.1, g[1] + 0.15, r"$\nabla_{\mathbf{u}}\mathcal{L}$", color=lm.CORAL,
                 fontsize=8.5, ha="right", zorder=5, bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.9))
    axes[0].set_title(r"(a) input space: $\mathbf{x}$", fontsize=8.5, loc="left")
    axes[1].set_title(r"(b) output space: $\mathbf{u} = \mathbf{J}\mathbf{x}$", fontsize=8.5, loc="left")
    axes[1].text(2.25, -1.55, "lines of equal loss", fontsize=7.5, color=lm.CORAL, ha="right", zorder=5, bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.9))
    axes[0].text(2.25, -1.55, "the same lines,\npulled back", fontsize=7.5, color=lm.CORAL, ha="right", zorder=5, bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.9))
    val = g @ Jh
    for ax in axes:
        ax.text(-2.25, 2.1, f"loss change $\\approx {val:.2f}$", fontsize=7.5, va="top", color=lm.INK, zorder=5, bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.9))
    # arrows between panels
    fig.text(0.515, 0.62, r"$\mathbf{J}$ pushes nudges $\rightarrow$", fontsize=8, ha="center", color=lm.BLUE)
    fig.text(0.515, 0.44, r"$\leftarrow$ $\mathbf{J}^{\top}$ pulls gradients", fontsize=8, ha="center", color=lm.CORAL)
    lm.save(fig, __file__, "ch03_pullback")


def fig_outer():
    abar = np.array([0.8, -0.5, 0.0, 1.2])
    x = np.array([1.0, 0.0, -0.7, 0.4, 1.5, -1.2])
    G = np.outer(abar, x)
    m, n = G.shape
    fig = plt.figure(figsize=(lm.WIDTHS["text"], 2.55))
    cm = lm.cmap("diverging")
    norm = TwoSlopeNorm(vmin=-1.8, vcenter=0, vmax=1.8)
    ax = fig.add_axes([0.2, 0.06, 0.6, 0.62])
    ax.imshow(G, cmap=cm, norm=norm, aspect="equal")
    for i in range(m):
        for j in range(n):
            ax.text(j, i, f"{G[i, j]:.2f}".replace("-0.00", "0.00"), ha="center", va="center", fontsize=7.5,
                    color="white" if abs(G[i, j]) > 1.1 else lm.INK)
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(True); sp.set_color("#999999"); sp.set_linewidth(0.6)
    # x as a row on top
    axx = fig.add_axes([0.2, 0.72, 0.6, 0.1033])
    axx.imshow(x[None, :], cmap=cm, norm=norm, aspect="equal")
    for j in range(n):
        axx.text(j, 0, f"{x[j]:.1f}", ha="center", va="center", fontsize=7.5,
                 color="white" if abs(x[j]) > 1.1 else lm.INK)
    axx.set_xticks([]); axx.set_yticks([])
    # abar as a column on the left
    axa = fig.add_axes([0.085, 0.06, 0.1, 0.62])
    axa.imshow(abar[:, None], cmap=cm, norm=norm, aspect="equal")
    for i in range(m):
        axa.text(0, i, f"{abar[i]:.1f}", ha="center", va="center", fontsize=7.5,
                 color="white" if abs(abar[i]) > 1.1 else lm.INK)
    axa.set_xticks([]); axa.set_yticks([])
    for a in (axx, axa):
        for sp in a.spines.values():
            sp.set_visible(True); sp.set_color("#999999"); sp.set_linewidth(0.6)
    fig.text(0.5, 0.86, r"input $\mathbf{x}\in\mathbb{R}^6$ (what came in)", ha="center", fontsize=8)
    fig.text(0.07, 0.37, r"$\bar{\mathbf{u}}\in\mathbb{R}^4$" "\n(blame on\neach output)",
             ha="right", va="center", fontsize=8)
    fig.text(0.82, 0.37, r"$\bar{\mathbf{W}} = \bar{\mathbf{u}}\,\mathbf{x}^{\top}$"
             "\n" r"$\in\mathbb{R}^{4\times 6}$", ha="left", va="center", fontsize=8)
    # call-outs
    fig.text(0.82, 0.18, "row 3 is zero:\noutput 3 had\nno effect on $\\mathcal{L}$", ha="left", va="center",
             fontsize=7.5, color="#555a62")
    fig.text(0.82, 0.6, "column 2 is zero:\ninput 2 was 0", ha="left", va="center", fontsize=7.5, color="#555a62")
    lm.save(fig, __file__, "ch03_outer")


if __name__ == "__main__":
    fig_pullback()
    fig_outer()
