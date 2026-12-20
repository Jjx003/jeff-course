"""Chapter 8: arrays drawn as grids of numbers.

Produces
  ch08_broadcast.pdf   three broadcasting cases drawn cell by cell:
                       (3,4)+(4,), (3,1)+(1,4), and the failing (3,4)+(3,)
  ch08_silent_bug.pdf  the classic (N,1) - (N,) bug: a 5x5 table of
                       differences where five numbers were expected
  ch08_heads.pdf       splitting 2 tokens x 6 numbers into 3 heads: the wrong
                       X.reshape(3,2,2) vs the right reshape-then-transpose
Every number shown is computed with NumPy in this script.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import lmstyle as lm
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyBboxPatch

lm.setup(accent="1A5276")


def clean(ax):
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_aspect("equal")


def grid(ax, x0, y0, vals, color, ghost=None, cell=1.0, fs=8.5, fmt="{:g}",
         label=None, label_dy=0.45, alpha_fill=0.16):
    """Draw a 2-D array with top-left corner at (x0, y0).

    vals : 2-D array of numbers (or None entries for blank cells)
    ghost: boolean mask of the same shape; True cells are drawn as
           broadcast copies (dashed outline, paler fill, grey text).
    """
    vals = np.atleast_2d(vals)
    r, c = vals.shape
    if ghost is None:
        ghost = np.zeros_like(vals, dtype=bool)
    for i in range(r):
        for j in range(c):
            x, y = x0 + j * cell, y0 - (i + 1) * cell
            g = ghost[i, j]
            ax.add_patch(Rectangle((x, y), cell, cell,
                                   facecolor=color, alpha=(0.06 if g else alpha_fill),
                                   edgecolor="none", zorder=1))
            ax.add_patch(Rectangle((x, y), cell, cell, facecolor="none",
                                   edgecolor=color, lw=(0.6 if g else 0.9),
                                   ls=((0, (2, 1.5)) if g else "-"),
                                   alpha=(0.7 if g else 1.0), zorder=2))
            v = vals[i, j]
            ax.text(x + cell / 2, y + cell / 2, fmt.format(v), ha="center",
                    va="center", fontsize=fs,
                    color=("#9a9ea6" if g else lm.INK), zorder=3)
    if label is not None:
        ax.text(x0 + c * cell / 2, y0 + label_dy, label, ha="center",
                va="bottom", fontsize=8.5, color=lm.INK)
    return x0 + c * cell


def op(ax, x, y, s, fs=12, color=lm.INK):
    ax.text(x, y, s, ha="center", va="center", fontsize=fs, color=color)


# ---------------------------------------------------------------------------
def fig_broadcast():
    fig, axes = plt.subplots(3, 1, figsize=(lm.WIDTHS["text"], 4.3),
                             gridspec_kw=dict(hspace=0.22))
    A = np.array([[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12]])
    b = np.array([10, 20, 30, 40])
    col = np.array([[0], [100], [200]])
    row = np.array([[1, 2, 3, 4]])
    for ax in axes:
        clean(ax)

    # (a) (3,4) + (4,)
    ax = axes[0]
    res = A + b
    x = grid(ax, 0, 3, A, lm.ACCENT, label=r"$\mathtt{A}$  (3, 4)")
    op(ax, x + 0.6, 1.5, "+")
    bb = np.tile(b, (3, 1))
    gh = np.ones_like(bb, dtype=bool); gh[0] = False
    x = grid(ax, x + 1.2, 3, bb, lm.CORAL, ghost=gh,
             label=r"$\mathtt{b}$  (4,) $\to$ (1, 4) $\to$ (3, 4)")
    op(ax, x + 0.6, 1.5, "=")
    grid(ax, x + 1.2, 3, res, lm.PURPLE, label="(3, 4)")
    ax.set_xlim(-0.3, 14.7); ax.set_ylim(-0.25, 3.95)
    ax.text(-0.3, 4.05, "(a)", fontsize=9, va="bottom", ha="left")

    # (b) (3,1) + (1,4)
    ax = axes[1]
    res = col + row
    cc = np.tile(col, (1, 4))
    gh = np.ones_like(cc, dtype=bool); gh[:, 0] = False
    x = grid(ax, 0, 3, cc, lm.ACCENT, ghost=gh, fmt="{:g}",
             label=r"$\mathtt{u}$  (3, 1) $\to$ (3, 4)")
    op(ax, x + 0.6, 1.5, "+")
    rr = np.tile(row, (3, 1))
    gh = np.ones_like(rr, dtype=bool); gh[0] = False
    x = grid(ax, x + 1.2, 3, rr, lm.CORAL, ghost=gh,
             label=r"$\mathtt{v}$  (1, 4) $\to$ (3, 4)")
    op(ax, x + 0.6, 1.5, "=")
    grid(ax, x + 1.2, 3, res, lm.PURPLE, fs=8, label="(3, 4)")
    ax.set_xlim(-0.3, 14.7); ax.set_ylim(-0.25, 3.95)
    ax.text(-0.3, 4.05, "(b)", fontsize=9, va="bottom", ha="left")

    # (c) (3,4) + (3,)  -> error
    ax = axes[2]
    x = grid(ax, 0, 3, A, lm.ACCENT, label=r"$\mathtt{A}$  (3, 4)")
    op(ax, x + 0.6, 1.5, "+")
    c3 = np.array([[1, 2, 3]])
    x2 = grid(ax, x + 1.2, 3, c3, lm.CORAL, label=r"$\mathtt{c}$  (3,) $\to$ (1, 3)")
    # alignment marks: compare trailing sizes
    ax.text(x + 1.2 + 1.5, 1.0, "trailing sizes:\n4 vs 3", ha="center",
            va="top", fontsize=8.5, color=lm.CORAL)
    op(ax, x2 + 1.6, 1.5, "=")
    ax.text(x2 + 3.75, 1.55, "error", ha="center", va="center", fontsize=10,
            color=lm.CORAL, fontweight="bold")
    ax.text(x2 + 3.75, 0.95, "(no stretching\ncan fix 4 vs 3)", ha="center",
            va="top", fontsize=7.5, color=lm.CORAL)
    ax.set_xlim(-0.3, 14.7); ax.set_ylim(-0.25, 3.95)
    ax.text(-0.3, 4.05, "(c)", fontsize=9, va="bottom", ha="left")

    lm.save(fig, __file__, "ch08_broadcast")


# ---------------------------------------------------------------------------
def fig_silent_bug():
    y = np.array([3.0, 1.0, 4.0, 1.0, 5.0])           # targets, shape (5,)
    yhat = np.array([2.5, 1.5, 4.0, 0.5, 5.5])[:, None]  # predictions, (5,1)
    D = yhat - y                                        # (5,5) !
    good = yhat[:, 0] - y                               # (5,)
    fig, axes = plt.subplots(1, 2, figsize=(lm.WIDTHS["text"], 2.35),
                             gridspec_kw=dict(width_ratios=[1.0, 1.85], wspace=0.08))
    for ax in axes:
        clean(ax)

    ax = axes[0]
    grid(ax, 0, 5, good[:, None], lm.GREEN, fmt="{:+.1f}", fs=8,
         label="intended: (5,)", label_dy=0.25)
    ax.text(0.5, -0.55, "mean square\n= {:.2f}".format(np.mean(good ** 2)),
            ha="center", va="top", fontsize=8, color=lm.GREEN)
    ax.set_xlim(-1.6, 2.6); ax.set_ylim(-1.9, 6.2)

    ax = axes[1]
    # colour diagonal (the intended numbers) differently
    for i in range(5):
        for j in range(5):
            on = (i == j)
            color = lm.GREEN if on else lm.CORAL
            xx, yy = j, 5 - (i + 1)
            ax.add_patch(Rectangle((xx, yy), 1, 1, facecolor=color,
                                   alpha=(0.22 if on else 0.10), edgecolor="none"))
            ax.add_patch(Rectangle((xx, yy), 1, 1, facecolor="none",
                                   edgecolor=color, lw=0.8))
            ax.text(xx + 0.5, yy + 0.5, "{:+.1f}".format(D[i, j]), ha="center",
                    va="center", fontsize=7.6, color=lm.INK)
    ax.text(2.5, 5.25, "actual: (5, 1) $-$ (5,) $\\to$ (5, 5)", ha="center",
            va="bottom", fontsize=8.5)
    ax.text(2.5, -0.55,
            "mean square = {:.2f}".format(np.mean(D ** 2)),
            ha="center", va="top", fontsize=8, color=lm.CORAL)
    lm.annotate(ax, "the five numbers\nyou wanted", xy=(3.95, 1.75),
                xytext=(5.4, 3.6), color="#2c7a43")
    ax.set_xlim(-0.3, 8.0); ax.set_ylim(-1.9, 6.2)
    lm.save(fig, __file__, "ch08_silent_bug")
    print("good mse", np.mean(good ** 2), "bad mse", np.mean(D ** 2))


# ---------------------------------------------------------------------------
def fig_heads():
    X = np.arange(12).reshape(2, 6)                 # (token, number)
    wrong = X.reshape(3, 2, 2)                      # (?, ?, number)
    right = X.reshape(2, 3, 2).transpose(1, 0, 2)   # (head, token, number)
    assert (right[0] == [[0, 1], [6, 7]]).all()
    assert (wrong[0] == [[0, 1], [2, 3]]).all()
    tok_col = [lm.ACCENT, lm.CORAL]

    def cells(ax, x0, y0, M, title=None):
        r, c = M.shape
        for i in range(r):
            for j in range(c):
                v = int(M[i, j]); col = tok_col[v // 6]
                x, y = x0 + j, y0 - (i + 1)
                ax.add_patch(Rectangle((x, y), 1, 1, facecolor=col, alpha=0.18,
                                       edgecolor="none"))
                ax.add_patch(Rectangle((x, y), 1, 1, facecolor="none",
                                       edgecolor=col, lw=0.9))
                ax.text(x + 0.5, y + 0.5, str(v), ha="center", va="center",
                        fontsize=8.5, color=lm.INK)
        if title:
            ax.text(x0 + c / 2, y0 + 0.2, title, ha="center", va="bottom",
                    fontsize=7.5, color=lm.INK)

    fig, ax = plt.subplots(figsize=(lm.WIDTHS["text"], 2.15))
    clean(ax)
    # (a) the two tokens, centred on top
    cells(ax, 5.0, 7.6, X)
    for t in range(2):
        ax.text(4.75, 7.1 - t, f"token {t}", ha="right", va="center",
                fontsize=8, color=tok_col[t])
    ax.text(8.0, 7.95, "(a) X, shape (2, 6)", ha="center", va="bottom",
            fontsize=8.5)
    # (b) wrong and (c) right, side by side below
    for x0, M, lab, note, ncol in [
            (0.0, wrong, "(b) X.reshape(3, 2, 2)", "head 0 never sees token 1",
             lm.CORAL),
            (9.4, right, "(c) X.reshape(2, 3, 2).transpose(1, 0, 2)",
             "every head: one piece of each token", "#2c7a43")]:
        for hd in range(3):
            cells(ax, x0 + hd * 2.35, 3.2, M[hd], title=f"head {hd}")
        ax.text(x0 + 3.35, 4.25, lab, ha="center", va="bottom", fontsize=8.5)
        ax.text(x0 + 3.35, 0.85, note, ha="center", va="top", fontsize=8,
                color=ncol)
    ax.set_xlim(-0.3, 16.5); ax.set_ylim(-0.1, 9.0)
    lm.save(fig, __file__, "ch08_heads")


if __name__ == "__main__":
    fig_broadcast()
    fig_silent_bug()
    fig_heads()
