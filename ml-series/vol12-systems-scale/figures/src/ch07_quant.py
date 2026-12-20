"""Chapter 7, Section 5: uniform quantisation and why granularity matters.

Synthetic weights (seeded). (a, b) One row of 128 weights drawn from a
Gaussian, with one entry set to 8 standard deviations (an outlier).
Symmetric int4 (levels -8..7, scale = absmax / 7). Faint lines: the grid;
dots: the weights; ticks: where each weight lands.
(a) one scale for the whole row; (b) one scale per group of 32.
(c) Relative error ||W_hat - W|| / ||W|| for a 1024 x 1024 synthetic matrix
(Student-t entries with 5 degrees of freedom, rows with log-normal scales (sigma 0.3),
0.1% of entries multiplied by 5), symmetric round-to-nearest, against bits,
for four granularities.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib.pyplot as plt
import lmstyle as lm

lm.setup(accent="424949")
rng = np.random.default_rng(5)


def quant(w, bits, group=None, axis_rows=False):
    """Symmetric absmax quantisation. group: size along the last axis
    (None = whole tensor; 'row' = one scale per row)."""
    qmax = 2 ** (bits - 1) - 1
    if group is None:
        s = np.abs(w).max() / qmax
        return s * np.clip(np.round(w / s), -qmax - 1, qmax), np.full(w.shape, s)
    if group == "row":
        s = np.abs(w).max(axis=-1, keepdims=True) / qmax
        return s * np.clip(np.round(w / s), -qmax - 1, qmax), np.broadcast_to(s, w.shape)
    sh = w.shape
    g = w.reshape(*sh[:-1], sh[-1] // group, group)
    s = np.abs(g).max(axis=-1, keepdims=True) / qmax
    q = s * np.clip(np.round(g / s), -qmax - 1, qmax)
    return q.reshape(sh), np.broadcast_to(s, g.shape).reshape(sh)


row = rng.standard_normal(128)
row[45] = 8.0

fig = plt.figure(figsize=(lm.WIDTHS["wide"], 2.85))
gs = fig.add_gridspec(2, 2, width_ratios=[2.0, 1], wspace=0.28, hspace=0.55)
axa = fig.add_subplot(gs[0, 0]); axb = fig.add_subplot(gs[1, 0]); axc = fig.add_subplot(gs[:, 1])
idx = np.arange(128)
for ax, group, title in [(axa, None, "(a) int4, one scale for the row"),
                         (axb, 32, "(b) int4, one scale per group of 32")]:
    q, s = quant(row, 4, group)
    for g0 in range(0, 128, 32 if group else 128):
        sc = s[g0]
        for k in range(-8, 8):
            ax.plot([g0 - 0.5, g0 + (32 if group else 128) - 0.5], [k * sc, k * sc],
                    color=lm.GRAY, lw=0.35, alpha=0.6)
        if group:
            ax.axvline(g0 - 0.5, color=lm.INK, lw=0.6, ls=(0, (2, 2)))
    ax.plot(idx, row, "o", color=lm.BLUE, ms=2.4, alpha=0.9, zorder=3)
    ax.plot(idx, q, "_", color=lm.CORAL, ms=5, mew=1.4, zorder=4)
    err = np.linalg.norm(q - row) / np.linalg.norm(row)
    used = len(np.unique(np.round(q / s)))
    ax.set_ylim(-3.6, 8.8)
    ax.set_xlim(-1, 128)
    ax.set_yticks([0, 4, 8])
    ax.set_title(title, loc="left", fontsize=8.5)
    ax.text(127, 7.6, f"relative error {err:.2f}", ha="right", fontsize=7.5, color=lm.CORAL)
    print(title, err)
axa.annotate("outlier sets the step", xy=(45, 8.0), xytext=(56, 6.0), fontsize=7.5,
             color=lm.INK, arrowprops=dict(arrowstyle="-|>", color=lm.INK, lw=0.7))
axa.set_xticks([])
axb.set_xlabel("position in the row")

# (c) error vs bits
W = rng.standard_t(5, size=(1024, 1024)) * np.exp(rng.normal(0, 0.3, (1024, 1)))
mask = rng.random(W.shape) < 0.001
W[mask] *= 5
bits = np.arange(2, 9)
for name, group, col in [("per tensor", None, lm.CORAL), ("per row", "row", lm.GOLD),
                         ("groups of 128", 128, lm.PURPLE), ("groups of 32", 32, lm.GREEN)]:
    e = [np.linalg.norm(quant(W, b, group)[0] - W) / np.linalg.norm(W) for b in bits]
    axc.plot(bits, e, "o-", color=col, ms=3, lw=1.4)
    axc.text(8.15, e[-1], name, color=col, fontsize=7.2, va="center")
    print(name, np.round(e, 4))
axc.set_yscale("log")
axc.set_xlim(1.7, 10.6)
axc.set_xticks(bits)
axc.set_xlabel("bits per weight")
axc.set_ylabel("relative error")
axc.set_title("(c) error against bits", loc="left", fontsize=8.5)
lm.save(fig, __file__, "ch07_quant")
