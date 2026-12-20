"""Chapter 6, Section 2: the online softmax, block by block.

One query's row of 24 attention scores (seeded synthetic numbers; the largest
score is planted in the third block so that the running maximum jumps), read
in four blocks of six. After each block we plot the *unnormalised* weights
exp(s_j - m) of every score seen so far, relative to the current running
maximum m. When m jumps, every earlier bar shrinks by the same factor
exp(m_old - m_new): that is the rescaling step. The bottom strip tracks the
running output o / l (scalar values v_j) against the exact softmax average.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib.pyplot as plt
import lmstyle as lm

lm.setup(accent="424949")
rng = np.random.default_rng(6)
n, B = 24, 6
s = rng.normal(0.0, 0.9, n)
s[14] = 2.6          # a big score arrives late, in block 3
s[3] = 1.2
v = rng.normal(0.0, 1.0, n)
v[14] = 1.6

p_true = np.exp(s - s.max()); p_true /= p_true.sum()
o_true = p_true @ v

cols = [lm.BLUE, lm.GREEN, lm.CORAL, lm.PURPLE]
fig = plt.figure(figsize=(lm.WIDTHS["wide"], 3.05))
gs = fig.add_gridspec(2, 4, height_ratios=[1.0, 0.55], hspace=0.62, wspace=0.12)
m, l, o = -np.inf, 0.0, 0.0
hist_m, hist_est = [], []
for k in range(4):
    ax = fig.add_subplot(gs[0, k])
    blk = slice(k * B, (k + 1) * B)
    m_old = m
    m = max(m, s[blk].max())
    a = np.exp(m_old - m) if np.isfinite(m_old) else 0.0
    l = a * l + np.exp(s[blk] - m).sum()
    o = a * o + np.exp(s[blk] - m) @ v[blk]
    hist_m.append(m); hist_est.append(o / l)
    seen = (k + 1) * B
    w = np.exp(s[:seen] - m)
    for j in range(seen):
        c = cols[j // B]
        alpha = 1.0 if j // B == k else 0.45
        ax.bar(j, w[j], width=0.78, color=c, alpha=alpha, lw=0)
        if k > 0 and j < k * B and a < 0.999:
            # ghost of the bar before rescaling
            ax.bar(j, np.exp(s[j] - m_old), width=0.78, color="none",
                   edgecolor=c, lw=0.5, ls=(0, (2, 1.5)), alpha=0.8)
    ax.set_xlim(-0.8, n - 0.2); ax.set_ylim(0, 1.12)
    ax.set_xticks([0, 6, 12, 18]); ax.set_xticklabels(["1", "7", "13", "19"], fontsize=7)
    if k == 0:
        ax.set_ylabel(r"$e^{\,s_j - m}$", fontsize=8.5)
        ax.set_yticks([0, 0.5, 1])
    else:
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
    ax.set_title(f"after block {k + 1}", loc="left", fontsize=8.3, pad=2)
    ax.axhline(1.0, color="#999999", lw=0.5, ls=":")
    ax.text(n - 0.6, 1.08, f"$m={m:.2f}$\n$\\ell={l:.2f}$", ha="right", va="top", fontsize=7.2,
            color="#333333")
    if k == 2:
        ax.text(21.0, 0.6, "old bars\nshrink by\n$e^{m_{\\rm old}-m_{\\rm new}}$", ha="center",
                va="center", fontsize=7.2, color=lm.INK)
    ax.set_xlabel("key $j$", fontsize=7.5, labelpad=1)

bx = fig.add_subplot(gs[1, :])
xs = np.arange(1, 5)
bx.axhline(o_true, color=lm.ACCENT, lw=1.0, ls="--")
bx.text(0.75, o_true + 0.07, "exact softmax average", va="bottom", ha="left", fontsize=7.4, color=lm.ACCENT)
bx.plot(xs, hist_est, "-", color="#777777", lw=0.9, zorder=1)
for x, y, c in zip(xs, hist_est, cols):
    bx.plot([x], [y], "o", ms=5.5, color=c, zorder=3)
    bx.text(x + 0.07, y + 0.06, f"{y:.3f}", fontsize=7.3, color="#333333", va="bottom")
bx.set_xlim(0.7, 5.1)
bx.set_xticks(xs); bx.set_xticklabels([f"after block {k}" for k in xs], fontsize=7.5)
lo, hi = min(hist_est + [o_true]), max(hist_est + [o_true])
bx.set_ylim(lo - 0.25, hi + 0.35)
bx.set_ylabel(r"running $o/\ell$", fontsize=8)
bx.spines["bottom"].set_visible(False); bx.tick_params(axis="x", length=0)
print("o_true", o_true, "est", hist_est, "m", hist_m)
lm.save(fig, __file__, "ch06_online")
