"""Ch 7: GRPO's group-relative advantages for G = 8 samples of one prompt.

Rewards are 0/1 (verifier). Advantage A_i = (r_i - mean) / std, with the
population std over the group. With c of 8 correct, p_hat = c/8, correct
samples get sqrt((1 - p_hat)/p_hat) and wrong ones -sqrt(p_hat/(1 - p_hat)).
When all eight agree, every advantage is zero.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import lmstyle as lm

lm.setup(accent="2E86C1")
G = 8
cases = [1, 2, 4, 7, 8]
fig, axes = lm.figure("wide", aspect=0.27, ncols=len(cases), sharey=True,
                      gridspec_kw=dict(wspace=0.12))
for ax, c in zip(axes, cases):
    r = np.array([1] * c + [0] * (G - c), float)
    sd = r.std()
    A = (r - r.mean()) / sd if sd > 0 else np.zeros(G)
    assert abs(A.sum()) < 1e-9
    x = np.arange(G)
    ax.axhline(0, color="#777777", lw=0.6)
    ax.bar(x, A, width=0.7, color=np.where(r > 0, lm.GREEN, lm.CORAL), alpha=0.9)
    for xi, a, ri in zip(x, A, r):
        if sd > 0 and (xi == 0 or xi == G - 1):
            ax.text(xi, a + (0.12 if a >= 0 else -0.12), f"{a:+.2f}".replace("-", "\u2212"),
                    ha="center", va="bottom" if a >= 0 else "top", fontsize=7.2,
                    color=lm.GREEN if ri else lm.CORAL)
    if sd == 0:
        for xi in x:
            ax.plot(xi, 0, "o", ms=3.5, color=lm.GREEN, mec="white", mew=0.5)
        ax.text(3.5, 1.0, "all correct:\nno signal", ha="center", fontsize=7.3, color="#555555")
    ax.set_title(f"{c} of 8 correct", fontsize=8.5, loc="left")
    ax.set_xticks([])
    ax.spines["bottom"].set_visible(False)
    ax.set_ylim(-3.3, 3.3)
    ax.set_xlim(-0.9, G - 0.1)
axes[0].set_ylabel("advantage $\\hat A_i$")
for ax in axes[1:]:
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
lm.save(fig, __file__, "ch07_groups")
