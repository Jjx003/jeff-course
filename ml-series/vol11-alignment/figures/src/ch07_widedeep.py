"""Ch 7: spend test-time compute wide (more samples) or deep (longer chains)?

Same toy as ch07_toyrun.py: a problem needs m = 2, 5 or 9 reasoning steps,
each thinking token completes a step with probability 0.7, a completed
solution slips with probability 0.05, and an incomplete one guesses. Answers
come from K = 8 options (one correct); slips land uniformly on the 7 wrong
ones, guesses uniformly on all 8. We draw n independent chains of L
thinking tokens each and take a majority vote (ties broken at random).
Accuracy is computed exactly (a dynamic programme over the vote counts).
Dashed lines: fixed budgets n * L = 16, 64, 256 tokens; stars: the best
split on each budget line.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
from math import comb, factorial
from scipy.stats import binom
import lmstyle as lm

lm.setup(accent="2E86C1")
M, S, SLIP, K = [2, 5, 9], 0.7, 0.05, 8


def p_correct(d, L):
    F = 1 - binom.cdf(M[d] - 1, L, S)
    return F * (1 - SLIP) + (1 - F) / K


def vote(a, n):
    """P(majority vote is correct); correct answer prob a, K-1 wrong ones equally likely."""
    W = K - 1
    tot = 0.0
    for c in range(n + 1):
        pc = comb(n, c) * a ** c * (1 - a) ** (n - c)
        r = n - c
        if pc == 0:
            continue
        # dp[s][t]: sum over first j wrong answers of prod 1/k! with sum k = s, t of them == c
        dp = np.zeros((r + 1, W + 1)); dp[0, 0] = 1.0
        for _ in range(W):
            new = np.zeros_like(dp)
            for s in range(r + 1):
                for t in range(W + 1):
                    if dp[s, t] == 0:
                        continue
                    for k in range(0, min(c, r - s) + 1):
                        new[s + k, t + (k == c)] += dp[s, t] / factorial(k)
            dp = new
        if c == 0:   # every count is 0 only if n == 0; c = 0 never wins for n >= 1
            continue
        w = sum(dp[r, t] / (1 + t) for t in range(W + 1))
        tot += pc * factorial(r) * w / W ** r
    return tot


assert abs(vote(0.6, 3) - 0.6 ** 3 - 3 * 0.6 ** 2 * 0.4
           - 3 * 0.6 * (0.4 ** 2 * (1 - 1 / 7)) / 3) < 1e-12
Ls = np.array([1, 2, 3, 4, 6, 8, 11, 16, 23, 32, 45, 64])
ns = np.array([1, 2, 3, 4, 6, 8, 11, 16, 23, 32])
fig, axes = lm.figure("wide", aspect=0.36, ncols=3, sharey=True,
                      gridspec_kw=dict(wspace=0.16))
names = ["(a) easy: 2 steps", "(b) medium: 5 steps", "(c) hard: 9 steps"]
for d, ax in enumerate(axes):
    A = np.array([[vote(p_correct(d, L), n) for L in Ls] for n in ns])
    lx, ly = np.log2(Ls), np.log2(ns)
    im = ax.pcolormesh(lx, ly, A, cmap=lm.cmap(), vmin=0, vmax=1, shading="gouraud")
    cs = ax.contour(lx, ly, A, levels=[0.5, 0.9, 0.99], colors="white", linewidths=0.7)
    ax.clabel(cs, fmt={0.5: "0.5", 0.9: "0.9", 0.99: "0.99"}, fontsize=7, inline=True)
    for B in (16, 64, 256):
        xx = np.linspace(0, 6, 50)
        yy = np.log2(B) - xx
        ok = (yy >= 0) & (yy <= np.log2(32))
        ax.plot(xx[ok], yy[ok], color=lm.GOLD, lw=0.9, ls=(0, (3, 2)))
        # best split on this budget (continuous L, integer-ish n)
        cand = [(vote(p_correct(d, B / n), n), n) for n in ns if 1 <= B / n <= 64]
        best = max(cand)
        ax.plot(np.log2(B / best[1]), np.log2(best[1]), "*", ms=8, color=lm.GOLD,
                mec="#7a5a00", mew=0.5, zorder=5, clip_on=False)
        print(names[d], "B", B, "best n", best[1], "acc", round(best[0], 3))
    ax.set_xticks(np.log2([1, 2, 4, 8, 16, 32, 64]))
    ax.set_xticklabels(["1", "2", "4", "8", "16", "32", "64"])
    ax.set_xlabel("thinking tokens per chain, $L$")
    ax.set_title(names[d], loc="left", fontsize=8.5)
axes[0].set_yticks(np.log2([1, 2, 4, 8, 16, 32]))
axes[0].set_yticklabels(["1", "2", "4", "8", "16", "32"])
axes[0].set_ylabel("chains sampled, $n$ (majority vote)")
bb = dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85)
for B, nn in [(16, 10), (64, 22), (256, 22)]:
    axes[0].text(np.log2(B / nn), np.log2(nn), f"{B}", color="#7a5a00", fontsize=7,
                 ha="center", va="center", bbox=bb, zorder=6)
cb = fig.colorbar(im, ax=axes, fraction=0.025, pad=0.02)
cb.set_label("accuracy", fontsize=8)
cb.ax.tick_params(labelsize=7)
lm.save(fig, __file__, "ch07_widedeep")
