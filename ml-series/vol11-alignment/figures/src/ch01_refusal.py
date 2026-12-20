"""Ch 1: the refusal trade-off (signal-detection toy).

A model scores each request for apparent risk s. Benign requests:
s ~ N(0, 1). Harmful requests: s ~ N(d, 1). It refuses when s > t.
(a) the two score distributions for d = 2.5 and t = 1.5.
(b) harmful-compliance rate vs over-refusal rate as t varies, for d = 2.5
and for a model with better judgement, d = 4.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
from scipy.stats import norm
import lmstyle as lm

lm.setup(accent="2E86C1")
d, t = 2.5, 1.5
fig, axes = lm.figure("text", aspect=0.5, ncols=2,
                      gridspec_kw=dict(wspace=0.35, width_ratios=[1.25, 1]))
ax = axes[0]
s = np.linspace(-5, 6.5, 700)
fb, fh = norm.pdf(s), norm.pdf(s, d)
ax.plot(s, fb, color=lm.GREEN, lw=1.8)
ax.plot(s, fh, color=lm.CORAL, lw=1.8)
ax.fill_between(s, fb, where=s > t, color=lm.GREEN, alpha=0.30, lw=0)
ax.fill_between(s, fh, where=s < t, color=lm.CORAL, alpha=0.30, lw=0)
ax.axvline(t, color=lm.INK, lw=0.9)
ax.text(t + 0.15, 0.60, "refuse \u2192", fontsize=7.5, va="top")
ax.text(t - 0.15, 0.60, "\u2190 answer", fontsize=7.5, va="top", ha="right")
ax.text(-0.25, 0.415, "benign\nrequests", color=lm.GREEN, fontsize=7.5, ha="center", va="bottom")
ax.text(2.85, 0.415, "harmful\nrequests", color=lm.CORAL, fontsize=7.5, ha="center", va="bottom")
lm.annotate(ax, "over-\nrefusals", xy=(1.9, 0.03), xytext=(4.3, 0.22),
            color=lm.GREEN)
lm.annotate(ax, "harmful\ncompliance", xy=(1.1, 0.06), xytext=(-4.95, 0.54),
            color=lm.CORAL)
ax.set_ylim(0, 0.62)
ax.set_xlim(-5, 6.5)
ax.set_xticks([-4, -2, 0, 2, 4, 6])
ax.set_yticks([])
ax.spines["left"].set_visible(False)
ax.set_xlabel("apparent risk score $s$")
ax.set_title("(a) one threshold", loc="left")

ax = axes[1]
ts = np.linspace(-4, 8, 400)
for dd, col, lab in [(2.5, lm.GRAY, "$d = 2.5$"), (4.0, lm.ACCENT, "$d = 4$")]:
    over, comply = 1 - norm.cdf(ts), norm.cdf(ts - dd)
    ax.plot(over, comply, color=col, lw=2)
ax.scatter(1 - norm.cdf(1.5), norm.cdf(1.5 - 2.5), s=22, color=lm.INK,
           zorder=3, edgecolor="white", linewidth=0.6)
lm.annotate(ax, "$t = 1.5$, as in (a)", xy=(1 - norm.cdf(1.5), norm.cdf(-1.0)),
            xytext=(0.12, 0.42))
ax.text(0.21, 0.085, "$d = 2.5$", color=lm.GRAY, fontsize=8)
lm.annotate(ax, "$d = 4$: better\njudgement", xy=(0.02, 0.02), xytext=(0.21, 0.26),
            color=lm.ACCENT)
ax.set_xlim(0, 0.4)
ax.set_ylim(0, 0.6)
ax.set_xticks([0, 0.2, 0.4])
ax.set_yticks([0, 0.2, 0.4, 0.6])
ax.set_xlabel("benign requests refused")
ax.set_ylabel("harmful requests answered")
ax.set_title("(b) every threshold", loc="left")
lm.save(fig, __file__, "ch01_refusal")
print(1 - norm.cdf(1.5), norm.cdf(-1))
