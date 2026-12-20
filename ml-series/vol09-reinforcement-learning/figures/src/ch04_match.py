"""Ch04 opening: a football match and its live win probability.

ch04_match : (a) Monte Carlo pulls every checkpoint's forecast towards the
             final result; (b) TD pulls each forecast towards the next one.

The win probabilities are exact under a simple model: each team scores as an
independent Poisson process with 1.35 goals per 90 minutes, so the goals
still to come are two independent Poisson counts. The goal times (23', 61',
88') are a made-up story.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
from math import exp, factorial
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch
import lmstyle as lm

lm.setup(accent="0E6251")
ACC = lm.ACCENT
LAM = 1.35
GOALS = [(23, "h"), (61, "a"), (88, "a")]


def pois(k, mu):
    return exp(-mu) * mu ** k / factorial(k)


def pwin(m, h, a):
    mu = LAM * max(90 - m, 0) / 90
    if mu == 0:
        return 1.0 if h > a else 0.0
    p = [pois(k, mu) for k in range(25)]
    return sum(p[x] * p[y] for x in range(25) for y in range(25) if h + x > a + y)


def score(m):
    h = sum(1 for t, s in GOALS if t <= m and s == "h")
    a = sum(1 for t, s in GOALS if t <= m and s == "a")
    return h, a


mins = np.linspace(0, 89.999, 1200)
curve = np.array([pwin(m, *score(m)) for m in mins])
# break the line at goals
for t, _ in GOALS:
    i = np.searchsorted(mins, t)
    mins = np.insert(mins, i, np.nan)
    curve = np.insert(curve, i, np.nan)
cps = [0, 15, 30, 45, 60, 75]
vals = [pwin(m, *score(m)) for m in cps] + [0.0]
for m, v in zip(cps + [90], vals):
    print(m, score(m), round(v, 3))

fig, axes = plt.subplots(2, 1, figsize=(lm.WIDTHS["text"], 3.15), sharex=True)
fig.subplots_adjust(hspace=0.5)
for k, ax in enumerate(axes):
    ax.plot(mins, curve, color="#B8BEC5", lw=1.1, zorder=1)
    for t, side in GOALS:
        ax.axvline(t, color="#E3E6EA", lw=0.8, zorder=0)
        ax.text(t, 1.03, "\u26bd" if False else ("home goal" if side == "h" else "away goal"),
                ha="center", va="bottom", fontsize=6.8,
                color=ACC if side == "h" else lm.CORAL)
    for i, (m, v) in enumerate(zip(cps, vals[:-1])):
        target = vals[-1] if k == 0 else vals[i + 1]
        col = lm.CORAL if k == 0 else ACC
        if abs(target - v) > 0.01:
            ax.add_patch(FancyArrowPatch((m + 1.2, v), (m + 1.2, target),
                                         arrowstyle="-|>", mutation_scale=7,
                                         color=col, lw=1.1, shrinkA=3, shrinkB=0,
                                         zorder=3, ))
        if k == 1:
            ax.plot([m + 1.2, cps[i + 1] if i + 1 < len(cps) else 90],
                    [target, target], color=col, lw=0.6, ls=(0, (2, 2)), zorder=2)
        ax.plot(m, v, "o", color=lm.INK, ms=3.6, zorder=4)
    ax.plot(90, 0.0, "s", color=lm.INK, ms=3.6, zorder=4, clip_on=False)
    ax.set_ylim(-0.04, 1.0)
    ax.set_yticks([0, 0.5, 1])
    ax.set_yticklabels(["0", "0.5", "1"])
    ax.set_ylabel("P(home win)")
    ax.set_xlim(-2, 93)
axes[0].set_title("(a) Monte Carlo: each forecast is pulled towards the final result",
                  loc="left", fontsize=8, color=lm.CORAL, pad=12)
axes[1].set_title("(b) TD: each forecast is pulled towards the next forecast",
                  loc="left", fontsize=8, color=ACC, pad=12)
axes[0].text(89, 0.09, "lost\n1\u20132", ha="right", fontsize=7, color=lm.INK)
lm.annotate(axes[1], "the lead at 30\u2032 was\ngenuinely good: barely\nchanged",
            (31.0, 0.64), (25, 0.06), color=ACC)
lm.annotate(axes[1], "blamed: the forecast\njust before the equaliser",
            (61.6, 0.50), (68, 0.40), color=ACC)
axes[1].set_xticks(cps + [90])
axes[1].set_xticklabels([f"{m}\u2032" for m in cps] + ["full\ntime"])
axes[1].set_xlabel("minute")
lm.save(fig, __file__, "ch04_match")
