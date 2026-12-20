"""Chapter 4: decision theory on the Chapter 1 world.
World: p(y=0) = p(y=1) = 1/2, x | y=0 ~ N(-1, 1), x | y=1 ~ N(+1, 1).
Posterior p(y=1 | x) = sigmoid(2x). Bayes error Phi(-1) ~ 0.159.
Costs: a false alarm costs 1, a miss costs 10 -> predict 1 iff p(1|x) > 1/11,
i.e. x > -ln(10)/2 ~ -1.151.
Figure: ch04_bayes_decision (three panels: joint densities and Bayes regions;
the posterior with the two thresholds; expected cost vs threshold)."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm
import lmstyle as lm

lm.setup(accent="A93226")


def sigmoid(a):
    return 0.5 * (1 + np.tanh(0.5 * a))   # numerically safe form of 1/(1+e^-a)


def expected_cost(t, c_fp, c_fn):
    fp = 0.5 * (1 - norm.cdf(t + 1))   # class 0 lands right of t
    fn = 0.5 * norm.cdf(t - 1)         # class 1 lands left of t
    return c_fp * fp + c_fn * fn


def fig_decision():
    x = np.linspace(-4, 4, 800)
    p0 = 0.5 * norm.pdf(x, -1, 1)
    p1 = 0.5 * norm.pdf(x, 1, 1)
    t_cost = -np.log(10) / 2
    fig, axs = plt.subplots(1, 3, figsize=(lm.WIDTHS["wide"], 2.05),
                            gridspec_kw=dict(wspace=0.42, width_ratios=[1.15, 1.0, 1.0]))

    # (a) joint densities, regions, error area at the Bayes threshold
    ax = axs[0]
    ax.axvspan(-4, 0, color=lm.BLUE, alpha=0.06, lw=0)
    ax.axvspan(0, 4, color=lm.CORAL, alpha=0.06, lw=0)
    ax.fill_between(x, 0, np.minimum(p0, p1), color=lm.GRAY, alpha=0.45, lw=0)
    ax.plot(x, p0, color=lm.BLUE)
    ax.plot(x, p1, color=lm.CORAL)
    ax.axvline(0, color=lm.INK, lw=0.9)
    ax.text(-3.85, 0.268, "$p(x, y{=}0)$", color=lm.BLUE, fontsize=8, va="top")
    ax.text(3.85, 0.268, "$p(x, y{=}1)$", color=lm.CORAL, fontsize=8, va="top", ha="right")
    ax.text(-3.85, 0.3, "say 0", color=lm.BLUE, fontsize=7.5, va="top")
    ax.text(3.85, 0.3, "say 1", color=lm.CORAL, fontsize=7.5, va="top", ha="right")
    lm.annotate(ax, "Bayes error\n$\\approx 0.159$", (0.3, 0.045), (2.2, 0.15), color="#555555")
    ax.set_xlim(-4, 4); ax.set_ylim(0, 0.31)
    ax.set_yticks([0, 0.1, 0.2]); ax.set_xticks([-3, -1, 0, 1, 3])
    ax.set_xlabel("$x$")
    ax.set_title("(a) the world, split at $x = 0$", fontsize=8.5, loc="left")

    # (b) the posterior and two thresholds
    ax = axs[1]
    post = sigmoid(2 * x)
    ax.plot(x, post, color=lm.ACCENT, lw=2)
    ax.axhline(0.5, color=lm.GRAY, lw=0.7, ls=(0, (3, 2)))
    ax.axhline(1 / 11, color=lm.GOLD, lw=0.9, ls=(0, (3, 2)))
    ax.plot([0, 0], [0, 0.5], color=lm.INK, lw=0.8)
    ax.plot([t_cost, t_cost], [0, 1 / 11], color=lm.GOLD, lw=1.0)
    ax.scatter([0, t_cost], [0.5, 1 / 11], s=16, color=[lm.INK, lm.GOLD], zorder=5)
    ax.text(3.9, 0.53, "threshold $\\frac{1}{2}$", fontsize=7.5, ha="right", color="#555555")
    ax.text(3.9, 0.125, "threshold $\\frac{1}{11}$", fontsize=7.5, ha="right", color=lm.WARN)
    ax.text(-3.9, 0.93, "$p(y{=}1 \\mid x) = \\sigma(2x)$", fontsize=8, color=lm.ACCENT)
    ax.set_xlim(-4, 4); ax.set_ylim(0, 1.02)
    ax.set_yticks([0, 0.5, 1]); ax.set_xticks([-3, t_cost, 0, 3])
    ax.set_xticklabels(["$-3$", "$-1.15$", "$0$", "$3$"])
    ax.set_xlabel("$x$")
    ax.set_title("(b) the posterior", fontsize=8.5, loc="left")

    # (c) expected cost as a function of the threshold
    ax = axs[2]
    t = np.linspace(-3, 2, 600)
    c01 = expected_cost(t, 1, 1)
    c10 = expected_cost(t, 1, 10)
    ax.plot(t, c01, color=lm.INK, lw=1.4)
    ax.plot(t, c10, color=lm.GOLD, lw=1.8)
    for tt, cc, col in ((0, expected_cost(0, 1, 1), lm.INK),
                        (t_cost, expected_cost(t_cost, 1, 10), lm.GOLD)):
        ax.scatter([tt], [cc], s=16, color=col, zorder=5)
    ax.text(1.95, 0.5, "equal costs", fontsize=7.5, ha="right", color=lm.INK)
    ax.text(1.95, 1.62, "a miss costs 10", fontsize=7.5, ha="right", color=lm.WARN)
    print("cost at t=0 (1,10):", expected_cost(0, 1, 10), " at t*:", expected_cost(t_cost, 1, 10))
    ax.set_xlim(-3, 2); ax.set_ylim(0, 2.0)
    ax.set_xticks([-3, t_cost, 0, 2]); ax.set_xticklabels(["$-3$", "$-1.15$", "$0$", "$2$"])
    ax.set_xlabel("threshold $t$ (say 1 if $x > t$)")
    ax.set_ylabel("expected cost")
    ax.set_title("(c) what each threshold costs", fontsize=8.5, loc="left")
    lm.save(fig, __file__, "ch04_bayes_decision")


if __name__ == "__main__":
    fig_decision()
