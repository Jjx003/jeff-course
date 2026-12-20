"""Chapter 1: risk and empirical risk.
Running example: two classes, equally likely; x | y=0 ~ N(-1, 1) and
x | y=1 ~ N(+1, 1). Hypotheses are thresholds: predict 1 iff x > t.
True risk R(t) = 0.5 (1 - Phi(t + 1)) + 0.5 Phi(t - 1), minimised at t = 0.
Figures: ch01_threshold (the world and the risk as an area),
ch01_risk_landscape (empirical-risk curves for growing N),
ch01_constant_fit (squared vs absolute loss on five commute times)."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm
import lmstyle as lm

lm.setup(accent="A93226")

X0 = np.array([-1.8, -1.1, -0.2, 0.4])    # the 8-point sample used in the text
X1 = np.array([-0.6, 0.7, 1.3, 2.0])


def true_risk(t):
    return 0.5 * (1 - norm.cdf(t + 1)) + 0.5 * norm.cdf(t - 1)


def emp_risk(t, x, y):
    pred = (x[None, :] > np.asarray(t)[:, None]).astype(int)
    return (pred != y[None, :]).mean(1)


def fig_threshold():
    x = np.linspace(-4.2, 4.2, 600)
    p0 = 0.5 * norm.pdf(x, -1, 1); p1 = 0.5 * norm.pdf(x, 1, 1)
    t = 0.55
    fig, ax = lm.figure("text", aspect=0.56)
    ax.fill_between(x, 0, p0, where=x > t, color=lm.BLUE, alpha=0.35, lw=0)
    ax.fill_between(x, 0, p1, where=x <= t, color=lm.CORAL, alpha=0.35, lw=0)
    ax.plot(x, p0, color=lm.BLUE); ax.plot(x, p1, color=lm.CORAL)
    ax.axvline(t, color=lm.INK, lw=1.1)
    ax.axvline(0, color=lm.GRAY, lw=0.9, ls=(0, (3, 2)))
    ax.text(t + 0.08, 0.25, f"threshold $t={t}$:\npredict 1 to the right", fontsize=7.5, va="top")
    ax.text(-0.08, 0.25, "best threshold\n$t^\\star = 0$", fontsize=7.5, va="top", ha="right", color="#666666")
    ax.text(-2.75, 0.115, "$p(x, y{=}0)$", color=lm.BLUE, fontsize=8.5, ha="center")
    ax.text(2.75, 0.115, "$p(x, y{=}1)$", color=lm.CORAL, fontsize=8.5, ha="center")
    R = true_risk(t)
    print("R(0.55) =", R, " R(0) =", true_risk(0))
    ax.text(-4.1, 0.318, f"risk $R(t)$ = shaded area $\\approx {R:.3f}$", fontsize=8, va="top", color=lm.ACCENT)
    ax.text(-4.1, 0.293, "coral: class 1, called 0", fontsize=7.5, va="top", color=lm.CORAL)
    ax.text(-4.1, 0.271, "blue: class 0, called 1", fontsize=7.5, va="top", color=lm.BLUE)
    # the 8-point training sample as a rug
    ax.scatter(X0, np.full(4, -0.02), s=16, color=lm.BLUE, clip_on=False, zorder=5)
    ax.scatter(X1, np.full(4, -0.02), s=16, color=lm.CORAL, clip_on=False, zorder=5)
    ax.text(-4.1, -0.02, "our 8 examples", fontsize=7, va="center", ha="left", color="#555555")
    ax.tick_params(axis="x", pad=12)
    ax.set_xticks([-3, -2, -1, 0, 1, 2, 3])
    ax.set_ylim(-0.03, 0.32); ax.set_xlim(-4.2, 4.2)
    ax.spines["bottom"].set_position(("data", 0))
    ax.set_yticks([0, 0.1, 0.2]); ax.set_xlabel("$x$")
    ax.xaxis.set_label_coords(1.0, 0.02)
    lm.save(fig, __file__, "ch01_threshold")


def fig_landscape():
    t = np.linspace(-3, 3, 1201)
    Ns = [10, 50, 1000]
    rng = np.random.default_rng(5)
    fig, axs = plt.subplots(1, 3, figsize=(lm.WIDTHS["wide"], 2.2), sharey=True,
                            gridspec_kw=dict(wspace=0.08))
    tints = [lm.BLUE, lm.GREEN, lm.PURPLE, lm.GOLD, lm.GRAY]
    for ax, N in zip(axs, Ns):
        ax.plot(t, true_risk(t), color=lm.ACCENT, lw=2.2, zorder=4)
        for s, c in enumerate(tints):
            y = rng.integers(0, 2, N)
            x = np.where(y == 1, 1.0, -1.0) + rng.standard_normal(N)
            r = emp_risk(t, x, y)
            ax.plot(t, r, color=c, lw=0.8, alpha=0.85, drawstyle="steps-post")
            idx = np.flatnonzero(r == r.min()); tm = t[idx[len(idx) // 2]]
            ax.scatter([tm], [r.min()], s=12, color=c, zorder=5, edgecolor="white", lw=0.4)
        ax.set_title(f"$N = {N}$", fontsize=8.5, loc="left")
        ax.set_xlim(-3, 3); ax.set_ylim(0, 0.75)
        ax.set_xlabel("threshold $t$")
        ax.axvline(0, color=lm.GRAY, lw=0.6, ls=":")
    axs[0].set_ylabel("error rate")
    axs[0].set_yticks([0, 0.2, 0.4, 0.6]); axs[0].set_yticklabels(["0%", "20%", "40%", "60%"])
    axs[0].text(-2.9, 0.66, "true risk $R(t)$", color=lm.ACCENT, fontsize=8)
    axs[2].text(0, 0.60, "thin lines: empirical risk\nof one training set each", fontsize=7,
                ha="center", va="bottom", color="#555555")
    lm.save(fig, __file__, "ch01_risk_landscape")


def fig_constant():
    y = np.array([20, 22, 25, 24, 60.])
    c = np.linspace(14, 66, 800)
    sq = ((y[None] - c[:, None]) ** 2).mean(1)
    ab = np.abs(y[None] - c[:, None]).mean(1)
    fig, axs = plt.subplots(1, 2, figsize=(lm.WIDTHS["text"], 1.85), gridspec_kw=dict(wspace=0.35))
    for ax, v, name, best, col in ((axs[0], sq, "squared loss", y.mean(), lm.ACCENT),
                                   (axs[1], ab, "absolute loss", np.median(y), lm.BLUE)):
        ax.plot(c, v, color=col)
        vb = v[np.abs(c - best).argmin()]
        ax.scatter([best], [vb], s=18, color=col, zorder=5)
        ax.axvline(best, color=col, lw=0.7, ls=":")
        ax.scatter(y, np.zeros_like(y), s=14, color=lm.INK, marker="|", lw=1.2, clip_on=False, zorder=6)
        ax.set_xlim(14, 66); ax.set_ylim(0, v.max() * 1.05)
        ax.set_xlabel("constant prediction $c$ (minutes)")
        ax.set_title(f"({'a' if ax is axs[0] else 'b'}) {name}", fontsize=8.5, loc="left")
        lab = "mean" if ax is axs[0] else "median"
        ax.text(best + 1.5, v.max() * 0.80, f"{lab} = {best:g}", color=col, fontsize=7.5)
    axs[0].set_ylabel(r"$\hat{R}(c)$")
    lm.save(fig, __file__, "ch01_constant_fit")


if __name__ == "__main__":
    fig_threshold()
    fig_landscape()
    fig_constant()
