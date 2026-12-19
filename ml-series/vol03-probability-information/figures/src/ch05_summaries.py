"""Chapter 5: summarizing a posterior.
Figures:
  ch05_summaries  a skewed posterior Beta(2, 20) (1 error in 20 test emails,
                  uniform prior) with mode, median, mean, and the 95%
                  equal-tailed and highest-density intervals
  ch05_losses     expected loss of reporting a single number a: RMS error
                  (minimized at the mean) and mean absolute error (at the
                  median)
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats, optimize
import lmstyle as lm

lm.setup(accent="1E8449")
A = lm.ACCENT
a, b = 2, 20
B = stats.beta(a, b)
mean, median, mode = B.mean(), B.median(), (a - 1) / (a + b - 2)
et = B.ppf([0.025, 0.975])
r = optimize.minimize_scalar(lambda p: B.ppf(p + 0.95) - B.ppf(p), bounds=(0, 0.05), method="bounded")
hpd = B.ppf([r.x, r.x + 0.95])


def fig_summaries():
    th = np.linspace(0, 0.45, 800)
    y = B.pdf(th)
    fig, ax = lm.figure("text", aspect=0.62)
    ax.fill_between(th, y, color=A, alpha=0.13, lw=0)
    # equal-tailed: shade the two 2.5% tails
    for lo, hi in [(0, et[0]), (et[1], 0.45)]:
        m = (th >= lo) & (th <= hi)
        ax.fill_between(th[m], y[m], color=lm.CORAL, alpha=0.35, lw=0)
    ax.plot(th, y, color=A, lw=2)
    for v, lab, c, dy in [(mode, "mode", lm.PURPLE, 0.0), (median, "median", lm.BLUE, 0.0), (mean, "mean", lm.INK, 0.0)]:
        ax.plot([v, v], [0, B.pdf(v)], color=c, lw=1.1, ls="--")
    ax.text(mode - 0.004, B.pdf(mode) + 0.3, f"mode\n{mode:.3f}", color=lm.PURPLE, fontsize=7.5, ha="right")
    ax.text(median + 0.002, B.pdf(median) + 0.45, f"median\n{median:.3f}", color=lm.BLUE, fontsize=7.5, ha="left")
    ax.text(mean + 0.006, B.pdf(mean) - 0.2, f"mean\n{mean:.3f}", color=lm.INK, fontsize=7.5, ha="left")
    # interval bars below the axis
    yb1, yb2 = -1.4, -2.6
    ax.plot(et, [yb1, yb1], color=lm.CORAL, lw=3, solid_capstyle="butt")
    ax.plot(hpd, [yb2, yb2], color=A, lw=3, solid_capstyle="butt")
    ax.text(et[1] + 0.008, yb1, f"95% equal-tailed  [{et[0]:.3f}, {et[1]:.3f}]", va="center", fontsize=7.5, color=lm.CORAL)
    ax.text(hpd[1] + 0.008, yb2, f"95% highest density  [{hpd[0]:.3f}, {hpd[1]:.3f}]", va="center", fontsize=7.5, color=A)
    level = B.pdf(hpd[1])
    ax.plot([hpd[0], hpd[1]], [level, level], color=A, lw=0.8, ls=":")
    lm.annotate(ax, "2.5% in\neach tail", xy=(0.27, 0.25), xytext=(0.31, 2.4), color=lm.CORAL)
    ax.axhline(0, color="#777777", lw=0.7)
    ax.set_ylim(-3.3, 10.2)
    ax.set_xlim(0, 0.45)
    ax.set_yticks([0, 2, 4, 6, 8])
    ax.set_xlabel(r"error rate $\theta$")
    ax.set_ylabel("posterior density")
    fig.tight_layout()
    lm.save(fig, __file__, "ch05_summaries")
    print("mean median mode", mean, median, mode, "ET", et, "HPD", hpd, "level", level, B.pdf(hpd[0]))


def fig_losses():
    acts = np.linspace(0, 0.3, 301)
    th = np.linspace(0, 1, 20001)
    w = B.pdf(th); w = w / w.sum()
    rms = np.array([np.sqrt((w * (th - x) ** 2).sum()) for x in acts])
    mae = np.array([(w * np.abs(th - x)).sum() for x in acts])
    fig, ax = lm.figure("text", aspect=0.55)
    ax.plot(acts, rms, color=lm.INK, lw=1.7)
    ax.plot(acts, mae, color=lm.BLUE, lw=1.7)
    i1, i2 = rms.argmin(), mae.argmin()
    ax.plot(acts[i1], rms[i1], "o", color=lm.INK, ms=4)
    ax.plot(acts[i2], mae[i2], "o", color=lm.BLUE, ms=4)
    ax.text(0.115, 0.175, "root expected squared error\n$\\sqrt{\\mathbb{E}[(\\theta-a)^2]}$", color=lm.INK, fontsize=7.6)
    ax.text(0.20, 0.045, "expected absolute error\n$\\mathbb{E}|\\theta-a|$", color=lm.BLUE, fontsize=7.6)
    lm.annotate(ax, f"minimum at the mean, {acts[i1]:.3f}", xy=(acts[i1], rms[i1]), xytext=(0.115, 0.012), color=lm.INK)
    lm.annotate(ax, f"minimum at the median, {acts[i2]:.3f}", xy=(acts[i2], mae[i2]), xytext=(0.005, 0.12), color=lm.BLUE)
    ax.set_xlim(0, 0.3); ax.set_ylim(0, 0.24)
    ax.set_xlabel("reported value $a$")
    ax.set_ylabel("expected error")
    fig.tight_layout()
    lm.save(fig, __file__, "ch05_losses")
    print("rms min", acts[i1], rms[i1], "mae min", acts[i2], mae[i2])


if __name__ == "__main__":
    fig_summaries()
    fig_losses()
