"""Chapter 8: comparing two models on one test set with the bootstrap.
Same synthetic data and resampling as the chapter's code listing (seed 0):
two scorers share a per-example 'difficulty', so their errors are correlated.
(a) bootstrap distributions of each AUC separately; (b) of the paired
difference."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib.pyplot as plt
import lmstyle as lm

lm.setup(accent="A93226")


def auc(s, y):
    pos, neg = s[y == 1], s[y == 0]
    return (pos[:, None] > neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean()


def fig_bootstrap():
    rng = np.random.default_rng(0)
    n = 300
    y = rng.integers(0, 2, n)
    hard = rng.normal(size=n)
    sA = 1.4 * y + hard + 0.5 * rng.normal(size=n)
    sB = 1.25 * y + hard + 0.5 * rng.normal(size=n)
    A, B, Dd = [], [], []
    for _ in range(2000):
        i = rng.integers(0, n, n)
        a, b = auc(sA[i], y[i]), auc(sB[i], y[i])
        A.append(a); B.append(b); Dd.append(a - b)
    A, B, Dd = map(np.array, (A, B, Dd))
    ia, ib, idd = (np.percentile(v, [2.5, 97.5]) for v in (A, B, Dd))
    print("AUC A %.3f %s, B %.3f %s, diff %s" % (auc(sA, y), ia, auc(sB, y), ib, idd))
    print("corr of bootstrap AUCs", np.corrcoef(A, B)[0, 1], "sd A, B, diff", A.std(), B.std(), Dd.std())

    fig, axs = plt.subplots(1, 2, figsize=(lm.WIDTHS["wide"], 2.35),
                            gridspec_kw=dict(wspace=0.25))
    ax = axs[0]
    bins = np.linspace(0.73, 0.94, 50)
    ax.hist(B, bins=bins, color=lm.BLUE, alpha=0.45, lw=0)
    ax.hist(A, bins=bins, color=lm.ACCENT, alpha=0.45, lw=0)
    ymax = ax.get_ylim()[1]
    for (lo, hi), c, yy, nm, v in [(ia, lm.ACCENT, -0.08, "A", auc(sA, y)), (ib, lm.BLUE, -0.16, "B", auc(sB, y))]:
        ax.plot([lo, hi], [yy * ymax] * 2, color=c, lw=2.2, solid_capstyle="butt", clip_on=False)
        ax.scatter([v], [yy * ymax], color=c, s=14, zorder=5, clip_on=False)
    ax.text(0.905, 0.62 * ymax, "model A", color=lm.ACCENT, fontsize=8)
    ax.text(0.733, 0.62 * ymax, "model B", color=lm.BLUE, fontsize=8)
    ax.axvspan(ia[0], ib[1], color=lm.GOLD, alpha=0.12, lw=0)
    ax.text((ia[0] + ib[1]) / 2, 0.95 * ymax, "intervals\noverlap", ha="center", va="top", fontsize=7.5,
            color=lm.WARN)
    ax.set_ylim(-0.2 * ymax, ymax); ax.set_xlim(0.73, 0.94)
    ax.set_yticks([]); ax.spines["left"].set_visible(False)
    ax.set_xlabel("AUC on a resampled test set")
    ax.set_title("(a) each model on its own", fontsize=8.5, loc="left")

    ax = axs[1]
    bins = np.linspace(-0.065, 0.145, 50)   # same width as panel (a)
    ax.hist(Dd, bins=bins, color=lm.PURPLE, alpha=0.55, lw=0)
    ymax = ax.get_ylim()[1]
    ax.axvline(0, color=lm.INK, lw=0.9, ls=":")
    ax.plot(idd, [-0.08 * ymax] * 2, color=lm.PURPLE, lw=2.2, solid_capstyle="butt", clip_on=False)
    ax.scatter([auc(sA, y) - auc(sB, y)], [-0.08 * ymax], color=lm.PURPLE, s=14, zorder=5, clip_on=False)
    ax.text(idd.mean(), -0.17 * ymax, "95%% interval [%.3f, %.3f]" % tuple(idd), ha="center", fontsize=7.5,
            color=lm.PURPLE, va="center")
    ax.text(-0.004, 0.9 * ymax, "no\ndifference", fontsize=7.5, color=lm.INK, va="top", ha="right")
    ax.set_ylim(-0.22 * ymax, ymax); ax.set_xlim(-0.065, 0.145)
    ax.set_yticks([]); ax.spines["left"].set_visible(False)
    ax.set_xlabel("AUC of A minus AUC of B, same resampled examples")
    ax.set_title("(b) the paired difference", fontsize=8.5, loc="left")
    lm.save(fig, __file__, "ch08_bootstrap")


if __name__ == "__main__":
    fig_bootstrap()
