"""Chapter 8: metrics beyond accuracy.
ch08_roc: binormal scores (negatives N(0,1), positives N(1.5,1)); a threshold
  turns them into TPR/FPR; sweeping it traces the ROC curve (exact formulas).
ch08_aucgrid: the 10-example worked example; ROC staircase on the grid of
  (negative, positive) pairs, so the area is the fraction of correctly
  ordered pairs.
ch08_prevalence: same scorer at prevalence 50%, 10%, 1%: expected counts and
  precision-recall curves (exact formulas)."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm
import lmstyle as lm

lm.setup(accent="A93226")
MU = 1.5


def fig_roc():
    fig, axs = plt.subplots(1, 2, figsize=(lm.WIDTHS["wide"], 2.55),
                            gridspec_kw=dict(wspace=0.3, width_ratios=[1.35, 1]))
    ax = axs[0]
    s = np.linspace(-3.5, 5.6, 600)
    t = 1.0
    fn, fp = norm.pdf(s), norm.pdf(s, MU)
    ax.plot(s, fn, color=lm.BLUE, lw=1.6)
    ax.plot(s, fp, color=lm.ACCENT, lw=1.6)
    ax.fill_between(s, fp, where=s > t, color=lm.ACCENT, alpha=0.25, lw=0)
    ax.fill_between(s, fn, where=s > t, color=lm.BLUE, alpha=0.35, lw=0, hatch="////", edgecolor="white")
    ax.axvline(t, color=lm.INK, lw=1.0)
    ax.text(t + 0.08, 0.455, "threshold $t$\npredict 1 $\\rightarrow$", fontsize=7.5, va="top")
    ax.text(-1.9, 0.36, "negatives\n($y=0$)", color=lm.BLUE, fontsize=8, ha="center")
    ax.text(3.85, 0.32, "positives\n($y=1$)", color=lm.ACCENT, fontsize=8, ha="center")
    tpr, fpr = 1 - norm.cdf(t - MU), 1 - norm.cdf(t)
    lm.annotate(ax, "TPR = %.2f\n(positives\ncaught)" % tpr, (2.0, 0.2), (3.3, 0.15), color=lm.ACCENT)
    lm.annotate(ax, "FPR = %.2f\n(false alarms)" % fpr, (1.3, 0.06), (-3.45, 0.215), color=lm.BLUE)
    ax.set_xlim(-3.5, 5.6); ax.set_ylim(0, 0.47)
    ax.set_yticks([]); ax.set_xlabel("classifier score $s(\\mathbf{x})$")
    ax.set_title("(a) one threshold, two rates", fontsize=8.5, loc="left")

    ax = axs[1]
    ts = np.linspace(-5, 7, 800)
    TPR, FPR = 1 - norm.cdf(ts - MU), 1 - norm.cdf(ts)
    ax.fill_between(FPR, TPR, color=lm.ACCENT, alpha=0.08, lw=0)
    ax.plot(FPR, TPR, color=lm.ACCENT, lw=1.8)
    ax.plot([0, 1], [0, 1], color=lm.GRAY, lw=0.9, ls=(0, (4, 2)))
    for tt, off in [(2.0, (0.04, -0.07)), (1.0, (0.04, -0.07)), (0.0, (0.03, -0.09))]:
        x, y = 1 - norm.cdf(tt), 1 - norm.cdf(tt - MU)
        ax.scatter(x, y, s=22, color=lm.INK, zorder=5)
        ax.text(x + off[0], y + off[1], "$t=%g$" % tt, fontsize=7.5)
    auc = norm.cdf(MU / np.sqrt(2))
    print("AUC", auc, "TPR/FPR at 1:", tpr, fpr)
    ax.text(0.55, 0.32, "AUC = %.2f" % auc, color=lm.ACCENT, fontsize=8.5)
    ax.text(0.62, 0.52, "random\nguessing", color=lm.GRAY, fontsize=7.5, rotation=0)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.02); ax.set_aspect("equal")
    ax.set_xlabel("false positive rate"); ax.set_ylabel("true positive rate")
    ax.set_title("(b) sweep $t$: the ROC curve", fontsize=8.5, loc="left")
    lm.save(fig, __file__, "ch08_roc")


def fig_aucgrid():
    pos = np.array([0.9, 0.8, 0.55, 0.4])
    neg = np.array([0.7, 0.5, 0.35, 0.3, 0.2, 0.1])
    P, Nn = len(pos), len(neg)
    allv = np.sort(np.concatenate([pos, neg]))[::-1]
    pts = [(0, 0)]
    tp = fp = 0
    for v in allv:
        if v in pos: tp += 1
        else: fp += 1
        pts.append((fp, tp))
    pts = np.array(pts)
    fig, ax = lm.figure("text", aspect=0.6)
    good = 0
    for i, nv in enumerate(np.sort(neg)[::-1]):
        for j, pv in enumerate(np.sort(pos)[::-1]):
            ok = pv > nv
            good += ok
            ax.add_patch(plt.Rectangle((i, j), 1, 1, facecolor=lm.ACCENT if ok else "white",
                                       alpha=0.2 if ok else 1, edgecolor="none", zorder=1))
    for i in range(Nn + 1):
        ax.plot([i, i], [0, P], color="#C8C8C8", lw=0.6, zorder=2)
    for j in range(P + 1):
        ax.plot([0, Nn], [j, j], color="#C8C8C8", lw=0.6, zorder=2)
    print("pairs correct", good, "of", P * Nn, "=", good / (P * Nn))
    ax.plot(pts[:, 0], pts[:, 1], color=lm.ACCENT, lw=2.2, zorder=4, clip_on=False,
            solid_joinstyle="miter")
    ax.scatter(pts[:, 0], pts[:, 1], s=12, color=lm.ACCENT, zorder=5, clip_on=False)
    ax.set_xticks(np.arange(Nn) + 0.5)
    ax.set_xticklabels(["%.2g" % v for v in np.sort(neg)[::-1]], color=lm.BLUE)
    ax.set_yticks(np.arange(P) + 0.5)
    ax.set_yticklabels(["%.2g" % v for v in np.sort(pos)[::-1]], color=lm.ACCENT)
    ax.tick_params(length=0)
    ax.set_xlabel("negatives in order of score: each step right is a false positive")
    ax.set_ylabel("positives: each\nstep up is a hit", fontsize=8.5)
    ax.set_xlim(0, Nn); ax.set_ylim(0, P); ax.set_aspect("equal")
    lm.annotate(ax, "negative 0.7 outscores\npositive 0.55: a white cell", (0.5, 2.5), (2.3, 2.75),
                color="#444444")
    ax.text(3.0, 1.0, "%d of %d pairs ordered correctly\nAUC $= %d/%d = %.3f$"
            % (good, P * Nn, good, P * Nn, good / (P * Nn)),
            fontsize=8.5, color=lm.ACCENT, ha="center", va="center")
    for sp in ax.spines.values():
        sp.set_visible(False)
    lm.save(fig, __file__, "ch08_aucgrid")


def fig_prevalence():
    fig, axs = plt.subplots(1, 2, figsize=(lm.WIDTHS["wide"], 2.5),
                            gridspec_kw=dict(wspace=0.32, width_ratios=[1.3, 1]))
    ax = axs[0]
    s = np.linspace(-3.5, 5.5, 700)
    pi, n, t = 0.01, 10000, 2.0
    cn, cp = n * (1 - pi) * norm.pdf(s), n * pi * norm.pdf(s, MU)
    ax.plot(s, cn, color=lm.BLUE, lw=1.6)
    ax.plot(s, cp, color=lm.ACCENT, lw=1.6)
    ax.fill_between(s, cn, where=s > t, color=lm.BLUE, alpha=0.35, lw=0)
    ax.fill_between(s, cp, where=s > t, color=lm.ACCENT, alpha=0.5, lw=0)
    ax.axvline(t, color=lm.INK, lw=1.0)
    TP = n * pi * (1 - norm.cdf(t - MU)); FP = n * (1 - pi) * (1 - norm.cdf(t))
    print("pi=1%%, t=2: TP %.1f FP %.1f precision %.3f; at pi=50%%: %.3f" %
          (TP, FP, TP / (TP + FP), (1 - norm.cdf(t - MU)) / ((1 - norm.cdf(t - MU)) + (1 - norm.cdf(t)))))
    ax.text(-1.0, 3300, "9,900 negatives", color=lm.BLUE, fontsize=8, ha="center")
    lm.annotate(ax, "100 positives", (1.6, 45), (2.6, 1500), color=lm.ACCENT)
    lm.annotate(ax, "right of $t$: %d false\nalarms, %d true positives" % (round(FP), round(TP)),
                (2.3, 120), (2.2, 3050), color=lm.INK)
    ax.set_xlim(-3.5, 5.5); ax.set_ylim(0, 4200)
    ax.set_yticks([]); ax.set_xlabel("classifier score")
    ax.set_ylabel("expected count")
    ax.set_title("(a) 10,000 cases at 1% prevalence", fontsize=8.5, loc="left")

    ax = axs[1]
    ts = np.linspace(-5, 8, 1500)
    TPR, FPR = 1 - norm.cdf(ts - MU), 1 - norm.cdf(ts)
    for p, c, ly in [(0.5, lm.ACCENT, 0.925), (0.1, lm.PURPLE, 0.62), (0.01, lm.GOLD, 0.2)]:
        prec = p * TPR / (p * TPR + (1 - p) * FPR)
        ax.plot(TPR, prec, color=c, lw=1.7)
        ax.axhline(p, color=c, lw=0.6, ls=":")
        ax.text({0.5: 0.5, 0.1: 0.45, 0.01: 0.3}[p], ly, "prevalence %g%%" % (100 * p), color=c, fontsize=7.8, ha="left")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.02); ax.set_aspect("equal")
    ax.set_xlabel("recall (true positive rate)"); ax.set_ylabel("precision")
    ax.set_title("(b) same scorer, three PR curves", fontsize=8.5, loc="left")
    lm.save(fig, __file__, "ch08_prevalence")


if __name__ == "__main__":
    fig_roc()
    fig_aucgrid()
    fig_prevalence()
