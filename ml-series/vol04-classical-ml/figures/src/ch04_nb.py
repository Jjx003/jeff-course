"""Chapter 4: naive Bayes as a tally of evidence.
Toy spam data (invented counts, also in the text): word counts over a
five-word vocabulary in 4 spam and 4 ham emails, 16 words per class.
  spam: free 6, money 4, click 5, meeting 0, report 1
  ham:  free 1, money 2, click 1, meeting 6, report 6
Laplace smoothing: theta = (count + 1) / (16 + 5).
Word weight = log(theta_spam / theta_ham). Message: "free click meeting".
Figure: ch04_nb_evidence."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib.pyplot as plt
import lmstyle as lm

lm.setup(accent="A93226")

WORDS = ["free", "money", "click", "meeting", "report"]
SPAM = np.array([6, 4, 5, 0, 1])
HAM = np.array([1, 2, 1, 6, 6])


def fig_nb():
    ts = (SPAM + 1) / (SPAM.sum() + 5)
    th = (HAM + 1) / (HAM.sum() + 5)
    wv = np.log(ts / th)
    for wd, v in zip(WORDS, wv):
        print(f"{wd:8s} {v:+.3f}")
    fig, axs = plt.subplots(1, 2, figsize=(lm.WIDTHS["wide"], 2.15),
                            gridspec_kw=dict(wspace=0.45, width_ratios=[1, 1.15]))
    ax = axs[0]
    order = np.argsort(wv)
    ypos = np.arange(5)
    for i, j in enumerate(order):
        col = lm.CORAL if wv[j] > 0 else lm.BLUE
        ax.barh(i, wv[j], color=col, height=0.6, alpha=0.9)
        ax.text(wv[j] + (0.08 if wv[j] > 0 else -0.08), i, f"{wv[j]:+.2f}".replace("-", "$-$"),
                va="center", ha="left" if wv[j] > 0 else "right", fontsize=7.5, color="#444444")
    ax.set_yticks(ypos); ax.set_yticklabels([f"\u201c{WORDS[j]}\u201d" for j in order])
    ax.axvline(0, color=lm.INK, lw=0.8)
    ax.set_xlim(-2.8, 2.2)
    ax.set_xlabel("weight of evidence (nats)")
    ax.text(2.15, 4.45, "points to spam", ha="right", fontsize=7, color=lm.CORAL)
    ax.text(-2.75, -0.8, "points to ham", ha="left", fontsize=7, color=lm.BLUE)
    ax.set_ylim(-1.0, 4.7)
    ax.spines["left"].set_visible(False); ax.tick_params(axis="y", length=0)
    ax.set_title("(a) what each word is worth", fontsize=8.5, loc="left")

    ax = axs[1]
    steps = [("prior", 0.0), ("+ free", wv[0]), ("+ click", wv[2]), ("+ meeting", wv[3])]
    total = 0.0
    xs = []
    for i, (lab, d) in enumerate(steps):
        start = total
        total += d
        if i == 0:
            ax.plot([i - 0.3, i + 0.3], [0, 0], color=lm.GRAY, lw=2)
        else:
            col = lm.CORAL if d > 0 else lm.BLUE
            ax.bar(i, d, bottom=start, color=col, width=0.6, alpha=0.9)
            ax.text(i, max(start, total) + 0.1, f"{d:+.2f}".replace("-", "$-$"), ha="center",
                    fontsize=7.5, color="#444444")
        if i < len(steps) - 1:
            ax.plot([i + 0.3, i + 0.7], [total, total], color="#999999", lw=0.7, ls=":")
        xs.append(lab)
    ax.bar(4, total, color=lm.ACCENT, width=0.6)
    ax.text(4, total + 0.1, f"{total:+.2f}", ha="center", fontsize=7.5, color=lm.ACCENT)
    print("final log-odds", total, " p(spam) =", 1 / (1 + np.exp(-total)))
    ax.axhline(0, color=lm.INK, lw=0.7)
    ax.set_xticks(range(5)); ax.set_xticklabels(xs + ["total"], fontsize=7.5)
    ax.set_ylabel("log-odds of spam")
    ax.set_ylim(-0.4, 2.85)
    ax.text(4.0, 0.75, "$p(\\mathrm{spam})$\n$= \\sigma(0.41)$\n$= 0.6$", fontsize=7.5, ha="center", va="bottom",
            color=lm.ACCENT)
    ax.set_title("(b) the tally for \u201cfree click meeting\u201d", fontsize=8.5, loc="left")
    lm.save(fig, __file__, "ch04_nb_evidence")


if __name__ == "__main__":
    fig_nb()
