"""Ch 1: prompting as choosing an author (toy mixture-of-authors model).

Toy numbers (the same as Example 1.1 in the chapter): five kinds of document
in which a trivia question appears, a prior over them, how likely each is to
answer correctly, and how likely each is to contain the framing text.
Panel (a): posterior over authors for four framings. Panel (b): resulting
chance of a correct answer / wrong answer / no answer.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import lmstyle as lm

lm.setup(accent="2E86C1")

authors = ["quiz sheet", "FAQ page", "forum thread", "assistant chat", "other"]
acol = [lm.GRAY, lm.GOLD, lm.PURPLE, lm.ACCENT, "#C9CCD1"]
prior = np.array([0.40, 0.25, 0.20, 0.05, 0.10])
# P(correct), P(wrong), P(no answer) for each author
beh = np.array([[0.04, 0.01, 0.95],
                [0.90, 0.05, 0.05],
                [0.25, 0.10, 0.65],
                [0.92, 0.03, 0.05],
                [0.15, 0.05, 0.80]])
header = np.array([0.001, 0.002, 0.002, 0.5, 0.001])
demos = np.array([1e-4, 1e-2, 1e-3, 0.3, 1e-4])
framings = [("bare question", np.ones(5)),
            ("Q: \u2026 A: format", np.array([0.3, 0.6, 0.05, 0.2, 0.02])),
            ("assistant header", header),
            ("header + 2 examples", header * demos)]

posts, outs = [], []
for _, lik in framings:
    post = prior * lik
    post /= post.sum()
    posts.append(post)
    outs.append(post @ beh)
posts, outs = np.array(posts), np.array(outs)

fig, axes = lm.figure("wide", aspect=0.36, ncols=2,
                      gridspec_kw=dict(wspace=0.08))
y = np.arange(len(framings))[::-1]
h = 0.62

ax = axes[0]
left = np.zeros(len(framings))
for k in range(5):
    ax.barh(y, posts[:, k], left=left, height=h, color=acol[k],
            edgecolor="white", linewidth=0.8)
    left += posts[:, k]
ax.set_yticks(y)
ax.set_yticklabels([f for f, _ in framings])
ax.set_xlim(0, 1)
ax.set_xticks([0, 0.5, 1])
ax.set_xlabel("posterior probability of each author")
ax.set_title("(a) who is writing?", loc="left")
ax.spines["left"].set_visible(False)
ax.tick_params(axis="y", length=0)
# direct labels on the top bar (bare question)
cum = np.concatenate([[0], np.cumsum(posts[0])])
for k, name in enumerate(authors):
    w = posts[0, k]
    if w >= 0.09:
        ax.text(cum[k] + w / 2, y[0], name.replace(" ", "\n"), ha="center",
                va="center", fontsize=7, color="white" if k != 4 else lm.INK)
ax.annotate("assistant\nchat", xy=(posts[0, :3].sum() + 0.025, y[0] + 0.30),
            xytext=(posts[0, :3].sum() + 0.025, y[0] + 0.82), ha="center",
            fontsize=7, color=lm.ACCENT, annotation_clip=False,
            arrowprops=dict(arrowstyle="-", color=lm.ACCENT, lw=0.6))
ax.set_ylim(-0.5, len(framings) - 0.5 + 0.55)

ax = axes[1]
ocol = [lm.GREEN, lm.CORAL, "#D5D8DC"]
oname = ["correct answer", "wrong answer", "no answer"]
left = np.zeros(len(framings))
for k in range(3):
    ax.barh(y, outs[:, k], left=left, height=h, color=ocol[k],
            edgecolor="white", linewidth=0.8)
    left += outs[:, k]
for i in range(len(framings)):
    ax.text(outs[i, 0] - 0.02, y[i], f"{outs[i, 0]:.2f}", ha="right",
            va="center", fontsize=7.5, color="white", fontweight="bold")
ax.axvline(beh[:, 0].max(), color=lm.INK, lw=0.9, ls=(0, (3, 2)))
ax.text(beh[:, 0].max() - 0.01, len(framings) - 0.5 + 0.42, "best author\nin the corpus",
        ha="right", va="center", fontsize=7.5, color=lm.INK)
ax.set_yticks([])
ax.set_xlim(0, 1)
ax.set_xticks([0, 0.5, 1])
ax.set_xlabel("probability of each outcome")
ax.set_title("(b) what comes out?", loc="left")
ax.spines["left"].set_visible(False)
ax.set_ylim(-0.5, len(framings) - 0.5 + 0.55)
# direct labels on the top bar
ax.text(0.02, y[0], "correct", ha="left", va="center", fontsize=7,
        color="white")
ax.text((outs[0, :2].sum() + 1) / 2, y[0], "no answer", ha="center",
        va="center", fontsize=7, color=lm.INK)
wx = outs[0, 0] + outs[0, 1] / 2
ax.annotate("wrong", xy=(wx, y[0] + 0.30), xytext=(wx, y[0] + 0.82),
            ha="center", fontsize=7, color=lm.CORAL, annotation_clip=False,
            arrowprops=dict(arrowstyle="-", color=lm.CORAL, lw=0.6))

lm.save(fig, __file__, "ch01_framing")
