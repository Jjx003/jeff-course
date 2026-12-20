"""Ch 1: the post-training pipeline in miniature.

One prompt, six kinds of response. (a) A toy base-model distribution.
(b) "SFT": five full-batch gradient steps (step size 1) of cross-entropy on
demonstrations that are 25% "correct but curt" and 75% "correct and
helpful", starting from the base logits. (c, d) "RL": exact gradient ascent
on E[r] - beta * KL(pi || pi_SFT) over the six logits, for two values of beta,
with toy reward-model scores r.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import lmstyle as lm

lm.setup(accent="2E86C1")

labels = ["asks more questions", "rambles off-topic", "wrong (repeats myth)",
          "correct but curt", "correct and helpful", "rude"]
base = np.array([0.30, 0.17, 0.20, 0.15, 0.10, 0.08])
r = np.array([-1.0, -0.6, -1.5, 0.6, 1.6, -2.5])
demo = np.array([0, 0, 0, 0.25, 0.75, 0])


def softmax(z):
    e = np.exp(z - z.max())
    return e / e.sum()


def entropy(p):
    p = p[p > 0]
    return -(p * np.log(p)).sum()


def kl(p, q):
    return (p * np.log(p / q)).sum()


z = np.log(base)
for _ in range(5):
    z -= 1.0 * (softmax(z) - demo)
sft = softmax(z)


def rl(beta, ref, steps=6000, eta=0.5):
    z = np.log(ref).copy()
    for _ in range(steps):
        p = softmax(z)
        g = r - beta * (np.log(p / ref) + 1)      # dJ/dp
        z += eta * p * (g - p @ g)                # chain rule through softmax
    return softmax(z)


rl_gentle, rl_strong = rl(2.0, sft), rl(0.5, sft)
dists = [base, sft, rl_gentle, rl_strong]
titles = ["(a) base model", "(b) after SFT",
          r"(c) after RL, $\beta = 2$", r"(d) after RL, $\beta = 0.5$"]
for d, t in zip(dists, titles):
    print(t, np.round(d, 3), "H=%.2f" % entropy(d), "Er=%.2f" % (d @ r),
          "KL_sft=%.2f" % kl(d, sft))

cols = [lm.GRAY, lm.GRAY, lm.CORAL, lm.GREEN, lm.ACCENT, lm.CORAL]
fig, axes = lm.figure("wide", aspect=0.32, ncols=4, sharey=True,
                      gridspec_kw=dict(wspace=0.12))
y = np.arange(6)[::-1]
for k, (ax, d, t) in enumerate(zip(axes, dists, titles)):
    ax.barh(y, d, color=cols, height=0.68)
    for yi, v in zip(y, d):
        if v >= 0.005:
            ax.text(v + 0.02, yi, f"{v:.2f}", va="center", fontsize=7)
    ax.set_xlim(0, 1.15)
    ax.set_xticks([0, 0.5, 1])
    ax.set_xticklabels(["0", ".5", "1"])
    ax.set_title(t, loc="left", fontsize=8.5)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel(f"probability\n\nentropy {entropy(d):.2f} nats\nmean reward " + f"{d @ r:+.2f}".replace("-", "\u2212"),
                  fontsize=7.3, linespacing=1.25)
axes[0].set_yticks(y)
axes[0].set_yticklabels([f"{l}  (" + f"{ri:+.1f}".replace("-", "\u2212") + ")" for l, ri in zip(labels, r)],
                        fontsize=7.5)
axes[0].set_ylim(-0.6, 5.6)
axes[0].text(-0.04, 6.05, "response type (reward)", ha="right", va="center",
             fontsize=7.5, color=lm.GRAY, transform=axes[0].transData)
lm.save(fig, __file__, "ch01_pipeline")
