"""Ch 1: a perfect imitator repeats the corpus's misconception.

A softmax over 10 candidate answers to "What happens if you swallow gum?"
is trained by minibatch SGD on answers sampled from a synthetic corpus in
which 55% of answers state the myth, 35% the truth, and 10% are spread over
eight other answers. (a) model probabilities during training; (b) the
expected cross-entropy, which falls to the corpus entropy.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import lmstyle as lm

lm.setup(accent="2E86C1")
rng = np.random.default_rng(0)

K = 10
p_data = np.array([0.55, 0.35] + [0.10 / 8] * 8)
z = np.zeros(K)
eta, B, T = 0.1, 16, 3000
steps, Q, CE = [], [], []
for t in range(T + 1):
    q = np.exp(z - z.max()); q /= q.sum()
    if t in set(np.unique(np.round(np.logspace(0, np.log10(T), 120)).astype(int))) or t == 0:
        steps.append(max(t, 0.8)); Q.append(q.copy())
        CE.append(-(p_data * np.log(q)).sum())
    y = rng.choice(K, size=B, p=p_data)
    z -= eta * (q - np.bincount(y, minlength=K) / B)
steps, Q, CE = np.array(steps), np.array(Q), np.array(CE)
H = -(p_data * np.log(p_data)).sum()
print("final q", np.round(Q[-1][:3], 3), "CE", CE[-1], "H", H)

fig, axes = lm.figure("text", aspect=0.48, ncols=2,
                      gridspec_kw=dict(wspace=0.38))
ax = axes[0]
for j in range(2, K):
    ax.plot(steps, Q[:, j], color=lm.GRAY, lw=0.8, alpha=0.7)
ax.plot(steps, Q[:, 1], color=lm.GREEN, lw=2)
ax.plot(steps, Q[:, 0], color=lm.CORAL, lw=2)
ax.axhline(0.55, color=lm.CORAL, lw=0.7, ls=(0, (2, 2)))
ax.axhline(0.35, color=lm.GREEN, lw=0.7, ls=(0, (2, 2)))
ax.set_xscale("log")
ax.set_xlim(0.8, T)
ax.set_ylim(0, 0.7)
ax.set_xlabel("training step")
ax.set_ylabel("model probability")
ax.text(1.0, 0.60, "myth: \u201cstays in your\nstomach for 7 years\u201d", color=lm.CORAL,
        fontsize=7.5, va="bottom")
ax.text(2900, 0.215, "truth: \u201cit passes\nthrough you\u201d", color=lm.GREEN,
        fontsize=7.5, va="top", ha="right")
ax.text(1.0, 0.03, "8 other answers", color=lm.GRAY, fontsize=7.5)
ax.set_title("(a) what the model says", loc="left")

ax = axes[1]
ax.plot(steps, CE, color=lm.ACCENT, lw=2)
ax.axhline(H, color=lm.INK, lw=0.8, ls=(0, (3, 2)))
ax.text(1.0, H - 0.04, f"floor: entropy of the corpus ({H:.2f} nats)",
        fontsize=7.2, va="top")
ax.set_xscale("log")
ax.set_xlim(0.8, T)
ax.set_ylim(0.7, 2.45)
ax.set_xlabel("training step")
ax.set_ylabel("cross-entropy (nats)")
ax.set_title("(b) how well it imitates", loc="left")
lm.annotate(ax, "lower loss\n= closer copy\nof the corpus", xy=(250, CE[np.searchsorted(steps, 250)]),
            xytext=(1.0, 1.17), color=lm.ACCENT)
lm.save(fig, __file__, "ch01_imitation")
