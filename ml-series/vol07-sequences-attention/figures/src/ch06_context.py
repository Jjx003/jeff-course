"""Chapter 6: plain self-attention turns a static word vector into a contextual one.

Toy two-dimensional embeddings (axis 1 ~ "finance", axis 2 ~ "nature"):
the = (0,0), river = (0,2), money = (2,0), bank = (1,1). Plain self-attention,
y_i = sum_j softmax_j(x_i . x_j) x_j, as in Example 6.1.

  ch06_context.pdf  the vector for "bank" in "the river bank" and in
                    "the money bank", with the weights it uses.
  ch06_weights.pdf  attention-weight matrices: (a) plain self-attention on
                    "the river bank"; (b) learned queries and keys on
                    "animal street it" (Example 6.2).
"""
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import lmstyle as lm  # noqa: E402

lm.setup(accent="7B241C")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Polygon  # noqa: E402


def softmax(s):
    e = np.exp(s - s.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


W = {"the": np.array([0.0, 0.0]), "river": np.array([0.0, 2.0]),
     "money": np.array([2.0, 0.0]), "bank": np.array([1.0, 1.0])}
sents = {"river": ["the", "river", "bank"], "money": ["the", "money", "bank"]}
col = {"river": lm.BLUE, "money": lm.GOLD}

fig, ax = lm.figure("text", aspect=0.66)
for key, words in sents.items():
    X = np.stack([W[w] for w in words])
    A = softmax(X @ X.T)
    Y = A @ X
    print(key, "weights for bank:", A[2].round(4), "-> y_bank =", Y[2].round(4))
    ax.add_patch(Polygon(X, closed=True, facecolor=col[key], alpha=0.10, edgecolor=col[key],
                         lw=0.6, ls="--"))
    for j in range(3):
        ax.plot([Y[2, 0], X[j, 0]], [Y[2, 1], X[j, 1]], color=col[key], lw=0.4 + 5 * A[2, j],
                alpha=0.45, solid_capstyle="butt", zorder=1)
    ax.annotate("", xy=Y[2], xytext=W["bank"],
                arrowprops=dict(arrowstyle="-|>", color=col[key], lw=1.6, shrinkA=4, shrinkB=1))
    ax.scatter(*Y[2], s=55, marker="D", color=col[key], edgecolor="white", lw=0.8, zorder=5)

for w, p in W.items():
    ax.scatter(*p, s=38, color=lm.INK if w != "bank" else lm.ACCENT, zorder=4)
lab = {"the": (-0.08, -0.17, "right", "the\n(0, 0)"), "river": (0.1, 0.0, "left", "river (0, 2)"),
       "money": (0.0, -0.22, "center", "money (2, 0)"), "bank": (0.1, 0.05, "left", "bank (1, 1)\nstatic vector")}
for w, (dx, dy, ha, t) in lab.items():
    ax.text(W[w][0] + dx, W[w][1] + dy, t, ha=ha, va="center", fontsize=8,
            color=lm.ACCENT if w == "bank" else lm.INK)
ax.text(0.62, 1.78, "bank in \u201cthe river bank\u201d\n(0.47, 1.40)", color=lm.BLUE, fontsize=8,
        ha="left", va="center")
ax.text(1.55, 0.30, "bank in \u201cthe money bank\u201d\n(1.40, 0.47)", color=lm.WARN, fontsize=8,
        ha="left", va="center")
ax.set_xlim(-0.45, 2.85)
ax.set_ylim(-0.4, 2.3)
ax.set_aspect("equal")
ax.set_xticks([0, 1, 2])
ax.set_yticks([0, 1, 2])
ax.set_xlabel("feature 1 (finance)")
ax.set_ylabel("feature 2 (nature)")
lm.save(fig, __file__, "ch06_context")

# ---------------------------------------------------------------- weights
Xp = np.stack([W[w] for w in sents["river"]])
Ap = softmax(Xp @ Xp.T)
Xf = np.array([[1, 1, 0], [1, 0, 0], [0, 0, 1.0]])          # noun, animate, pronoun
WQ = np.array([[0, 0], [0, 0], [1, 2.0]])
WK = np.array([[1, 0], [0, 1], [0, 0.0]])
Aq = softmax((Xf @ WQ) @ (Xf @ WK).T / np.sqrt(2))
print("plain weights\n", Ap.round(3), "\nQK weights\n", Aq.round(3))

fig, axs = plt.subplots(1, 2, figsize=(lm.WIDTHS["text"], 2.15), gridspec_kw=dict(wspace=0.55))
for ax, A, words, title in [(axs[0], Ap, sents["river"], "(a) plain: scores $\\mathbf{x}_i\\cdot\\mathbf{x}_j$"),
                            (axs[1], Aq, ["animal", "street", "it"],
                             "(b) learned: $\\mathbf{q}_i\\cdot\\mathbf{k}_j/\\sqrt{2}$")]:
    ax.imshow(A, cmap=lm.cmap(), vmin=0, vmax=1)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{A[i, j]:.2f}", ha="center", va="center", fontsize=8,
                    color="white" if A[i, j] > 0.55 else lm.INK)
    ax.set_xticks(range(3))
    ax.set_xticklabels(words, fontsize=8)
    ax.set_yticks(range(3))
    ax.set_yticklabels(words, fontsize=8)
    ax.xaxis.tick_top()
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_xlabel("attends to (key)", fontsize=8)
    ax.set_title(title, fontsize=8.5, pad=22)
axs[0].set_ylabel("query word", fontsize=8)
lm.save(fig, __file__, "ch06_weights")
