"""Chapter 7: the causal mask, step by step.

Scores come from one attention head with random (seeded) weights reading
"the cat sat on the mat" (d = 16).  Rows are queries, columns are keys.
  ch07_mask.pdf  (a) raw scaled scores; (b) the mask sets every score above
                 the diagonal to -inf; (c) after the row-wise softmax each row
                 is a probability distribution over the current and earlier
                 tokens only.
"""
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import lmstyle as lm  # noqa: E402

lm.setup(accent="7B241C")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

words = ["the", "cat", "sat", "on", "the", "mat"]
n, d = len(words), 16
rng = np.random.default_rng(3)
vocab = {w: rng.normal(0, 1, d) for w in sorted(set(words))}
X = np.array([vocab[w] for w in words]) + 0.3 * rng.normal(0, 1, (n, d))
Wq, Wk = rng.normal(0, 1 / np.sqrt(d), (d, d)), rng.normal(0, 1 / np.sqrt(d), (d, d))
S = (X @ Wq) @ (X @ Wk).T / np.sqrt(d)
mask = np.triu(np.ones((n, n), bool), 1)
Sm = np.where(mask, -np.inf, S)
A = np.exp(Sm - Sm.max(1, keepdims=True))
A /= A.sum(1, keepdims=True)
print(np.round(S, 2))
print(np.round(A, 2), A.sum(1))

div = lm.cmap("diverging")
seq = LinearSegmentedColormap.from_list("s", ["#FBF7F6", lm.ACCENT])
lim = np.abs(S).max()
fig, axes = plt.subplots(1, 3, figsize=(lm.WIDTHS["wide"], 2.55),
                         gridspec_kw=dict(wspace=0.12))
titles = ["(a) scores $\\mathbf{q}_t\\cdot\\mathbf{k}_s/\\sqrt{d_k}$",
          "(b) add the mask $\\mathbf{M}$", "(c) softmax along each row"]
for p, ax in enumerate(axes):
    for i in range(n):
        for j in range(n):
            if p == 2:
                col = seq(A[i, j] ** 0.8) if not mask[i, j] else "#F4F4F4"
                txt = "" if mask[i, j] else f"{A[i, j]:.2f}".lstrip("0")
                if not mask[i, j] and A[i, j] > 0.995:
                    txt = "1"
                tcol = "white" if (not mask[i, j] and A[i, j] > 0.5) else lm.INK
            elif p == 1 and mask[i, j]:
                col, txt, tcol = "#E6E6E6", "$-\\infty$", lm.GRAY
            else:
                col = div(0.5 + 0.5 * S[i, j] / lim)
                txt, tcol = f"{S[i, j] + 0.0:.1f}".replace("-0.0", "0.0"), lm.INK
            ax.add_patch(Rectangle((j, -i - 1), 1, 1, facecolor=col, edgecolor="white", lw=1))
            ax.text(j + 0.5, -i - 0.5, txt, ha="center", va="center", fontsize=7, color=tcol)
    if p == 1:
        px, py = [1], [0]
        for i in range(1, n):
            px += [i, i + 1]
            py += [-i, -i]
        ax.plot(px, py, color=lm.ACCENT, lw=1.4)
    ax.set_xlim(-0.05, n + 0.05)
    ax.set_ylim(-n - 1.0, 1.05)
    ax.set_aspect("equal")
    ax.axis("off")
    for j, w in enumerate(words):
        ax.text(j + 0.5, 0.18, w, ha="center", va="bottom", fontsize=7.5, rotation=0,
                color=lm.BLUE)
        if p == 0:
            ax.text(-0.12, -j - 0.5, w, ha="right", va="center", fontsize=7.5, color=lm.CORAL)
    ax.set_title(titles[p], loc="left", fontsize=8.5, pad=12)
axes[0].text(n / 2, -n - 0.35, "rows: query $t$;  columns: key $s$", fontsize=7.5,
             color=lm.GRAY, ha="center", va="top")
axes[1].text(n / 2, -n - 0.35, "no query may look to its right", fontsize=7.5,
             color=lm.ACCENT, ha="center", va="top", style="italic")
axes[2].text(n + 0.15, -n / 2, "each row\nsums to 1", rotation=90, ha="left", va="center",
             fontsize=7.5, color=lm.ACCENT, style="italic")
lm.save(fig, __file__, "ch07_mask")
