"""Chapter 7, opening hook: self-attention cannot tell word order.

One causal-free self-attention head (d = 8, random weights, seeded) reads
"dog bites man" and "man bites dog".
  ch07_permute.pdf  (a) without positions: each word's output vector is
                    identical in both sentences, only the rows are shuffled;
                    (b) with sinusoidal position vectors added to the input:
                    the outputs now differ.
"""
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import lmstyle as lm  # noqa: E402

lm.setup(accent="7B241C")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

d = 8
rng = np.random.default_rng(7)
emb = {w: rng.normal(0, 1, d) for w in ["dog", "bites", "man"]}
Wq, Wk, Wv = (rng.normal(0, 1 / np.sqrt(d), (d, d)) for _ in range(3))


def pe(n, d):
    t = np.arange(n)[:, None]
    i = np.arange(d // 2)[None]
    w = 10000 ** (-2 * i / d)
    P = np.zeros((n, d))
    P[:, 0::2] = np.sin(t * w)
    P[:, 1::2] = np.cos(t * w)
    return P


def attend(words, pos):
    X = np.array([emb[w] for w in words])
    if pos:
        X = X + pe(len(words), d)
    Q, K, V = X @ Wq, X @ Wk, X @ Wv
    S = Q @ K.T / np.sqrt(d)
    A = np.exp(S - S.max(1, keepdims=True))
    A /= A.sum(1, keepdims=True)
    return A @ V


s1 = ["dog", "bites", "man"]
s2 = ["man", "bites", "dog"]
outs = {}
for pos in (False, True):
    o1, o2 = attend(s1, pos), attend(s2, pos)
    outs[pos] = (o1, o2)
    for w in s1:
        diff = np.abs(o1[s1.index(w)] - o2[s2.index(w)]).max()
        print(f"pos={pos} {w:6s} max|diff| = {diff:.2e}")

vmax = max(np.abs(o).max() for p in outs.values() for o in p)
cm = lm.cmap("diverging")
wcol = {"dog": lm.BLUE, "bites": lm.GRAY, "man": lm.CORAL}

fig, axes = plt.subplots(1, 2, figsize=(lm.WIDTHS["wide"], 2.25),
                         gridspec_kw=dict(wspace=0.08))
cw, ch = 0.16, 0.42   # cell size
gap = 2.45            # horizontal distance between the two sentences' strips
for ax, pos in zip(axes, (False, True)):
    o1, o2 = outs[pos]
    vmax = max(np.abs(o1).max(), np.abs(o2).max())
    for col, (sent, O) in enumerate(((s1, o1), (s2, o2))):
        x0 = col * gap
        for r, w in enumerate(sent):
            y0 = -r * 0.62
            for j in range(d):
                ax.add_patch(Rectangle((x0 + j * cw, y0), cw, ch,
                                       facecolor=cm(0.5 + 0.5 * O[r, j] / vmax),
                                       edgecolor="white", lw=0.6))
            if col == 0:
                ax.text(x0 - 0.08, y0 + ch / 2, w, ha="right", va="center",
                        fontsize=8.5, color=wcol[w], weight="bold")
            else:
                ax.text(x0 + d * cw + 0.08, y0 + ch / 2, w, ha="left", va="center",
                        fontsize=8.5, color=wcol[w], weight="bold")
    # connect same words
    for w in s1:
        r1, r2 = s1.index(w), s2.index(w)
        diff = np.abs(o1[r1] - o2[r2]).max()
        ya, yb = -r1 * 0.62 + ch / 2, -r2 * 0.62 + ch / 2
        ax.plot([d * cw + 0.05, gap - 0.05], [ya, yb], color=wcol[w], lw=1.0,
                ls="-" if not pos else (0, (2, 2)), alpha=0.85)
    ax.text(0.5 * d * cw, 0.62, "“" + " ".join(s1) + "”", ha="center", fontsize=8.5)
    ax.text(gap + 0.5 * d * cw, 0.62, "“" + " ".join(s2) + "”", ha="center", fontsize=8.5)
    if not pos:
        note = "each word's output is identical\n(rows merely swapped places)"
    else:
        note = "with positions added, “dog” the biter\nand “dog” the bitten now differ"
    ax.text(gap / 2 + d * cw / 2, -1.72, note, ha="center", va="top", fontsize=8,
            style="italic", color=lm.ACCENT)
    ax.set_xlim(-0.75, gap + d * cw + 0.75)
    ax.set_ylim(-2.3, 0.85)
    ax.set_aspect("equal")
    ax.axis("off")
axes[0].set_title("(a) attention alone", loc="left", fontsize=9)
axes[1].set_title("(b) attention + position vectors", loc="left", fontsize=9)
lm.save(fig, __file__, "ch07_permute")
