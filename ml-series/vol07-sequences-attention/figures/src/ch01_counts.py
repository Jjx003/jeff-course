"""Chapter 1: counting contexts.
 - ch01_cooc: raw window co-occurrence counts vs PPMI for a few words of the
              synthetic corpus (the "the" column dominates raw counts).
 - ch01_svd:  (a) singular values of the PPMI matrix, (b) the words placed by
              the leading singular directions (truncated SVD, then PCA to 2-D).
Everything is computed here from the synthetic corpus of ch01_corpus.py."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np
import matplotlib.pyplot as plt
import lmstyle as lm
import ch01_corpus as C

lm.setup(accent="7B241C")

S = C.corpus()
words, idx, counts = C.vocab(S)
X = C.cooccurrence(S, idx, window=4)
P, PMI = C.ppmi(X)

FAMCOL = {"people": lm.ACCENT, "animal": lm.GREEN, "food": lm.GOLD,
          "vehicle": lm.BLUE, "job": lm.PURPLE}


def fig_cooc():
    rows = ["king", "queen", "man", "woman", "cat", "dog", "bread", "car"]
    cols = ["the", "a", "he", "she", "crown", "palace", "village",
            "fur", "pet", "eat", "drive"]
    R = np.array([[X[idx[r], idx[c]] for c in cols] for r in rows])
    Q = np.array([[P[idx[r], idx[c]] for c in cols] for r in rows])
    fig, axes = plt.subplots(1, 2, figsize=(lm.WIDTHS["wide"], 2.9))
    for ax, M, title, fmt in [(axes[0], R, "(a) raw counts", "{:.0f}"),
                              (axes[1], Q, "(b) positive PMI", "{:.1f}")]:
        ax.imshow(M, cmap=lm.cmap(), aspect="auto", vmin=0, vmax=M.max())
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                v = M[i, j]
                if v >= 0.05:
                    ax.text(j, i, fmt.format(v), ha="center", va="center",
                            fontsize=6.6,
                            color="white" if v > 0.55 * M.max() else lm.INK)
        ax.set_xticks(range(len(cols)))
        ax.set_xticklabels(cols, rotation=55, ha="right", fontsize=7.5)
        ax.set_yticks(range(len(rows)))
        ax.set_yticklabels(rows, fontsize=8)
        ax.tick_params(length=0)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_title(title, fontsize=9, color=lm.INK, loc="left")
    axes[1].set_yticklabels([])
    fig.text(0.29, -0.06, "context word $c$", ha="center", fontsize=8.5)
    fig.text(0.74, -0.06, "context word $c$", ha="center", fontsize=8.5)
    fig.tight_layout(w_pad=0.8)
    lm.save(fig, __file__, "ch01_cooc")


SIMWORDS = ["king", "queen", "prince", "princess", "man", "woman", "boy", "girl",
            "doctor", "nurse", "engineer", "teacher",
            "cat", "dog", "horse", "cow", "bread", "rice", "apple",
            "car", "bus", "train", "bank"]


def fig_svd():
    U, s, Vt = np.linalg.svd(P)
    d = 16
    W = U[:, :d] * s[:d]                       # word vectors from truncated SVD
    ids = [idx[w] for w in SIMWORDS]
    E = W[ids] / np.linalg.norm(W[ids], axis=1, keepdims=True)
    Sim = E @ E.T

    fig = plt.figure(figsize=(lm.WIDTHS["wide"], 3.1))
    gs = fig.add_gridspec(1, 2, width_ratios=[1, 1.45], wspace=0.32)
    ax = fig.add_subplot(gs[0])
    n = 40
    ax.bar(np.arange(1, n + 1), s[:n], color=[lm.ACCENT if i < d else "#D9C9C7"
                                              for i in range(n)], width=0.75)
    ax.set_xlabel("index $i$ of singular value")
    ax.set_ylabel(r"singular value $\sigma_i$")
    ax.set_xlim(0, n + 1)
    ax.text(d + 1.5, s[d] + 0.25 * s[0], f"kept: first {d}", color=lm.ACCENT, fontsize=8)
    ax.text(0.98, 0.98, f"({len(words)} singular\nvalues in all)", transform=ax.transAxes,
            ha="right", va="top", fontsize=7.5, color=lm.GRAY)
    ax.set_title("(a) spectrum of the PPMI matrix", fontsize=9, loc="left")

    ax = fig.add_subplot(gs[1])
    im = ax.imshow(Sim, cmap=lm.cmap("diverging"), vmin=-1, vmax=1)
    ax.set_xticks(range(len(SIMWORDS)))
    ax.set_xticklabels(SIMWORDS, rotation=90, fontsize=6.3)
    ax.set_yticks(range(len(SIMWORDS)))
    ax.set_yticklabels(SIMWORDS, fontsize=6.3)
    for lab in ax.get_xticklabels() + ax.get_yticklabels():
        lab.set_color(FAMCOL.get(C.FAMILY.get(lab.get_text()), lm.CORAL))
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    # family blocks
    for a, b in [(0, 8), (8, 12), (12, 16), (16, 19), (19, 22)]:
        ax.add_patch(plt.Rectangle((a - 0.5, a - 0.5), b - a, b - a, fill=False,
                                   ec=lm.INK, lw=0.6))
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03, ticks=[-1, 0, 1])
    cb.ax.tick_params(labelsize=7)
    cb.outline.set_visible(False)
    cb.set_label("cosine similarity", fontsize=7.5)
    ax.set_title("(b) cosine similarity of 16-d SVD vectors", fontsize=9, loc="left")
    lm.save(fig, __file__, "ch01_svd")


if __name__ == "__main__":
    fig_cooc()
    fig_svd()
