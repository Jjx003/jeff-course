"""Chapter 1: GloVe.
 - ch01_ratios: co-occurrence probabilities P(k|doctor), P(k|nurse) for a few
                probe words k, and their ratio (synthetic corpus of ch01_corpus.py).
 - ch01_glovef: the GloVe weighting function f(x) = min(1, (x/x_max)^alpha),
                with x_max = 100, alpha = 3/4 (margin figure)."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np
import matplotlib.pyplot as plt
import lmstyle as lm
import ch01_corpus as C

lm.setup(accent="7B241C")


def fig_ratios():
    S = C.corpus()
    words, idx, counts = C.vocab(S)
    X = C.cooccurrence(S, idx, window=4)
    probes = ["he", "she", "hospital", "the"]
    i, j = idx["doctor"], idx["nurse"]
    Pi = np.array([X[i, idx[k]] for k in probes]) / X[i].sum()
    Pj = np.array([X[j, idx[k]] for k in probes]) / X[j].sum()
    R = Pi / Pj
    fig = plt.figure(figsize=(lm.WIDTHS["text"]+0.6, 2.2))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.35, 1], wspace=0.3)
    ax = fig.add_subplot(gs[0])
    x = np.arange(len(probes))
    ax.bar(x - 0.19, Pi, width=0.36, color=lm.BLUE)
    ax.bar(x + 0.19, Pj, width=0.36, color=lm.CORAL)
    ax.set_xticks(x); ax.set_xticklabels(probes, fontsize=8)
    ax.set_ylabel("conditional probability")
    ax.text(0.30, 0.97, r"$P(k\,|\,\mathrm{doctor})$", color=lm.BLUE, ha="left",
            va="top", transform=ax.transAxes, fontsize=8)
    ax.text(0.30, 0.85, r"$P(k\,|\,\mathrm{nurse})$", color=lm.CORAL, ha="left",
            va="top", transform=ax.transAxes, fontsize=8)
    ax.set_title("(a) how often $k$ appears nearby", fontsize=9, loc="left")
    ax = fig.add_subplot(gs[1])
    cols = [lm.BLUE if r > 1.5 else (lm.CORAL if r < 1 / 1.5 else lm.GRAY) for r in R]
    ax.bar(x, np.log2(R), color=cols, width=0.6)
    ax.axhline(0, color="#999999", lw=0.6)
    for xx, r in zip(x, R):
        ax.text(xx, np.log2(r) + (0.15 if r >= 1 else -0.15), f"{r:.2f}", ha="center",
                va="bottom" if r >= 1 else "top", fontsize=7, color=lm.INK)
    ax.set_xticks(x); ax.set_xticklabels(probes, fontsize=8)
    ax.set_yticks([-2, -1, 0, 1, 2])
    ax.set_yticklabels(["1/4", "1/2", "1", "2", "4"])
    ax.set_ylim(-3.3, 3.3)
    ax.set_ylabel("ratio (log scale)")
    ax.set_title("(b) their ratio, doctor : nurse", fontsize=9, loc="left")
    lm.save(fig, __file__, "ch01_ratios")
    return list(zip(probes, Pi.round(4), Pj.round(4), R.round(2)))


def fig_glovef():
    x = np.linspace(0, 200, 801)
    f = np.minimum(1.0, (x / 100) ** 0.75)
    fig, ax = lm.figure("margin", aspect=0.75)
    ax.plot(x, f, color=lm.ACCENT, lw=1.6)
    ax.plot(x, np.minimum(1.0, x / 100), color=lm.GRAY, lw=0.8, ls=(0, (3, 2)))
    ax.set_xticks([0, 100, 200])
    ax.set_xticklabels(["0", r"$x_{\max}$", "200"], fontsize=7)
    ax.set_yticks([0, 0.5, 1]); ax.tick_params(labelsize=7)
    ax.set_xlabel("count $X_{ij}$", fontsize=7.5, labelpad=1)
    ax.set_ylabel("$f(X_{ij})$", fontsize=7.5, labelpad=1)
    ax.text(105, 0.55, r"$\alpha=1$", color=lm.GRAY, fontsize=7)
    ax.text(18, 0.78, r"$\alpha=\frac{3}{4}$", color=lm.ACCENT, fontsize=7.5)
    ax.set_ylim(0, 1.12)
    lm.save(fig, __file__, "ch01_glovef")


if __name__ == "__main__":
    print(fig_ratios())
    fig_glovef()
