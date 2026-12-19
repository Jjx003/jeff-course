"""Chapter 1: training skip-gram with negative sampling on the synthetic corpus.
 - ch01_training: small multiples of the word vectors during SGD (each panel
                  is its own 2-D PCA view of the unit-normalised vectors).
 - ch01_pmi:      learned dot products u_c . v_w against the value predicted by
                  the Levy-Goldberg analysis, log(#(w,c) / (k #(w) P_n(c))),
                  for embedding sizes d = 16 and d = 40.
The models are really trained here (NumPy SGD, seeded); runtime ~45 s."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np
import matplotlib.pyplot as plt
import lmstyle as lm
import ch01_corpus as C

lm.setup(accent="7B241C")
FAMCOL = {"people": lm.ACCENT, "animal": lm.GREEN, "food": lm.GOLD,
          "vehicle": lm.BLUE, "job": lm.PURPLE}

S = C.corpus()
words, idx, counts = C.vocab(S)
X = C.cooccurrence(S, idx, window=4)
K = 5


def pca2(M):
    E = M / np.linalg.norm(M, axis=1, keepdims=True)
    E = E - E.mean(0)
    _, _, vt = np.linalg.svd(E, full_matrices=False)
    return E @ vt[:2].T


def fig_training():
    snaps = [0, 100, 600, 3000, 36000]
    Vin, U, hist = C.train_sgns(S, idx, counts, snapshots=snaps)
    n_steps = int(np.ceil(len(C.pairs(S, idx)) / 128)) * 4
    content = [w for w in words if w in C.FAMILY]
    ids = [idx[w] for w in content]
    fig, axes = plt.subplots(1, len(snaps), figsize=(lm.WIDTHS["wide"], 1.75))
    for ax, st in zip(axes, snaps):
        Y = pca2(hist[st][ids])
        for w, (x, y) in zip(content, Y):
            ax.plot(x, y, "o", ms=2.6, color=FAMCOL[C.FAMILY[w]], alpha=0.85, mew=0)
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(True); sp.set_color("#DDDDDD"); sp.set_linewidth(0.6)
        frac = st * 128 / len(C.pairs(S, idx))
        lab = "start" if st == 0 else (f"{st:,} steps\n({frac:.2f} epochs)" if frac < 1
                                       else f"{st:,} steps\n({frac:.1f} epochs)")
        ax.set_title(lab, fontsize=7.5, color=lm.INK)
        ax.margins(0.12)
    for k, (fam, col) in enumerate(FAMCOL.items()):
        axes[-1].text(1.04, 0.95 - 0.2 * k, fam, color=col, fontsize=7,
                      transform=axes[-1].transAxes, va="top")
    fig.tight_layout(w_pad=0.6)
    lm.save(fig, __file__, "ch01_training")
    return Vin, U, n_steps


def target_matrix(power=0.75):
    Pn = counts ** power
    Pn = Pn / Pn.sum()
    with np.errstate(divide="ignore"):
        T = np.log(X / (K * X.sum(1, keepdims=True) * Pn[None, :]))
    return T


def fig_pmi(Vin16, U16):
    Vin40, U40, _ = C.train_sgns(S, idx, counts, dim=40, epochs=6)
    T = target_matrix()
    m = X > 5
    fig, axes = plt.subplots(1, 2, figsize=(lm.WIDTHS["wide"], 2.6), sharey=True)
    lo, hi = -3.9, 2.9
    stats = []
    for ax, (Vi, Uo, d) in zip(axes, [(Vin16, U16, 16), (Vin40, U40, 40)]):
        D = Vi @ Uo.T
        x, y = T[m], D[m]
        r = np.corrcoef(x, y)[0, 1]
        slope = np.polyfit(x, y, 1)[0]
        stats.append((d, r, slope, m.sum()))
        ax.plot([lo, hi], [lo, hi], color=lm.GRAY, lw=0.9, ls=(0, (4, 3)), zorder=1)
        ax.scatter(x, y, s=3, color=lm.ACCENT, alpha=0.25, lw=0, zorder=2)
        ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
        ax.set_aspect("equal")
        ax.set_xlabel("predicted optimum (shifted PMI)", fontsize=8.5)
        ax.set_title(f"({'a' if d == 16 else 'b'}) $d={d}$", fontsize=9, loc="left")
        ax.text(0.04, 0.96, f"correlation {r:.2f}", transform=ax.transAxes,
                fontsize=7.5, va="top", color=lm.INK)
    axes[0].set_ylabel(r"learned $\mathbf{u}_c\!\cdot\!\mathbf{v}_w$")
    lm.annotate(axes[1], "$y=x$", xy=(2.0, 2.0), xytext=(0.3, 2.4), color=lm.GRAY)
    fig.tight_layout(w_pad=1.5)
    lm.save(fig, __file__, "ch01_pmi")
    return stats


if __name__ == "__main__":
    Vin, U, n = fig_training()
    print("total steps", n)
    print(fig_pmi(Vin, U))
