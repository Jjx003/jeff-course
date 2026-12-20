"""Chapter 7: mutual information.
Figure:
  ch07_mi_tables - three joint distributions of X and Y (four values each)
                   with identical uniform marginals: independent, a noisy
                   copy, and an exact copy. Mutual information computed
                   exactly from the tables."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib.pyplot as plt
import lmstyle as lm

lm.setup(accent="1E8449")
A = lm.ACCENT


def H(p):
    p = np.asarray(p, float).ravel()
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())


def MI(J):
    return H(J.sum(1)) + H(J.sum(0)) - H(J)


def tables():
    K = 4
    indep = np.full((K, K), 1 / 16)
    eps = 0.3
    noisy = np.full((K, K), eps / (K - 1) / K)
    np.fill_diagonal(noisy, (1 - eps) / K)
    perm = np.zeros((K, K))
    for i, j in enumerate([2, 0, 3, 1]):
        perm[i, j] = 1 / 4
    return [("(a) independent", indep), ("(b) noisy copy", noisy), ("(c) exact copy", perm)]


def fig_mi_tables():
    T = tables()
    fig, axs = plt.subplots(1, 3, figsize=(lm.WIDTHS["text"], 2.15), gridspec_kw=dict(wspace=0.12))
    for ax, (name, J) in zip(axs, T):
        ax.imshow(J, cmap=lm.cmap(), vmin=0, vmax=0.25, origin="upper")
        for i in range(4):
            for j in range(4):
                v = J[i, j]
                txt = "0" if v == 0 else ("1/16" if abs(v - 1 / 16) < 1e-12 else f"{v:.3f}".lstrip("0"))
                ax.text(j, i, txt, ha="center", va="center", fontsize=7.2 if v > 0 else 7.5,
                        color="white" if v > 0.12 else "#555555")
        ax.set_xticks(range(4)); ax.set_yticks(range(4))
        ax.set_xticklabels([1, 2, 3, 4], fontsize=7.5); ax.set_yticklabels([1, 2, 3, 4], fontsize=7.5)
        ax.tick_params(length=0, pad=1.5)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_xlabel("$y$", labelpad=1)
        I = MI(J)
        ax.set_title(name + "\n" + f"$I(X;Y) = {abs(I):.2f}$ bits", fontsize=8, loc="left", pad=3)
    axs[0].set_ylabel("$x$", labelpad=1)
    lm.save(fig, __file__, "ch07_mi_tables")
    for name, J in T:
        print(name, "I", MI(J), "H(X)", H(J.sum(1)), "H(X|Y)", H(J) - H(J.sum(0)))


if __name__ == "__main__":
    fig_mi_tables()
