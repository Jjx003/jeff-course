"""Chapter 1: the skip-gram softmax gradient and the negative-sampling noise.
 - ch01_pullpush: (a) 2-D geometry of the full-softmax gradient
                  u_c - sum_j p_j u_j for a toy 6-word vocabulary;
                  (b) p(c'|w) before and after one gradient step on v_w.
 - ch01_noise:    unigram distribution vs unigram^(3/4) for a few words of the
                  synthetic corpus of ch01_corpus.py.
All numbers are computed here."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np
import matplotlib.pyplot as plt
import lmstyle as lm
import ch01_corpus as C

lm.setup(accent="7B241C")


def softmax(z):
    z = z - z.max()
    e = np.exp(z)
    return e / e.sum()


def fig_pullpush():
    # toy context vectors u_j (rows) and a centre vector v_w
    names = ["crown", "throne", "the", "fur", "drive", "eat"]
    Uc = np.array([[1.6, 0.35], [0.35, 1.6], [0.25, -0.55],
                   [-1.4, 0.55], [0.55, -1.45], [-1.1, -1.0]])
    v = np.array([1.1, -0.25])
    obs = 1                                  # observed context: "throne"
    p = softmax(Uc @ v)
    ubar = p @ Uc
    g = Uc[obs] - ubar                       # gradient of log p(obs | w) wrt v
    eta = 0.6
    v2 = v + eta * g
    p2 = softmax(Uc @ v2)

    fig = plt.figure(figsize=(lm.WIDTHS["wide"], 2.9))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.25, 1], wspace=0.28)
    ax = fig.add_subplot(gs[0])
    ax.axhline(0, color="#E2E2E2", lw=0.6, zorder=0)
    ax.axvline(0, color="#E2E2E2", lw=0.6, zorder=0)
    for j, (nm, u) in enumerate(zip(names, Uc)):
        col = lm.ACCENT if j == obs else lm.GRAY
        ax.annotate("", xy=u, xytext=(0, 0),
                    arrowprops=dict(arrowstyle="-|>", color=col, lw=1.0 if j != obs else 1.5,
                                    shrinkA=0, shrinkB=0))
        off = {"crown": (3, -3), "throne": (-6, 5), "the": (-16, -8),
               "fur": (-22, 3), "drive": (4, -4), "eat": (-18, -9)}[nm]
        ax.annotate(rf"$\mathbf{{u}}_{{\mathrm{{{nm}}}}}$", u, xytext=off,
                    textcoords="offset points", fontsize=8, color=col)
        # pull (observed) / push (others) arrows act on v, so not drawn here
    ax.plot(*ubar, "D", ms=4.5, color=lm.PURPLE, zorder=5)
    lm.annotate(ax, r"$\bar{\mathbf{u}}=\sum_j p_j\mathbf{u}_j$", xy=ubar,
                xytext=(1.25, -0.95), color=lm.PURPLE)
    # centre vector and update
    ax.annotate("", xy=v, xytext=(0, 0),
                arrowprops=dict(arrowstyle="-|>", color=lm.BLUE, lw=1.6, shrinkA=0, shrinkB=0))
    ax.annotate(r"$\mathbf{v}_w$", 0.5 * v, xytext=(-2, -12), textcoords="offset points",
                fontsize=8.5, color=lm.BLUE)
    ax.annotate("", xy=v2, xytext=v,
                arrowprops=dict(arrowstyle="-|>", color=lm.CORAL, lw=1.6, shrinkA=0, shrinkB=0))
    ax.plot(*v2, "o", ms=3.5, color=lm.CORAL)
    lm.annotate(ax, r"$\mathbf{v}_w+\eta(\mathbf{u}_c-\bar{\mathbf{u}})$", xy=v2,
                xytext=(1.05, 1.45), color=lm.CORAL)
    # dashed: the gradient direction drawn from ubar to u_c
    ax.annotate("", xy=Uc[obs], xytext=ubar,
                arrowprops=dict(arrowstyle="-|>", color=lm.PURPLE, lw=0.8, ls=(0, (3, 2)),
                                shrinkA=2, shrinkB=2))
    ax.set_aspect("equal")
    ax.set_xlim(-1.75, 2.6); ax.set_ylim(-1.7, 1.95)
    ax.set_xticks([]); ax.set_yticks([])
    ax.spines["left"].set_visible(False); ax.spines["bottom"].set_visible(False)
    ax.set_title(r"(a) observed context: throne", fontsize=9, loc="left")

    ax = fig.add_subplot(gs[1])
    x = np.arange(len(names))
    ax.bar(x - 0.19, p, width=0.36, color="#CFC6C5", label="before")
    ax.bar(x + 0.19, p2, width=0.36, color=[lm.ACCENT if j == obs else lm.GRAY for j in x],
           label="after")
    for j in x:
        if max(p[j], p2[j]) < 0.06:
            continue
        ax.text(j + 0.19, p2[j] + 0.01, f"{p2[j]:.2f}", ha="center", fontsize=7,
                color=lm.ACCENT if j == obs else lm.GRAY)
        ax.text(j - 0.19, p[j] + 0.01, f"{p[j]:.2f}", ha="center", fontsize=7, color="#9C8F8E")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=35, ha="right", fontsize=7.5)
    ax.set_ylabel(r"$p(c'\,|\,w)$")
    ax.set_ylim(0, max(p.max(), p2.max()) * 1.18)
    ax.text(0.97, 0.97, "light: before the step\ndark: after", transform=ax.transAxes,
            ha="right", va="top", fontsize=7.5, color=lm.INK)
    ax.set_title("(b) predicted context distribution", fontsize=9, loc="left")
    lm.save(fig, __file__, "ch01_pullpush")
    return names, Uc, v, p, ubar, g, v2, p2


def fig_noise():
    S = C.corpus()
    words, idx, counts = C.vocab(S)
    uni = counts / counts.sum()
    sm = counts ** 0.75
    sm /= sm.sum()
    show = ["the", "he", "market", "crown", "doctor", "pupils"]
    fig, ax = lm.figure("text", aspect=0.42)
    x = np.arange(len(show))
    a = np.array([uni[idx[w]] for w in show])
    b = np.array([sm[idx[w]] for w in show])
    ax.bar(x - 0.19, a, width=0.36, color="#CFC6C5")
    ax.bar(x + 0.19, b, width=0.36, color=lm.ACCENT)
    ax.set_yscale("log")
    for j in x:
        ax.text(j + 0.19, b[j] * 1.15, rf"$\times{b[j]/a[j]:.2f}$", ha="center",
                fontsize=7, color=lm.ACCENT)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{w}" for w in show], fontsize=8)
    ax.set_ylabel("probability (log scale)")
    ax.set_ylim(a.min() * 0.5, 0.6)
    ax.text(0.99, 0.97, "light: unigram $P(c)$\n" r"dark: $P(c)^{3/4}/Z$", transform=ax.transAxes,
            ha="right", va="top", fontsize=7.5)
    lm.save(fig, __file__, "ch01_noise")
    return show, a, b


if __name__ == "__main__":
    out = fig_pullpush()
    np.set_printoptions(precision=3, suppress=True)
    for o in out:
        print(o)
    print(fig_noise())
