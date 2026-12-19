"""Chapter 5: PageRank by power iteration on a five-page toy web.

Produces
  ch05_pagerank.pdf   (a) each page's probability, round by round, starting
                      from the uniform guess; (b) distance to the steady state
                      on a log scale, against the predicted rate |lambda_2|^k.
The web (links): A->B,C  B->C  C->A  D->C,E  E->A,B,D.  Damping d = 0.85.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import lmstyle as lm
import matplotlib.pyplot as plt

lm.setup(accent="1A5276")

NAMES = "ABCDE"
LINKS = {"A": "BC", "B": "C", "C": "A", "D": "CE", "E": "ABD"}
COLORS = {"A": lm.BLUE, "B": lm.GREEN, "C": lm.CORAL, "D": lm.PURPLE, "E": lm.GOLD}


def google_matrix(d=0.85):
    n = len(NAMES)
    M = np.zeros((n, n))
    for src, outs in LINKS.items():
        for t in outs:
            M[NAMES.index(t), NAMES.index(src)] = 1.0 / len(outs)
    return d * M + (1 - d) / n * np.ones((n, n)), M


def main():
    G, M = google_matrix()
    w, U = np.linalg.eig(G)
    i = np.argmin(abs(w - 1))
    pi = np.real(U[:, i]); pi = pi / pi.sum()
    lam2 = sorted(abs(w))[-2]
    print("steady state", dict(zip(NAMES, pi.round(4))), "|lambda2| =", round(lam2, 4))

    K = 30
    P = [np.full(5, 0.2)]
    for _ in range(K):
        P.append(G @ P[-1])
    P = np.array(P)
    err = np.abs(P - pi).sum(axis=1)

    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(lm.WIDTHS["wide"], 2.4),
                                  gridspec_kw=dict(width_ratios=[1.15, 1]))
    plt.subplots_adjust(left=0.08, right=0.98, bottom=0.2, top=0.88, wspace=0.42)
    ks = np.arange(K + 1)
    show = 15
    for j, name in enumerate(NAMES):
        ax.plot(ks[:show + 1], P[:show + 1, j], "o-", color=COLORS[name], ms=2.6, lw=1.3)
        ax.axhline(pi[j], color=COLORS[name], lw=0.5, ls=":", alpha=0.8)
    # direct labels at the right edge, nudged apart where curves are close
    offs = {"A": -0.012, "C": 0.012, "B": 0.0, "D": -0.012, "E": 0.012}
    for j, name in enumerate(NAMES):
        ax.text(show + 0.4, pi[j] + offs[name], f"{name}  {pi[j]:.3f}", color=COLORS[name],
                fontsize=8, va="center")
    ax.set_xlim(0, show + 3.6); ax.set_ylim(0, 0.42)
    ax.set_xticks([0, 5, 10, 15])
    ax.set_xlabel("round $k$")
    ax.set_ylabel("probability of being on the page")
    ax.set_title("(a) the random surfer, round by round", fontsize=8.5, loc="left", pad=4)
    lm.annotate(ax, "every page starts at 0.2", xy=(0.15, 0.205), xytext=(4.5, 0.265), color=lm.GRAY)

    ok = err > 1e-15
    ax2.semilogy(ks[ok], err[ok], "o-", color=lm.ACCENT, ms=2.6, lw=1.3)
    ax2.semilogy(ks, err[0] * lam2 ** ks, color=lm.GRAY, lw=1.0, ls=(0, (4, 2)))
    ax2.text(17, err[0] * lam2 ** 17 * 14, rf"$|\lambda_2|^k = {lam2:.2f}^k$", color=lm.GRAY,
             fontsize=8, rotation=-31, ha="center")
    ax2.set_xlim(0, K); ax2.set_ylim(1e-8, 1)
    ax2.set_xlabel("round $k$")
    ax2.set_ylabel(r"distance to steady state")
    ax2.set_title("(b) the error shrinks geometrically", fontsize=8.5, loc="left", pad=4)
    lm.save(fig, __file__, "ch05_pagerank")


if __name__ == "__main__":
    main()
