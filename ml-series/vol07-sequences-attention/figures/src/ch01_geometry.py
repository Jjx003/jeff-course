"""Chapter 1: what the geometry of trained skip-gram vectors holds.
 - ch01_analogy: (a), (b) the eight "people" words seen along the average
                 gender, royalty and age difference directions, with the
                 analogy arrows; (c) the one vector for "bank" sits between
                 the money words and the river words.
 - ch01_debias:  occupation words before and after "neutralising" (projecting
                 out) the gender direction.
Uses the standard SGNS model of ch01_corpus.py (synthetic corpus; the skew in
pronouns for the occupation words was designed into the corpus)."""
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
Vin, U, _ = C.train_sgns(S, idx, counts)
E = C.unit(Vin)


def vec(w):
    return E[idx[w]]


def direction(pairs):
    d = sum(vec(a) - vec(b) for a, b in pairs)
    return d / np.linalg.norm(d)


G = direction([("woman", "man"), ("queen", "king"), ("girl", "boy"), ("princess", "prince")])
R = direction([("king", "man"), ("queen", "woman"), ("prince", "boy"), ("princess", "girl")])
A = direction([("boy", "man"), ("girl", "woman"), ("prince", "king"), ("princess", "queen")])


def gram(a, b):
    b = b - (b @ a) * a
    return b / np.linalg.norm(b)


def panel(ax, xdir, ydir, pairs_x, pairs_y, xlabel, ylabel, title, show_t=False):
    ydir = gram(xdir, ydir)
    P = {w: np.array([vec(w) @ xdir, vec(w) @ ydir]) for w in C.PEOPLE}
    for a, b in pairs_x:
        ax.annotate("", xy=P[b], xytext=P[a], arrowprops=dict(
            arrowstyle="-|>", color=lm.CORAL, lw=1.1, shrinkA=4, shrinkB=4))
    for a, b in pairs_y:
        ax.annotate("", xy=P[b], xytext=P[a], arrowprops=dict(
            arrowstyle="-|>", color=lm.GOLD, lw=1.1, shrinkA=4, shrinkB=4))
    for w, p in P.items():
        ax.plot(*p, "o", ms=4.2, color=lm.ACCENT, zorder=5)
        ax.annotate(w, p, xytext=(0, 6), textcoords="offset points", ha="center",
                    fontsize=7.5, color=lm.INK, zorder=6)
    if show_t:
        t = vec("king") - vec("man") + vec("woman")
        pt = np.array([t @ xdir, t @ ydir])
        ax.plot(*pt, "o", ms=11, mfc="none", mec=lm.PURPLE, mew=0.9,
                zorder=4, ls="none")
        ax.plot(*pt, "x", ms=4, color=lm.PURPLE, zorder=4, mew=0.9)
        lm.annotate(ax, r"king$-$man$+$woman", xy=pt, xytext=(pt[0] - 0.22, pt[1] - 0.32),
                    color=lm.PURPLE)
    ax.set_xlabel(xlabel, fontsize=8)
    ax.set_ylabel(ylabel, fontsize=8)
    ax.set_title(title, fontsize=9, loc="left")
    ax.tick_params(labelsize=7)
    ax.margins(0.22)
    return P


def fig_analogy():
    fig = plt.figure(figsize=(lm.WIDTHS["wide"], 2.75))
    ax = fig.add_subplot(1, 2, 1, projection="3d")
    # orthonormal frame built from the three average difference directions
    g = G
    r = gram(g, R)
    a = A - (A @ g) * g - (A @ r) * r
    a /= np.linalg.norm(a)
    P = {w: np.array([vec(w) @ g, vec(w) @ r, vec(w) @ a]) for w in C.PEOPLE}
    edges_g = [("man", "woman"), ("king", "queen"), ("boy", "girl"), ("prince", "princess")]
    edges_o = [("man", "king"), ("woman", "queen"), ("boy", "prince"), ("girl", "princess"),
               ("man", "boy"), ("woman", "girl"), ("king", "prince"), ("queen", "princess")]
    for u, v in edges_o:
        ax.plot(*zip(P[u], P[v]), color="#C9C3C2", lw=0.8)
    for u, v in edges_g:
        ax.plot(*zip(P[u], P[v]), color=lm.CORAL, lw=1.6)
    for w, p in P.items():
        ax.scatter(*p, s=16, color=lm.ACCENT, depthshade=False)
        ax.text(p[0] + (0.04 if p[0] > 0 else -0.04), p[1], p[2] + 0.05, w, fontsize=7.5,
                ha="left" if p[0] > 0 else "right", color=lm.INK)
    t = vec("king") - vec("man") + vec("woman")
    pt = np.array([t @ g, t @ r, t @ a])
    ax.scatter(*pt, s=60, facecolors="none", edgecolors=lm.PURPLE, linewidths=0.9,
               depthshade=False)
    ax.text(pt[0] + 0.05, pt[1], pt[2] - 0.17, r"king$-$man$+$woman", fontsize=7,
            color=lm.PURPLE)
    ax.set_xlabel("gender", fontsize=7.5, labelpad=-10)
    ax.set_ylabel("royalty", fontsize=7.5, labelpad=-10)
    ax.set_zlabel("age", fontsize=7.5, labelpad=-11)
    ax.set_xticklabels([]); ax.set_yticklabels([]); ax.set_zticklabels([])
    ax.view_init(elev=18, azim=-58)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.set_facecolor((0.97, 0.97, 0.97, 1.0))
        axis.pane.set_edgecolor("#DDDDDD")
        axis._axinfo["grid"]["color"] = (0.9, 0.9, 0.9, 1)
        axis._axinfo["grid"]["linewidth"] = 0.4
    ax.set_title("(a) the eight people words", fontsize=9, loc="left", y=0.98)

    # (b) bank between two senses
    ax = fig.add_subplot(1, 2, 2)
    money = ["money", "loan", "account", "deposit", "cash"]
    river = ["river", "water", "shore", "fishing", "muddy"]
    mc = E[[idx[w] for w in money]].mean(0); mc /= np.linalg.norm(mc)
    rc = E[[idx[w] for w in river]].mean(0); rc /= np.linalg.norm(rc)
    others = ["cat", "king", "bread", "car", "market", "field", "doctor", "the"]
    for w in money + river + others + ["bank"]:
        x, y = vec(w) @ mc, vec(w) @ rc
        col = lm.BLUE if w in money else (lm.GREEN if w in river else
                                          (lm.CORAL if w == "bank" else lm.GRAY))
        ax.plot(x, y, "o", ms=5.5 if w == "bank" else 3.2, color=col, zorder=5)
        if w in others + ["bank"]:
            off = {"bank": (-26, -3), "cat": (4, 1), "king": (4, -5), "market": (4, -3),
                   "field": (4, -2), "bread": (4, 1), "car": (-14, 3), "doctor": (-30, -3),
                   "the": (4, -2)}[w]
            ax.annotate(w, (x, y), xytext=off, textcoords="offset points",
                        fontsize=7.5, color=col)
    ax.text(0.99, 0.6, "money words", color=lm.BLUE, fontsize=7.5, ha="right")
    ax.text(0.64, 1.0, "river words", color=lm.GREEN, fontsize=7.5, ha="right", va="center")
    ax.plot([0, 1.05], [0, 1.05], color="#E6E6E6", lw=0.7, zorder=0)
    ax.set_xlabel("cosine similarity to the money words", fontsize=8)
    ax.set_ylabel("cosine similarity to the river words", fontsize=8)
    ax.set_xlim(-0.05, 1.08); ax.set_ylim(-0.05, 1.08)
    ax.set_aspect("equal")
    ax.set_xticks([0, 0.5, 1]); ax.set_yticks([0, 0.5, 1]); ax.tick_params(labelsize=7)
    ax.set_title("(b) one vector, two senses", fontsize=9, loc="left")
    fig.subplots_adjust(wspace=0.15, left=0.0, right=0.98)
    lm.save(fig, __file__, "ch01_analogy")
    return P, pt


JOBS = ["doctor", "nurse", "engineer", "teacher", "chef"]


def fig_debias():
    # One row per occupation, sorted by the P(he) designed into the corpus.
    # Filled dot: gender coordinate e.g as learned; hollow dot at 0: after
    # neutralising (eq. ch01-neutralise). Man/woman shown as reference lines.
    jobs = sorted(JOBS, key=lambda w: -C.JOBS[w][0])
    fig, ax = lm.figure("text", aspect=0.46)
    gm, gw = vec("man") @ G, vec("woman") @ G
    for xr, nm in [(gm, "man"), (gw, "woman")]:
        ax.axvline(xr, color=lm.ACCENT, lw=0.8, ls=(0, (3, 2)), zorder=0)
        ax.text(xr, len(jobs) - 0.2, nm, color=lm.ACCENT, fontsize=7.5,
                ha="center", va="center",
                bbox=dict(boxstyle="square,pad=0.15", fc="white", ec="none"))
    ax.axvline(0, color="#CCCCCC", lw=0.8, zorder=0)
    pts = {"man": gm, "woman": gw}
    for r, w in enumerate(jobs):
        y = len(jobs) - 1 - r
        x = vec(w) @ G
        pts[w] = x
        ax.annotate("", xy=(0, y), xytext=(x, y), arrowprops=dict(
            arrowstyle="-|>", color=lm.PURPLE, lw=0.8, ls=(0, (2, 1.5)),
            shrinkA=3.5, shrinkB=3.5))
        ax.plot(x, y, "o", ms=5, color=lm.PURPLE, zorder=5)
        ax.plot(0, y, "o", ms=5, mfc="white", mec=lm.PURPLE, mew=1.0, zorder=5)
    ax.set_yticks(range(len(jobs)))
    ax.set_yticklabels([f"{w}  (he {100*C.JOBS[w][0]:.0f}%)" for w in reversed(jobs)],
                       fontsize=7.5)
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(-0.6, len(jobs) + 0.15)
    ax.set_xlim(-0.45, 0.45)
    ax.set_xticks([-0.4, -0.2, 0, 0.2, 0.4]); ax.tick_params(axis="x", labelsize=7)
    ax.set_xlabel(r"gender coordinate $\mathbf{e}\cdot\mathbf{g}$"
                  "   (negative: like man/boy;  positive: like woman/girl)", fontsize=8)
    ax.spines["left"].set_visible(False)
    ax.text(0.04, len(jobs) - 1, "filled: as learned\nhollow: after neutralising",
            fontsize=7.5, color=lm.PURPLE, ha="left", va="center")
    lm.save(fig, __file__, "ch01_debias")
    return {w: round(float(v), 3) for w, v in pts.items()}


if __name__ == "__main__":
    fig_analogy()
    print(fig_debias())
    d = lambda a, b: vec(a) - vec(b)
    cs = lambda x, y: x @ y / np.linalg.norm(x) / np.linalg.norm(y)
    print("cos(woman-man, queen-king) =", round(cs(d("woman", "man"), d("queen", "king")), 3))
    print("cos(woman-man, girl-boy)   =", round(cs(d("woman", "man"), d("girl", "boy")), 3))
    print("cos(woman-man, cat-dog)    =", round(cs(d("woman", "man"), d("cat", "dog")), 3))
    t = vec("king") - vec("man") + vec("woman")
    print(C.nearest(Vin, idx, words, t, 4, exclude=("king", "man", "woman")))
    print(C.nearest(Vin, idx, words, t, 4))
    print("bank nn", C.nearest(Vin, idx, words, "bank", 8, exclude=("bank",)))
