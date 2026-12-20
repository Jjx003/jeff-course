"""Chapter 8: no free lunch, computed exactly.
Inputs are the 8 corners of the cube {0,1}^3, labels are 0/1, so there are
2^8 = 256 possible target functions ('worlds'). For every one of the 56 ways
of choosing 5 training corners and every world, we score three learners on
the 3 unseen corners: nearest-neighbour vote (Hamming distance), its
contrarian (always says the opposite), and 'always predict 0'."""
import sys, pathlib, itertools
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib.pyplot as plt
import lmstyle as lm

lm.setup(accent="A93226")

X = np.array(list(itertools.product([0, 1], repeat=3)))
F = np.array(list(itertools.product([0, 1], repeat=8)))   # all 256 worlds


def separable_worlds():
    S = set()
    for w in itertools.product(range(-3, 4), repeat=3):
        for b in np.arange(-6.5, 7, 1.0):
            S.add(tuple((X @ np.array(w) + b > 0).astype(int)))
    return np.array([tuple(f) in S for f in F])


def nn_pred(train, test, ytr):
    out = []
    for t in test:
        d = np.abs(X[train] - X[t]).sum(1)
        v = ytr[d == d.min()].mean()
        if v == 0.5:
            v = ytr.mean()
        out.append(1 if v >= 0.5 else 0)
    return np.array(out)


def compute():
    acc = {k: np.zeros(256) for k in ["nn", "zero", "anti"]}
    splits = list(itertools.combinations(range(8), 5))
    for tr in splits:
        tr = list(tr); te = [i for i in range(8) if i not in tr]
        for j, f in enumerate(F):
            p = nn_pred(tr, te, f[tr])
            acc["nn"][j] += (p == f[te]).mean()
            acc["anti"][j] += ((1 - p) == f[te]).mean()
            acc["zero"][j] += (f[te] == 0).mean()
    return {k: v / len(splits) for k, v in acc.items()}


def draw_cube(ax):
    # oblique projection of the unit cube
    def P(v):
        x, y, z = v
        return np.array([x + 0.42 * y, z + 0.30 * y])
    world = {(0, 0, 0): 0, (1, 0, 0): 0, (0, 1, 0): 0, (0, 0, 1): 1,
             (1, 1, 0): 1, (1, 0, 1): 1, (0, 1, 1): 1, (1, 1, 1): 1}   # x+y+2z >= 2 (a plane)
    unseen = {(1, 1, 0), (0, 1, 1), (1, 0, 1)}
    for a, b in itertools.combinations(world, 2):
        if sum(abs(i - j) for i, j in zip(a, b)) == 1:
            pa, pb = P(a), P(b)
            ax.plot([pa[0], pb[0]], [pa[1], pb[1]], color="#C9CCD1", lw=1.0, zorder=1)
    for v, lab in world.items():
        p = P(v)
        if v in unseen:
            ax.scatter(*p, s=150, facecolor="white", edgecolor=lm.GRAY, lw=1.0, zorder=3, ls=(0, (2, 1.5)))
            ax.text(p[0], p[1] - 0.012, "?", ha="center", va="center", fontsize=9, color=lm.INK, zorder=4)
        else:
            c = lm.ACCENT if lab else lm.BLUE
            ax.scatter(*p, s=110, color=c, zorder=3, edgecolor="white", lw=0.8)
        c0 = P((0.5, 0.5, 0.5)); dvec = (p - c0) / np.linalg.norm(p - c0)
        ax.text(p[0] + 0.19 * dvec[0], p[1] + 0.17 * dvec[1], "".join(map(str, v)), fontsize=6.8,
                color="#666666", zorder=4, ha="center", va="center")
    ax.set_xlim(-0.3, 1.75); ax.set_ylim(-0.3, 1.6)
    ax.set_aspect("equal"); ax.axis("off")
    ax.scatter([], [], s=40, color=lm.ACCENT, label="seen, label 1")
    ax.scatter([], [], s=40, color=lm.BLUE, label="seen, label 0")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.2), ncol=2, fontsize=7.2,
              handletextpad=0.2, columnspacing=0.8)
    ax.set_title("(a) 5 corners seen, 3 unseen", fontsize=8.5, loc="left")


def fig_nfl():
    sep = separable_worlds()
    acc = compute()
    for k, a in acc.items():
        print(k, "separable %.4f  other %.4f  all %.4f" % (a[sep].mean(), a[~sep].mean(), a.mean()))
    fig, axs = plt.subplots(1, 2, figsize=(lm.WIDTHS["wide"], 2.45),
                            gridspec_kw=dict(width_ratios=[0.8, 1.5], wspace=0.28))
    draw_cube(axs[0])
    ax = axs[1]
    groups = [("%d worlds a plane\ncan separate" % sep.sum(), sep),
              ("the other %d\nworlds" % (~sep).sum(), ~sep),
              ("all 256\nworlds", np.ones(256, bool))]
    learners = [("nearest neighbour", "nn", lm.ACCENT), ("always 0", "zero", lm.GRAY),
                ("contrarian", "anti", lm.BLUE)]
    w = 0.25
    for gi, (gname, mask) in enumerate(groups):
        for li, (lname, key, col) in enumerate(learners):
            v = acc[key][mask].mean()
            x = gi + (li - 1) * w
            ax.bar(x, v, width=w * 0.9, color=col, alpha=0.9 if gi < 2 else 0.55, lw=0)
            ax.text(x, v + 0.015, "%d" % round(100 * v), ha="center", fontsize=7.2, color=col)
    ax.axhline(0.5, color=lm.INK, lw=0.7, ls=":")
    ax.set_xticks(range(3)); ax.set_xticklabels([g[0] for g in groups], fontsize=7.8)
    ax.set_ylim(0, 0.8); ax.set_yticks([0, 0.25, 0.5, 0.75]); ax.set_yticklabels(["0%", "25%", "50%", "75%"])
    ax.set_ylabel("accuracy on unseen corners")
    for li, (lname, key, col) in enumerate(learners):
        ax.text(2.55, 0.745 - 0.06 * li, lname, color=col, fontsize=7.8, ha="right")
    ax.tick_params(axis="x", length=0)
    ax.set_title("(b) average accuracy on the 3 unseen corners", fontsize=8.5, loc="left")
    lm.save(fig, __file__, "ch08_nfl")


if __name__ == "__main__":
    fig_nfl()
