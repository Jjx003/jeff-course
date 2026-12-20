"""Ch07: the shape of a UCT search tree (icicle diagrams).
From TRAP (O to move), UCT with c = sqrt 2 after 100, 1,000 and 10,000
simulations (one seeded run, checkpoints of the same growing tree).
Each rectangle is a node; its width is its share of the root's visits; rows
are depths below the root; colour is the node's average score from O's point
of view (green good for O, coral good for X).
"""
import sys, pathlib, copy
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np
import matplotlib.patches as mp
from matplotlib.colors import LinearSegmentedColormap, Normalize
import lmstyle as lm
import ch07_common as C

lm.setup(accent="0E6251")
ACC = lm.ACCENT
rng = np.random.default_rng(11)
root = C.Node(C.TRAP)
snaps = {}
for t in range(1, 10001):
    C.uct_simulate(root, rng)
    if t in (100, 1000, 10000):
        snaps[t] = copy.deepcopy(root)

cm = LinearSegmentedColormap.from_list("og", [lm.CORAL, "#F5F1E8", lm.GREEN])
norm = Normalize(0, 1)
MAXD = 6
NAMES = {0: "corner 0", 8: "corner 8", 4: "centre", 2: "2", 3: "3", 7: "7"}

fig, axes = lm.figure("wide", aspect=0.58, nrows=3)
fig.subplots_adjust(hspace=0.62)
for ax, (t, r) in zip(axes, snaps.items()):
    depth_count = np.zeros(MAXD + 1)

    def draw(node, x, w, d, first=None):
        if d > MAXD or node.N == 0:
            return
        if d >= 1:
            q = node.W / node.N            # score of the player who moved into node
            o_score = q if d % 2 == 1 else 1 - q
            ax.add_patch(mp.Rectangle((x + 0.0008, -d + 0.06), max(w - 0.0016, 0.0004), 0.88,
                                      fc=cm(norm(o_score)), ec="none"))
            depth_count[d] += 1
            if d == 1 and w > 0.075:
                ax.text(x + w / 2, -d + 0.5, f"{NAMES[first]}: {node.N:,}", ha="center",
                        va="center", fontsize=7.0, color=lm.INK)
        kids = sorted(node.kids.items())
        tot = sum(k.N for _, k in kids)
        xx = x
        for m, k in kids:
            kw = w * k.N / node.N
            draw(k, xx, kw, d + 1, m if d == 0 else first)
            xx += kw

    draw(r, 0.0, 1.0, 0)
    ax.set_xlim(0, 1); ax.set_ylim(-MAXD - 0.05, -0.0)
    ax.set_yticks([-d + 0.5 for d in range(1, MAXD + 1)])
    ax.set_yticklabels([str(d) for d in range(1, MAXD + 1)], fontsize=7)
    ax.tick_params(axis="y", length=0, pad=2)
    ax.set_xticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_ylabel("depth", fontsize=7.5)
    ax.set_title(f"after {t:,} simulations  ({int(depth_count.sum()):,} nodes in the tree)",
                 fontsize=8.6, loc="left")
    print(t, "nodes per depth", depth_count.astype(int),
          {m: k.N for m, k in sorted(r.kids.items())})

cax = fig.add_axes([0.70, 0.955, 0.25, 0.018])
import matplotlib.colorbar as mcb
cb = mcb.ColorbarBase(cax, cmap=cm, norm=norm, orientation="horizontal")
cb.set_ticks([0, 0.5, 1]); cb.ax.tick_params(labelsize=7.0, length=2)
cb.outline.set_visible(False)
cax.set_title("average score for O", fontsize=7.2, pad=2)
lm.save(fig, __file__, "ch07_tree")
