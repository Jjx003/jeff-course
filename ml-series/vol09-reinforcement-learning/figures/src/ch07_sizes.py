"""Ch07: how big game trees are.
(a) tic-tac-toe: nodes of the full game tree at each depth vs distinct positions
    (computed by enumerating every game).
(b) b^d estimates (log10): tic-tac-toe's exact number of games, and the b^d
    rough sizes for chess (b~35, d~80) and Go (b~250, d~150) quoted in
    Silver et al. (2016); ~10^80 atoms in the observable universe for scale.
"""
import sys, pathlib, math
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from collections import Counter
import numpy as np
import lmstyle as lm
import ch07_common as C

lm.setup(accent="0E6251")
ACC = lm.ACCENT

tree = Counter(); games = 0


def walk(b, d):
    global games
    tree[d] += 1
    ms = C.moves(b)
    if not ms:
        games += 1
        return
    for m in ms:
        walk(C.play(b, m), d + 1)


walk("." * 9, 0)
pos = Counter(9 - b.count(".") for b in C.all_positions())
print("tree nodes", sum(tree.values()), "games", games, "positions", sum(pos.values()))
print("per depth tree", [tree[d] for d in range(10)])
print("per depth pos ", [pos[d] for d in range(10)])

fig, (ax, bx) = lm.figure("wide", aspect=0.36, ncols=2,
                          gridspec_kw=dict(width_ratios=[1.0, 1.05], wspace=0.42))
d = np.arange(10)
w = 0.38
ax.bar(d - w / 2, [tree[k] for k in d], w, color=lm.GRAY, alpha=0.55, lw=0)
ax.bar(d + w / 2, [pos[k] for k in d], w, color=ACC, lw=0)
ax.set_yscale("log")
ax.set_ylim(0.6, 6e6)
ax.set_xticks(d)
ax.set_xlabel("moves played so far (depth)")
ax.set_ylabel("count (log scale)")
ax.text(-0.5, 2.6e6, "game-tree nodes: %s in all" % f"{sum(tree.values()):,}",
        color="#5E636B", fontsize=7.6, va="center")
ax.text(-0.5, 6.5e5, "distinct positions: %s in all" % f"{sum(pos.values()):,}",
        color=ACC, fontsize=7.6, va="center")
ax.set_title("(a) tic-tac-toe: tree vs. positions", fontsize=8.8, loc="left")

items = [("tic-tac-toe\n(exact games)", math.log10(games), lm.GREEN, "255,168"),
         ("atoms in the\nobservable universe", 80, lm.GRAY, r"$\sim\!10^{80}$"),
         ("chess\n$35^{80}$", 80 * math.log10(35), lm.PURPLE, r"$\approx 3\times10^{123}$"),
         ("Go\n$250^{150}$", 150 * math.log10(250), lm.CORAL, r"$\approx 5\times10^{359}$")]
y = np.arange(len(items))[::-1]
for yi, (name, val, col, lab) in zip(y, items):
    bx.barh(yi, val, 0.56, color=col, alpha=0.9 if col != lm.GRAY else 0.5, lw=0)
    bx.text(val + 6, yi, lab, va="center", fontsize=8.2, color=col
            if col != lm.GRAY else "#5E636B")
bx.set_yticks(y)
bx.set_yticklabels([it[0] for it in items], fontsize=7.6)
bx.set_xlim(0, 400)
bx.set_xlabel(r"$\log_{10}$ (number of move sequences)")
bx.spines["left"].set_visible(False)
bx.tick_params(axis="y", length=0)
bx.set_title("(b) $b^d$: breadth to the power of depth", fontsize=8.8, loc="left")
lm.save(fig, __file__, "ch07_sizes")
