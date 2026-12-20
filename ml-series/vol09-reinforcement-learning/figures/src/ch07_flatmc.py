"""Ch07: flat Monte Carlo is fooled by a trap.
Position TRAP (O to move; X on cells 1 and 5, O on cell 6).
(a) each legal move with its exact random-playout score (win 1, draw 1/2,
    loss 0, both sides uniformly random afterwards; computed by exhaustive
    recursion) and its minimax outcome (colour).
(b) running averages of simulated random playouts after the centre and after
    a corner (seeded), with +-2 standard-error bands: more playouts only make
    flat Monte Carlo more confident in the wrong move.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np
import matplotlib.patches as mp
import lmstyle as lm
import ch07_common as C

lm.setup(accent="0E6251")
ACC = lm.ACCENT
rng = np.random.default_rng(7)
b = C.TRAP
exact = {m: (1 - C.randval(C.play(b, m))) / 2 for m in C.moves(b)}
mm = {m: -C.negamax(C.play(b, m)) for m in C.moves(b)}
print({m: (round(exact[m], 4), mm[m]) for m in exact})

fig, (ax, bx) = lm.figure("wide", aspect=0.40, ncols=2,
                          gridspec_kw=dict(width_ratios=[0.8, 1.25], wspace=0.25))
# ---------------------------------------------------------------- (a)
for m in C.moves(b):
    cx, cy = C.cell_center(m)
    win = mm[m] == 1
    fc = "#DDF1E3" if win else "#FBE1D9"
    ec = lm.GREEN if win else lm.CORAL
    ax.add_patch(mp.FancyBboxPatch((cx - 0.145, cy - 0.145), 0.29, 0.29,
                                   boxstyle="round,pad=0,rounding_size=0.03",
                                   fc=fc, ec=ec, lw=0.8, zorder=0))
    ax.text(cx, cy + 0.035, "%.3f" % exact[m], ha="center", va="center", fontsize=8.6,
            color=lm.INK, fontweight="bold" if m == 4 else "normal")
    ax.text(cx, cy - 0.075, "wins" if win else "loses", ha="center", va="center",
            fontsize=7.0, color="#24713C" if win else "#A63A1C")
C.draw_board(ax, b, lw=1.3)
ax.set_xlim(-0.02, 1.02); ax.set_ylim(-0.17, 1.08)
ax.set_aspect("equal"); ax.axis("off")
ax.text(0.5, -0.08, "O to move", ha="center", fontsize=8.2, color=lm.CORAL)
ax.set_title("(a) random-playout scores", fontsize=8.8, loc="left")

# ---------------------------------------------------------------- (b)
n = 3000
for m, col, name in [(4, lm.CORAL, "centre"), (0, lm.GREEN, "corner")]:
    s = np.array([1 - C.rollout(C.play(b, m), rng) for _ in range(n)])
    k = np.arange(1, n + 1)
    mean = np.cumsum(s) / k
    var = np.maximum(np.cumsum(s ** 2) / k - mean ** 2, 1e-9)
    se = np.sqrt(var / k)
    bx.fill_between(k[19:], (mean - 2 * se)[19:], (mean + 2 * se)[19:], color=col, alpha=0.15,
                    lw=0)
    bx.plot(k, mean, color=col, lw=1.4)
    bx.axhline(exact[m], color=col, lw=0.8, ls=(0, (3, 2)))
    print(name, "final estimate %.3f +- %.3f" % (mean[-1], 2 * se[-1]))
bx.set_xscale("log")
bx.set_xlim(20, n)
bx.set_ylim(0.40, 0.80)
bx.set_xlabel("random playouts after the move")
bx.set_ylabel("average score for O")
bx.text(3400, exact[4] + 0.012, "centre: %.3f" % exact[4], color=lm.CORAL, fontsize=7.8,
        va="bottom", ha="right")
bx.text(3400, exact[0] - 0.012, "corner: %.3f" % exact[0], color="#24713C", fontsize=7.8,
        va="top", ha="right")
bx.text(23, 0.43, "perfect play: corner wins, centre loses",
        fontsize=7.6, color=lm.INK, va="center")
bx.set_title("(b) more playouts, more confidently wrong", fontsize=8.8, loc="left")
lm.save(fig, __file__, "ch07_flatmc")
