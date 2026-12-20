"""Ch03 (margin): the Bellman expectation equation checked in one cell.
The bridge policy's exact values (gamma = 1) around the cell (5, 1), just right
of the last pit. The policy asks for 'up': 0.8 to (5, 2), 0.1 slips left into
the pit, 0.1 slips right to (6, 1). Prints the arithmetic quoted in the text."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import lmstyle as lm
lm.setup(accent="0E6251")
import ch03_mdp as M

P, R = M.grid_mdp()
v = M.evaluate_exact(P, R, M.policy_matrix(M.bridge), 1.0, M.TERM)
val = lambda c: v[M.IDX[c]]
c0 = (5, 1)
outs = M.step_dist(c0, M.bridge(c0))
check = sum(p * (M.grid_reward(n) + (0 if M.terminal(n) else val(n)))
            for n, p in outs.items())
print("outcomes", outs)
print("v(5,1) = %.4f, Bellman right-hand side = %.4f" % (val(c0), check))
for n, p in outs.items():
    print(n, p, "reward", M.grid_reward(n), "v", 0 if M.terminal(n) else round(val(n), 4))

norm = TwoSlopeNorm(vmin=-14, vcenter=0, vmax=10)
cm = M.value_cmap()
fig, ax = lm.figure("margin", aspect=1.0)
fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
for x in range(4, 7):
    for y in range(0, 3):
        c = (x, y)
        if c in M.PITS:
            fc, ec, lab, tc = "#F6D5CC", lm.CORAL, "pit $-10$", lm.CORAL
        elif c == M.GOAL:
            fc, ec, lab, tc = "#D3EEDB", lm.GREEN, "goal $+10$", "#24713C"
        else:
            fc, ec, lab = cm(norm(val(c))), "#C9CED4", f"{val(c):.2f}"
            tc = "white" if abs(norm(val(c)) - 0.5) > 0.30 else lm.INK
        lw = 0.6
        if c == c0:
            ec, lw = lm.INK, 1.4
        ax.add_patch(FancyBboxPatch((x + 0.05, y + 0.05), 0.9, 0.9,
                                    boxstyle="round,pad=0,rounding_size=0.08",
                                    fc=fc, ec=ec, lw=lw, zorder=1))
        ty = 0.70
        if c == c0:
            lab, ty = f"{val(c):.2f}", 0.24
        ax.text(x + 0.5, y + ty, lab.replace("-", "\u2212") if "$" not in lab else lab,
                ha="center", va="center", fontsize=7, color=tc, linespacing=0.95, zorder=3)
# arrows from the centre cell into the three possible landing cells, each
# labelled (inside the landing cell) with its probability
cx, cy = c0[0] + 0.5, c0[1] + 0.56
for n, p in outs.items():
    dx, dy = n[0] - c0[0], n[1] - c0[1]
    w = 1.5 if p > 0.5 else 0.9
    ax.add_patch(FancyArrowPatch((cx + 0.1 * dx, cy + 0.1 * dy),
                                 (cx + 0.72 * dx, cy + 0.47 * dy),
                                 arrowstyle="-|>", mutation_scale=7, color=lm.INK,
                                 lw=w, shrinkA=0, shrinkB=0, zorder=4))
    ax.text(n[0] + 0.5, n[1] + 0.27, f"$p = {p:.1f}$", fontsize=7, ha="center",
            va="center", color=lm.INK, zorder=5,
            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.92))
ax.set_xlim(3.98, 7.02)
ax.set_ylim(-0.02, 3.02)
ax.set_aspect("equal")
ax.axis("off")
lm.save(fig, __file__, "ch03_onecell")
