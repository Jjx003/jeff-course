"""Ch06: the short corridor with switched actions (Sutton & Barto, Example 13.1).

Three non-terminal cells and a goal; reward -1 per step; in the second cell the
actions are reversed. The agent cannot tell the cells apart, so its policy is a
single number p = P(right). Solving the Bellman equations (gamma = 1) gives
J(p) = -2(2-p)/(p(1-p)), maximised at p* = 2 - sqrt(2).
(a) the corridor; (b) J(p) with the optimum and the two epsilon-greedy policies.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import lmstyle as lm
lm.setup(accent="0E6251")


def J(p):
    return -2 * (2 - p) / (p * (1 - p))


def J_linear(p):            # cross-check by solving the Bellman equations
    A = np.array([[p, -p, 0], [-p, 1, -(1 - p)], [0, -(1 - p), 1]])
    return np.linalg.solve(A, -np.ones(3))[0]


for q in (0.3, 0.5, 0.9):
    assert abs(J(q) - J_linear(q)) < 1e-9
ps = 2 - np.sqrt(2)
print(f"p* = {ps:.4f}, J* = {J(ps):.4f} (= -(6+4 sqrt2) = {-(6 + 4 * np.sqrt(2)):.4f})")
print(f"J(0.95) = {J(0.95):.2f}, J(0.05) = {J(0.05):.2f}")

fig = plt.figure(figsize=(lm.WIDTHS["text"], 3.55))
gs = fig.add_gridspec(2, 1, height_ratios=[0.95, 2.2], hspace=0.3)
ax0 = fig.add_subplot(gs[0]); ax = fig.add_subplot(gs[1])

# ---- (a) the corridor
ax0.set_xlim(-0.1, 8.7); ax0.set_ylim(-1.05, 1.95); ax0.axis("off")
labels = ["S", "", "", "G"]
cx = [2.25 * i + 0.75 for i in range(4)]
for i in range(4):
    fc, ec = ("#EAF2F0", lm.ACCENT) if i < 3 else ("#DCEFE0", lm.GREEN)
    if i == 1:
        fc, ec = "#FCEDE7", lm.CORAL
    ax0.add_patch(FancyBboxPatch((cx[i] - 0.7, 0), 1.4, 0.9,
                                 boxstyle="round,pad=0,rounding_size=0.12", fc=fc, ec=ec, lw=1.0))
    if labels[i]:
        ax0.text(cx[i], 0.45, labels[i], ha="center", va="center", fontsize=10,
                 color=ec, fontweight="bold")
ax0.text(cx[1], 0.45, "actions\nswapped", ha="center", va="center", fontsize=7, color=lm.CORAL)


def link(x0, y0, x1, y1, rad, color):
    ax0.add_patch(FancyArrowPatch((x0, y0), (x1, y1), connectionstyle=f"arc3,rad={rad}",
                                  arrowstyle="-|>", mutation_scale=8, lw=0.9, color=color,
                                  shrinkA=0, shrinkB=0))


top, bot = 0.95, -0.05
link(cx[0] + 0.45, top, cx[1] - 0.45, top, -0.45, lm.ACCENT)   # S --right--> 1
link(cx[1], top, cx[0], top, 0.55, lm.ACCENT)                   # 1 --right--> S (swapped)
link(cx[2] + 0.45, top, cx[3] - 0.45, top, -0.45, lm.ACCENT)   # 2 --right--> G
link(cx[1] + 0.45, bot, cx[2] - 0.45, bot, 0.45, lm.GRAY)      # 1 --left--> 2 (swapped)
link(cx[2], bot, cx[1], bot, -0.55, lm.GRAY)                    # 2 --left--> 1
ax0.add_patch(FancyArrowPatch((cx[0] + 0.25, bot), (cx[0] - 0.25, bot),
                              connectionstyle="arc3,rad=-1.4", arrowstyle="-|>",
                              mutation_scale=8, lw=0.9, color=lm.GRAY))
ax0.text(cx[3] - 1.1, 1.55, "right", color=lm.ACCENT, fontsize=7.5, ha="center")
ax0.text(cx[0] + 0.95, -0.85, "left", color="#777777", fontsize=7.5, ha="center")
ax0.set_title("(a) every cell looks the same to the agent", fontsize=8.5, loc="left", pad=4)

# ---- (b) J(p)
p = np.linspace(0.012, 0.988, 800)
ax.plot(p, J(p), color=lm.ACCENT, lw=1.9)
ax.set_ylim(-100, 0); ax.set_xlim(0, 1)
ax.axhline(J(ps), color="#BBBBBB", lw=0.6, ls=(0, (3, 2)), zorder=0)
ax.plot([ps], [J(ps)], "o", color=lm.ACCENT, ms=5, zorder=5)
lm.annotate(ax, f"best: $p^* = 2-\\sqrt{{2}} \\approx {ps:.3f}$\n$J = {J(ps):.1f}$",
            xy=(ps, J(ps)), xytext=(0.18, -42), color=lm.ACCENT)
for q, txt, xyt in [(0.05, "$\\varepsilon$-greedy ($\\varepsilon=0.1$),\nleft is greedy", (0.13, -88)),
                   (0.95, "$\\varepsilon$-greedy ($\\varepsilon=0.1$),\nright is greedy", (0.55, -66))]:
    ax.plot([q], [J(q)], "o", color=lm.CORAL, ms=4.5, zorder=5)
    lm.annotate(ax, f"{txt}:  $J = {J(q):.1f}$", xy=(q, J(q)), xytext=xyt, color=lm.CORAL)
lm.annotate(ax, "deterministic policies\nnever arrive: $J \\to -\\infty$", xy=(0.985, -97),
            xytext=(0.62, -92), color="#777777")
ax.set_xlabel("probability of choosing right,  $p$")
ax.set_ylabel("expected return  $J(p)$")
ax.set_title("(b) the best policy flips a biased coin", fontsize=8.5, loc="left")
lm.save(fig, __file__, "ch06_corridor")
