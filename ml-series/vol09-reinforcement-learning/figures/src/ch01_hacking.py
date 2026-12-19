"""Chapter 1: a reward that can be gamed. A corridor of 6 cells: start S,
a coin next to it worth +1 every time the agent steps onto it (it
reappears), and the goal G worth +10 five steps away. Compare the
discounted return of 'go to the goal' (1 + 10 gamma^4) with 'shuffle on and
off the coin forever' (1 + gamma^2 + gamma^4 + ... = 1/(1-gamma^2))."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle, FancyArrowPatch
from scipy.optimize import brentq
import lmstyle as lm

lm.setup(accent="0E6251")
ACC = lm.ACCENT

goal = lambda g: 1 + 10 * g ** 4
loop = lambda g: 1 / (1 - g ** 2)
gstar = brentq(lambda g: goal(g) - loop(g), 0.5, 0.99)
print('small-gamma tie', brentq(lambda g: goal(g) - loop(g), 0.05, 0.5))
print("crossover gamma = %.4f" % gstar)
for g in (0.8, 0.9, 0.95, 0.99):
    print(g, "goal %.3f loop %.3f" % (goal(g), loop(g)))

fig = plt.figure(figsize=(lm.WIDTHS["text"], 3.1))
ax = fig.add_axes([0.0, 0.70, 1.0, 0.30])
for i in range(6):
    fc, ec = "#F4F6F8", "#C9CED4"
    if i == 5:
        fc, ec = "#D3EEDB", lm.GREEN
    ax.add_patch(FancyBboxPatch((i + 0.06, 0.06), 0.88, 0.88, boxstyle="round,pad=0,rounding_size=0.12",
                                fc=fc, ec=ec, lw=0.8))
ax.text(0.5, 0.5, "S", ha="center", va="center", fontsize=9, color=ACC, fontweight="bold")
ax.add_patch(Circle((1.5, 0.5), 0.2, fc=lm.GOLD, ec="#B98A1C", lw=0.8))
ax.text(1.5, 0.5, "+1", ha="center", va="center", fontsize=6.5, color="white", fontweight="bold")
ax.text(5.5, 0.5, "G\n$+10$", ha="center", va="center", fontsize=7.5, color="#24713C",
        fontweight="bold", linespacing=0.9)
ax.add_patch(FancyArrowPatch((0.6, 1.0), (1.4, 1.0), connectionstyle="arc3,rad=-0.6",
                             arrowstyle="-|>", mutation_scale=8, color=lm.CORAL, lw=1.1))
ax.add_patch(FancyArrowPatch((1.4, 0.0), (0.6, 0.0), connectionstyle="arc3,rad=-0.6",
                             arrowstyle="-|>", mutation_scale=8, color=lm.CORAL, lw=1.1))
ax.text(1.0, -0.42, "the loop", fontsize=7.5, color=lm.CORAL, ha="center", va="center")
ax.add_patch(FancyArrowPatch((1.9, 1.15), (5.1, 1.15), connectionstyle="arc3,rad=-0.2",
                             arrowstyle="-|>", mutation_scale=8, color=ACC, lw=1.0))
ax.text(3.5, 1.72, "the intended route", fontsize=7.5, color=ACC, ha="center", va="center")
ax.set_xlim(-1.6, 7.6); ax.set_ylim(-0.6, 1.95); ax.set_aspect("equal"); ax.axis("off")

bx = fig.add_axes([0.11, 0.12, 0.86, 0.50])
g = np.linspace(0.5, 0.985, 400)
bx.plot(g, goal(g), color=ACC)
bx.plot(g, loop(g), color=lm.CORAL)
bx.plot([gstar], [goal(gstar)], "o", color=lm.INK, ms=4, zorder=5)
bx.text(0.6, 4.2, r"go to goal: $1+10\gamma^4$", color=ACC, fontsize=8)
bx.text(0.93, 17.0, r"loop: $\frac{1}{1-\gamma^2}$", color=lm.CORAL, fontsize=8, ha="right")
lm.annotate(bx, rf"they tie at $\gamma\approx{gstar:.2f}$", xy=(gstar, goal(gstar)),
            xytext=(0.66, 12.0), color=lm.INK)
bx.axvspan(gstar, 0.985, color=lm.CORAL, alpha=0.07, lw=0)
bx.text(0.963, 1.2, "loop\nwins", color=lm.CORAL, fontsize=7.5, ha="center")
bx.set_xlim(0.5, 0.985); bx.set_ylim(0, 20)
bx.set_xlabel(r"discount factor $\gamma$")
bx.set_ylabel("discounted return")
lm.save(fig, __file__, "ch01_hacking")
