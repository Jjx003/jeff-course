"""Ch04: the five-state random walk.

ch04_rw_values : the chain, and TD(0) estimates after 0, 1, 10, 100 episodes
ch04_rw_rms    : RMS error of TD(0) and constant-alpha MC, averaged over runs
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle
import lmstyle as lm
import ch04_common as C

lm.setup(accent="0E6251")
ACC = lm.ACCENT
N = 5
TRUE = C.rw_true(N)
LAB = "ABCDE"

# ------------------------------------------------------------- figure 1
rng = np.random.default_rng(3)
V = np.zeros(N + 2)
V[1:-1] = 0.5
snaps = {0: V[1:-1].copy()}
first_ep = None
for ep in range(1, 101):
    S, R = C.rw_episode(N, rng)
    if ep == 1:
        first_ep = (S, R)
    C.td0_episode(V, S, R, alpha=0.1)
    if ep in (1, 10, 100):
        snaps[ep] = V[1:-1].copy()
print("first episode:", [LAB[s - 1] for s in first_ep[0]], first_ep[1])
for k, v in snaps.items():
    print(k, np.round(v, 3))

fig = plt.figure(figsize=(lm.WIDTHS["text"], 3.15))
# chain diagram on top
ax0 = fig.add_axes([0.0, 0.74, 1.0, 0.26])
ax0.set_xlim(-0.6, 6.6)
ax0.set_ylim(-0.55, 0.62)
ax0.axis("off")
for i in range(7):
    x = i
    if i in (0, 6):
        ax0.add_patch(FancyBboxPatch((x - 0.26, -0.26), 0.52, 0.52,
                                     boxstyle="round,pad=0,rounding_size=0.06",
                                     fc="#E9ECEF", ec=lm.GRAY, lw=0.8))
        ax0.text(x, 0.0, "end", ha="center", va="center", fontsize=7, color=lm.GRAY)
    else:
        fc = "#E3F0EC" if i == 3 else "white"
        ax0.add_patch(Circle((x, 0), 0.27, fc=fc, ec=ACC, lw=1.0))
        ax0.text(x, 0.0, LAB[i - 1], ha="center", va="center", fontsize=8.5,
                 color=ACC, fontweight="bold")
    if i < 6:
        for d, yy in [(1, 0.1), (-1, -0.1)]:
            a, b = (x + 0.3, x + 0.7) if d == 1 else (x + 0.7, x + 0.3)
            ax0.add_patch(FancyArrowPatch((a, yy), (b, yy), arrowstyle="-|>",
                                          mutation_scale=6, color=lm.GRAY, lw=0.7))
ax0.text(3, 0.43, "start", ha="center", fontsize=7, color=ACC)
ax0.text(0, -0.48, "reward 0", ha="center", fontsize=7, color=lm.GRAY)
ax0.text(6, -0.48, "reward $+1$", ha="center", fontsize=7, color=lm.CORAL)
ax0.text(1.5, -0.48, "each step: left or right, prob. $\\frac{1}{2}$, reward 0",
         ha="left", fontsize=7, color=lm.INK)

ax = fig.add_axes([0.09, 0.11, 0.88, 0.58])
x = np.arange(1, N + 1)
ax.plot(x, TRUE, color=lm.INK, lw=1.2, ls=(0, (4, 2)), zorder=1)
cols = {0: lm.GRAY, 1: lm.GOLD, 10: lm.CORAL, 100: ACC}
for k, v in snaps.items():
    ax.plot(x, v, color=cols[k], lw=1.5, marker="o", ms=3.3, zorder=2)
ends = {0: ("start: all 0.5", -0.035), 1: ("after 1 episode", 0.02),
        10: ("after 10", 0.0), 100: ("after 100", 0.012)}
for k, (lab, dy) in ends.items():
    ax.text(5.1, snaps[k][-1] + dy, lab, fontsize=7.3, color=cols[k], va="center")
lm.annotate(ax, "true $v_\\pi(s)$\n(dashed)", (1.55, TRUE[0] + 0.55 * (TRUE[1] - TRUE[0])),
            (1.05, 0.72), color=lm.INK)
ax.set_xticks(x)
ax.set_xticklabels(list(LAB))
ax.set_xlabel("state")
ax.set_ylabel("estimated value $V(s)$")
ax.set_ylim(0, 0.95)
ax.set_xlim(0.8, 5.9)
lm.save(fig, __file__, "ch04_rw_values")

# ------------------------------------------------------------- figure 2
RUNS, EPS = 300, 100
rng = np.random.default_rng(11)
settings = [("TD", 0.15), ("TD", 0.1), ("TD", 0.05),
            ("MC", 0.04), ("MC", 0.02), ("MC", 0.01)]
curves = {s: np.zeros(EPS + 1) for s in settings}
for run in range(RUNS):
    episodes = [C.rw_episode(N, rng) for _ in range(EPS)]
    for (m, a) in settings:
        V = np.zeros(N + 2)
        V[1:-1] = 0.5
        err = [np.sqrt(np.mean((V[1:-1] - TRUE) ** 2))]
        for S, R in episodes:
            (C.td0_episode if m == "TD" else C.mc_episode)(V, S, R, a)
            err.append(np.sqrt(np.mean((V[1:-1] - TRUE) ** 2)))
        curves[(m, a)] += np.array(err) / RUNS
for s, c in curves.items():
    print(s, "err@10 %.3f err@100 %.3f" % (c[10], c[100]))

fig, ax = lm.figure("text", aspect=0.55)
tdc = [ACC, "#3F9C83", "#8CC7B5"]
mcc = [lm.CORAL, "#EE8A6C", "#F4B9A6"]
ends = []
for i, (m, a) in enumerate(settings):
    col = tdc[i] if m == "TD" else mcc[i - 3]
    ax.plot(np.arange(EPS + 1), curves[(m, a)], color=col, lw=1.5)
    yv = curves[(m, a)][EPS]
    ends.append([yv, f"{m} $\\alpha={a}$", col])
ends.sort()
ys = [e[0] for e in ends]
for i in range(1, len(ys)):
    ys[i] = max(ys[i], ys[i - 1] + 0.0125)
for (yv, lab, col), yl in zip(ends, ys):
    ax.text(EPS + 1.5, yl, lab, fontsize=7, color=col, va="center")
# de-collide end labels
ax.set_xlim(0, 100)
ax.set_ylim(0, 0.25)
ax.set_xlabel("episodes")
ax.set_ylabel("RMS error of $V$\n(averaged over %d runs)" % RUNS)
lm.annotate(ax, "TD: fast, then\nsettles low", (18, curves[("TD", 0.1)][18]),
            (24, 0.17), color=ACC)
lm.annotate(ax, "MC: slower, noisier\ntargets", (45, curves[("MC", 0.02)][45]),
            (52, 0.175), color=lm.CORAL)
lm.save(fig, __file__, "ch04_rw_rms")
