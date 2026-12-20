"""Chapter 5, Section 2: ring all-reduce on four GPUs, step by step.

Simulated on symbolic data: each chunk is the set of GPUs whose
contributions it contains. Reduce-scatter step s: GPU i sends chunk
(i - s) mod p to GPU i+1, which adds it to its own copy. All-gather step s:
GPU i sends chunk (i + 1 - s) mod p to GPU i+1, which overwrites its copy.
All sends in a step happen at the same time.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch
import lmstyle as lm

lm.setup(accent="424949")
p = 4
COL = [lm.BLUE, lm.CORAL, lm.GREEN, lm.PURPLE]
state = [[frozenset([g]) for c in range(p)] for g in range(p)]
frames = [("start", [r[:] for r in state], None)]
for s in range(p - 1):
    sends = [(i, (i - s) % p) for i in range(p)]
    new = [r[:] for r in state]
    for i, c in sends:
        new[(i + 1) % p][c] = state[(i + 1) % p][c] | state[i][c]
    state = new
    frames.append((f"reduce-scatter, step {s+1}", [r[:] for r in state], sends))
for s in range(p - 1):
    sends = [(i, (i + 1 - s) % p) for i in range(p)]
    new = [r[:] for r in state]
    for i, c in sends:
        new[(i + 1) % p][c] = state[i][c]
    state = new
    frames.append((f"all-gather, step {s+1}", [r[:] for r in state], sends))
assert all(state[g][c] == frozenset(range(p)) for g in range(p) for c in range(p))

cw = 0.23
pos = {0: (0.0, 1.17), 1: (1.55, 1.17), 2: (1.55, 0.0), 3: (0.0, 0.0)}
W = cw * p

def card(ax, g, row, new_cells=(), sent_cell=None):
    x0, y0 = pos[g]
    for c in range(p):
        srcs = sorted(row[c]); k = len(srcs)
        for i, sg in enumerate(srcs):
            ax.add_patch(Rectangle((x0 + c * cw + i * cw / k, y0), cw / k, cw, fc=COL[sg], ec="none"))
        ec, lw = ("white", 0.8)
        ax.add_patch(Rectangle((x0 + c * cw, y0), cw, cw, fc="none", ec=ec, lw=lw))
    if sent_cell is not None:
        ax.add_patch(Rectangle((x0 + sent_cell * cw, y0), cw, cw, fc="none", ec=lm.INK, lw=1.3))
    ax.text(x0 + W / 2, y0 + cw + 0.05, f"GPU {g}", ha="center", va="bottom", fontsize=7,
            color="#555555")

def arrow(ax, g, c):
    x0, y0 = pos[g]; x1, y1 = pos[(g + 1) % p]
    if g == 0:   a, b, lab = (x0 + W + 0.06, y0 + cw / 2), (x1 - 0.06, y1 + cw / 2), (0, 0)
    if g == 1:   a, b, lab = (x0 + W / 2, y0 - 0.15), (x1 + W / 2, y1 + cw + 0.18), (0, 0)
    if g == 2:   a, b, lab = (x0 - 0.06, y0 + cw / 2), (x1 + W + 0.06, y1 + cw / 2), (0, 0)
    if g == 3:   a, b, lab = (x0 + W / 2, y0 + cw + 0.18), (x1 + W / 2, y1 - 0.15), (0, 0)
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=8, color=lm.ACCENT, lw=1.0))
    mx, my = (a[0] + b[0]) / 2 + lab[0], (a[1] + b[1]) / 2 + lab[1]
    ax.text(mx, my, f"{c}", ha="center", va="center", fontsize=7, color="white",
            fontweight="bold", bbox=dict(boxstyle="circle,pad=0.18", fc=lm.ACCENT, ec="none"))

fig, axes = plt.subplots(2, 4, figsize=(lm.WIDTHS["wide"], 3.2))
fig.subplots_adjust(wspace=0.06, hspace=0.18, left=0.01, right=0.99, top=0.94, bottom=0.01)
for k, ax in enumerate(axes.flat):
    ax.set_xlim(-0.1, 2.55); ax.set_ylim(-0.17, 1.74); ax.set_aspect("equal"); ax.axis("off")
    if k >= len(frames):
        continue
    title, st, sends = frames[k]
    sent = {(i + 1) % p: c for i, c in sends} if sends else {}
    for g in range(p):
        card(ax, g, st[g], sent_cell=sent.get(g))
    if sends:
        for i, c in sends:
            arrow(ax, i, c)
    ax.set_title(title, fontsize=8, loc="left", pad=2)
ax = axes.flat[-1]
ax.text(-0.05, 1.58, "How to read it", fontsize=8, fontweight="bold", color=lm.INK, va="top")
ax.text(-0.05, 1.38,
        "Colour = whose gradient.\nA chunk with $k$ stripes holds\nthe sum of $k$ contributions.\n"
        "Chunks are numbered 0 to 3\nfrom left to right; the number\non an arrow is the chunk sent.\nOutlined: just updated.\n"
        "Each step, every GPU sends\nand receives $n/p$ bytes.",
        fontsize=7, va="top", color="#444444", linespacing=1.3)
lm.save(fig, __file__, "ch05_ring")
