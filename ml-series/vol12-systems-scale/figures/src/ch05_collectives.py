"""Chapter 5, Section 2: the six collective operations on four GPUs.

Each GPU's data is a vector cut into four chunks. Colour = which GPU the
data came from; a striped chunk is the SUM of the four GPUs' chunks.
Panels are drawn from an explicit simulation of each collective on
symbolic data (sets of contributing GPUs), so what is drawn is what the
operation computes.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch
import lmstyle as lm

lm.setup(accent="424949")
p = 4
COL = [lm.BLUE, lm.CORAL, lm.GREEN, lm.PURPLE]

# state[g][c] = None (empty) or (frozenset of source GPUs, dest_label or None)
def initial(kind):
    if kind == "broadcast":
        return [[(frozenset([0]), None)] * p if g == 0 else [None] * p for g in range(p)]
    if kind == "allgather":
        return [[(frozenset([g]), None) if c == g else None for c in range(p)] for g in range(p)]
    if kind == "alltoall":
        return [[(frozenset([g]), c) for c in range(p)] for g in range(p)]
    return [[(frozenset([g]), None) for c in range(p)] for g in range(p)]

def run(kind, s):
    full = frozenset(range(p))
    if kind == "broadcast":
        return [list(s[0]) for g in range(p)]
    if kind == "reduce":
        out = [list(r) for r in s]; out[0] = [(full, None)] * p; return out
    if kind == "allreduce":
        return [[(full, None)] * p for g in range(p)]
    if kind == "reducescatter":
        return [[(full, None) if c == g else None for c in range(p)] for g in range(p)]
    if kind == "allgather":
        return [[s[c][c] for c in range(p)] for g in range(p)]
    if kind == "alltoall":            # chunk c of GPU g goes to slot g of GPU c
        return [[(frozenset([src]), g) for src in range(p)] for g in range(p)]

def draw_cell(ax, x, y, w, h, v, faded=False):
    if v is None:
        ax.add_patch(Rectangle((x, y), w, h, fc="white", ec="#C9CDD2", lw=0.6))
        return
    srcs, dest = v
    srcs = sorted(srcs)
    alpha = 0.35 if faded else 1.0
    k = len(srcs)
    for i, sgpu in enumerate(srcs):
        ax.add_patch(Rectangle((x + i * w / k, y), w / k, h, fc=COL[sgpu], ec="none", alpha=alpha))
    ax.add_patch(Rectangle((x, y), w, h, fc="none", ec="white", lw=0.8))
    if dest is not None:
        ax.text(x + w / 2, y + h / 2, f"{dest}", ha="center", va="center", fontsize=7,
                color="white", fontweight="bold")

def draw_state(ax, x0, s, faded_rows=()):
    w, h, gap = 0.30, 0.30, 0.14
    for g in range(p):
        y = (p - 1 - g) * (h + gap)
        for c in range(p):
            draw_cell(ax, x0 + c * w, y, w, h, s[g][c], faded=(g in faded_rows))
    return w * p, h, gap

panels = [("broadcast", "(a) broadcast"), ("reduce", "(b) reduce"),
          ("allreduce", "(c) all-reduce"), ("reducescatter", "(d) reduce-scatter"),
          ("allgather", "(e) all-gather"), ("alltoall", "(f) all-to-all")]

fig, axes = plt.subplots(2, 3, figsize=(lm.WIDTHS["wide"], 3.55))
fig.subplots_adjust(wspace=0.08, hspace=0.22, left=0.02, right=0.99, top=0.93, bottom=0.02)
for ax, (kind, title) in zip(axes.flat, panels):
    s0 = initial(kind); s1 = run(kind, s0)
    W, h, gap = draw_state(ax, 0.42, s0)
    xr = 0.42 + W + 0.55
    draw_state(ax, xr, s1, faded_rows=(1, 2, 3) if kind == "reduce" else ())
    for g in range(p):
        y = (p - 1 - g) * (h + gap) + h / 2
        ax.text(0.36, y, f"GPU {g}", ha="right", va="center", fontsize=7, color="#555555")
    ymid = (p * (h + gap) - gap) / 2
    ax.add_patch(FancyArrowPatch((0.42 + W + 0.08, ymid), (xr - 0.08, ymid),
                                 arrowstyle="-|>", mutation_scale=9, color=lm.ACCENT, lw=1.1))
    ax.text(0.42 + W / 2, p * (h + gap) - gap + 0.06, "before", ha="center", va="bottom",
            fontsize=7, color="#777777")
    ax.text(xr + W / 2, p * (h + gap) - gap + 0.06, "after", ha="center", va="bottom",
            fontsize=7, color="#777777")
    ax.set_title(title, loc="left", fontsize=9, pad=8)
    ax.set_xlim(-0.25, xr + W + 0.05); ax.set_ylim(-0.08, p * (h + gap) + 0.12)
    ax.set_aspect("equal"); ax.axis("off")
lm.save(fig, __file__, "ch05_collectives")
