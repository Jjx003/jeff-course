"""Chapter 1: latency hiding on one warp scheduler.

A tiny cycle-by-cycle simulation (not a measurement of real hardware).
Each warp repeats: c cycles of arithmetic, the last of which issues a memory
load, then waits m cycles for the data.  Each cycle the scheduler issues one
instruction from a ready warp (it keeps the same warp while it can, else the
one that has been ready longest).  Steady-state utilisation is
min(1, w*c/(c+m)); the script checks this against the simulation.

Produces ch01_latency.pdf (Gantt charts for w = 1, 2, 4 warps, c=4, m=12)
and ch01_occupancy.pdf (utilisation vs. warps for m = 400 cycles).
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import lmstyle as lm

lm.setup(accent="424949")


def simulate(w, c, m, T):
    """Return (issued, state): issued[t] = warp issuing at cycle t or -1;
    state[i, t] = 0 ready/idle, 1 issuing, 2 waiting for memory."""
    ready_at = [0] * w
    left = [c] * w
    cur = 0
    issued = np.full(T, -1)
    state = np.zeros((w, T), dtype=int)
    for t in range(T):
        for i in range(w):
            if ready_at[i] > t:
                state[i, t] = 2
        cand = [i for i in range(w) if ready_at[i] <= t]
        if not cand:
            continue
        i = cur if cur in cand else min(cand, key=lambda j: (ready_at[j], j))
        cur = i
        issued[t] = i
        state[i, t] = 1
        left[i] -= 1
        if left[i] == 0:
            left[i] = c
            ready_at[i] = t + 1 + m
    return issued, state


def utilisation(w, c, m, T=20000, burn=2000):
    issued, _ = simulate(w, c, m, T)
    return np.mean(issued[burn:] >= 0)


# --- check the closed form against the simulation -------------------------
for (c, m) in [(4, 12), (16, 400), (32, 400)]:
    for w in (1, 2, 3, 4, 8, 16):
        u = utilisation(w, c, m)
        assert abs(u - min(1, w * c / (c + m))) < 0.01, (c, m, w, u)

WARP_COLS = [lm.BLUE, lm.CORAL, lm.GREEN, lm.PURPLE]

# --- Figure 1: Gantt charts -------------------------------------------------
c, m, T = 4, 12, 48
panels = [1, 2, 4]
heights = [w + 1.6 + (0.55 if w == 1 else 0) for w in panels]
fig, axes = plt.subplots(len(panels), 1, figsize=(lm.WIDTHS["text"], 4.35),
                         gridspec_kw=dict(height_ratios=heights, hspace=0.55))
for ax, w in zip(axes, panels):
    issued, state = simulate(w, c, m, T)
    for i in range(w):
        y = w - i + 0.6
        for t in range(T):
            if state[i, t] == 1:
                ax.add_patch(Rectangle((t, y - 0.36), 1, 0.72, facecolor=WARP_COLS[i],
                                       edgecolor="white", lw=0.6))
            elif state[i, t] == 2:
                ax.add_patch(Rectangle((t, y - 0.12), 1, 0.24, facecolor="#D9DBDF",
                                       edgecolor="none"))
        ax.text(-0.8, y, f"warp {i}", ha="right", va="center", fontsize=7.5,
                color=WARP_COLS[i])
    # issue-slot row
    for t in range(T):
        if issued[t] >= 0:
            ax.add_patch(Rectangle((t, -0.05), 1, 0.7, facecolor=WARP_COLS[issued[t]],
                                   edgecolor="white", lw=0.6))
        else:
            ax.add_patch(Rectangle((t, -0.05), 1, 0.7, facecolor="white",
                                   edgecolor="#C9CCD1", lw=0.5, hatch="////"))
    ax.text(-0.8, 0.3, "issue slot", ha="right", va="center", fontsize=7.5, color=lm.INK)
    u = np.mean(issued >= 0)   # 48 cycles = 3 whole periods of c+m
    ax.text(T + 0.8, 0.3, f"busy {u:.0%}", ha="left", va="center", fontsize=8,
            color=lm.ACCENT, fontweight="bold")
    ax.set_xlim(-0.2, T + 0.2)
    ax.set_ylim(-0.3, w + 1.25 + (0.55 if w == 1 else 0))
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_xticks(range(0, T + 1, 8))
    ax.tick_params(axis="x", labelsize=7, length=2)
    ax.set_title(f"({'abc'[panels.index(w)]}) {w} resident warp{'s' if w > 1 else ''}",
                 loc="left", fontsize=8.5, pad=3)
axes[-1].set_xlabel("clock cycle")
# legend-ish annotation on the first panel
ax0 = axes[0]
ax0.text(34.0, 2.28, "computing ($c=4$)", fontsize=7.3, color=lm.BLUE, va="center", ha="center")
ax0.text(10.0, 2.28, "waiting for memory ($m=12$)", fontsize=7.3, color="#777777",
         va="center", ha="center")
lm.save(fig, __file__, "ch01_latency")

# --- Figure 2: utilisation vs warps ----------------------------------------
m = 400
ws = np.arange(1, 17)
fig, ax = lm.figure("text", aspect=0.55)
cols = [lm.GRAY, lm.BLUE, lm.GREEN, lm.CORAL]
for col, cc in zip(cols, [4, 16, 32, 100]):
    sim = [utilisation(w, cc, m, T=12000, burn=2000) for w in ws]
    wf = np.linspace(1, 16, 300)
    ax.plot(wf, np.minimum(1, wf * cc / (cc + m)), color=col, lw=1.6)
    ax.plot(ws, sim, "o", ms=3.2, color=col, mec="white", mew=0.5, zorder=3)
    if cc in (4, 16):
        ax.text(16.3, 16 * cc / (cc + m), f"$c={cc}$", color=col, va="center", fontsize=8)
    else:
        wl = {100: 2.6, 32: 8.0}[cc]
        ax.text(wl - 0.35, wl * cc / (cc + m) + 0.03, f"$c={cc}$", color=col, ha="right",
                va="bottom", fontsize=8)
ax.axhline(1, color="#BBBBBB", lw=0.6, ls=":")
w_star = (32 + m) / 32
ax.plot([w_star, w_star], [0, 1], color=lm.GREEN, lw=0.7, ls="--")
lm.annotate(ax, f"$c=32$ saturates at\n$w=(c+m)/c={w_star:.1f}$", xy=(w_star, 0.42),
            xytext=(14.1, 0.27), color=lm.GREEN, ha="left")
ax.set_xlim(0.5, 17.8)
ax.set_ylim(0, 1.08)
ax.set_xticks([1, 4, 8, 12, 16])
ax.set_xlabel("resident warps per scheduler, $w$")
ax.set_ylabel("fraction of cycles issuing")
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
lm.save(fig, __file__, "ch01_occupancy")
