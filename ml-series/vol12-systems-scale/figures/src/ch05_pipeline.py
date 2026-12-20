"""Chapter 5, Section 5: pipeline schedules, simulated.

p stages, m micro-batches; forward of one micro-batch on one stage takes
t_f = 1 time unit, backward t_b = 2 (backward ~ 2x forward). Each stage
runs its operations in a fixed order; an operation starts as soon as the
stage is free and its dependency is done:
  F(s, j) needs F(s-1, j);  B(s, j) needs B(s+1, j);  B(p-1, j) needs F(p-1, j).
Schedules: naive (one big batch, m = 1 with 8x longer ops), GPipe (all
forwards then all backwards), 1F1B (warm-up of p-s-1 forwards, then
alternate one forward / one backward, then drain).  Communication time is
ignored.  Figure 1: Gantt charts.  Figure 2: idle ("bubble") fraction vs m,
and the peak number of micro-batches whose activations stage 0 must hold.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import lmstyle as lm

lm.setup(accent="424949")

def orders(kind, p, m):
    out = []
    for s in range(p):
        if kind == "gpipe":
            out.append([("F", j) for j in range(m)] + [("B", j) for j in range(m)])
        else:
            w = min(p - s - 1, m)
            o = [("F", j) for j in range(w)]
            for i in range(m - w):
                o += [("F", w + i), ("B", i)]
            o += [("B", j) for j in range(m - w, m)]
            out.append(o)
    return out

def simulate(kind, p, m, tf=1.0, tb=2.0):
    od = orders(kind, p, m)
    end, ptr, free, ops = {}, [0] * p, [0.0] * p, []
    while any(ptr[s] < len(od[s]) for s in range(p)):
        progressed = False
        for s in range(p):
            if ptr[s] >= len(od[s]):
                continue
            op, j = od[s][ptr[s]]
            if op == "F":
                dep = ("F", s - 1, j) if s > 0 else None
            else:
                dep = ("B", s + 1, j) if s < p - 1 else ("F", s, j)
            if dep is not None and dep not in end:
                continue
            start = max(free[s], end[dep] if dep else 0.0)
            dur = tf if op == "F" else tb
            end[(op, s, j)] = start + dur; free[s] = start + dur
            ops.append((s, op, j, start, start + dur)); ptr[s] += 1; progressed = True
        assert progressed
    total = max(e for *_, e in ops)
    return ops, total

def peak_inflight(ops, stage=0):
    ev = sorted([(a, +1) if op == "F" else (b, -1) for s, op, j, a, b in ops if s == stage],
                key=lambda x: (x[0], x[1]))
    cur = best = 0
    for _, d in ev:
        cur += d; best = max(best, cur)
    return best

p, m = 4, 8
naive_ops, naive_T = simulate("gpipe", p, 1, tf=m * 1.0, tb=m * 2.0)
gp_ops, gp_T = simulate("gpipe", p, m)
fb_ops, fb_T = simulate("1f1b", p, m)
print("totals", naive_T, gp_T, fb_T, "bubble", 1 - m * 3 / gp_T, (p - 1) / (m + p - 1))
print("peak stage0", peak_inflight(gp_ops), peak_inflight(fb_ops))

fig, axes = plt.subplots(3, 1, figsize=(lm.WIDTHS["wide"], 3.9),
                         gridspec_kw=dict(height_ratios=[1, 1, 1], hspace=0.85))
panels = [(axes[0], naive_ops, naive_T, "(a) no pipelining: one batch passes through the stages in turn"),
          (axes[1], gp_ops, gp_T, "(b) GPipe: 8 micro-batches, all forwards then all backwards"),
          (axes[2], fb_ops, fb_T, "(c) 1F1B: same micro-batches, one forward then one backward")]
for ax, ops, T, title in panels:
    for s in range(p):
        ax.add_patch(Rectangle((0, p - 1 - s), T, 0.86, fc="#F1F2F4", ec="none"))
    for s, op, j, a, b in ops:
        c = lm.BLUE if op == "F" else lm.GREEN
        ax.add_patch(Rectangle((a, p - 1 - s), b - a, 0.86, fc=c, ec="white", lw=0.7))
        if T < 60:
            ax.text((a + b) / 2, p - 1 - s + 0.43, str(j + 1), ha="center", va="center",
                    fontsize=6.3, color="white")
        else:
            ax.text((a + b) / 2, p - 1 - s + 0.43, "forward" if op == "F" else "backward",
                    ha="center", va="center", fontsize=6.6, color="white")
    busy = sum(b - a for s, op, j, a, b in ops)
    idle = 1 - busy / (p * T)
    ax.text(T + 0.6 if T < 60 else T + 1.5, 1.9, f"{T:.0f} units\n{idle:.0%} idle", fontsize=7.4,
            va="center", color=lm.INK)
    ax.set_yticks([p - 1 - s + 0.43 for s in range(p)])
    ax.set_yticklabels([f"stage {s+1}" for s in range(p)], fontsize=7)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_ylim(-0.1, p)
    ax.set_title(title, loc="left", fontsize=8.2, pad=3)
axes[0].set_xlim(0, naive_T * 1.12); axes[0].set_xticks(range(0, 97, 24))
for ax in axes[1:]:
    ax.set_xlim(0, naive_T * 1.12 / 2.6); ax.set_xticks(range(0, 37, 6))
axes[2].set_xlabel("time (units of one micro-batch forward on one stage)", fontsize=8)
lm.save(fig, __file__, "ch05_pipeline")

# ---- bubble fraction and memory ----
fig, (a1, a2) = lm.figure("wide", aspect=0.36, ncols=2)
fig.subplots_adjust(wspace=0.3)
mm = np.arange(1, 129)
for pp, c in [(4, lm.GOLD), (8, lm.CORAL), (16, lm.ACCENT)]:
    a1.plot(mm, (pp - 1) / (mm + pp - 1), color=c)
    ms = [1, 2, 4, 8, 16, 32, 64, 128]
    sim = [1 - mk * 3 / simulate("1f1b", pp, mk)[1] for mk in ms]
    a1.plot(ms, sim, "o", color=c, ms=3, mfc="white", mew=1)
    a1.text(1.4 if pp != 4 else 1.1, (pp - 1) / (1.0 + pp - 1) * 1.0 + 0.0, "", fontsize=7)
for pp, mx, c in [(16, 40, lm.ACCENT), (8, 11, lm.CORAL), (4, 2.6, "#9a7414")]:
    a1.text(mx, (pp - 1) / (mx + pp - 1), f"$K = {pp}$", color=c, fontsize=7.6, ha="center",
            va="center", bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none"))
a1.set_xscale("log", base=2)
a1.set_xticks([1, 4, 16, 64]); a1.set_xticklabels(["1", "4", "16", "64"])
a1.set_ylim(0, 1); a1.set_xlim(1, 128)
a1.set_yticks([0, 0.25, 0.5, 0.75, 1]); a1.set_yticklabels(["0%", "25%", "50%", "75%", "100%"])
a1.set_xlabel("micro-batches per step $m$")
a1.set_ylabel("idle fraction")
a1.set_title("(a) the bubble, $(K-1)/(m+K-1)$", loc="left")

pp = 8
ms = np.arange(1, 49)
g = [peak_inflight(simulate("gpipe", pp, mk)[0]) for mk in ms]
f = [peak_inflight(simulate("1f1b", pp, mk)[0]) for mk in ms]
a2.plot(ms, g, color=lm.PURPLE, drawstyle="steps-mid")
a2.plot(ms, f, color=lm.GREEN, drawstyle="steps-mid")
a2.text(12, 32, "GPipe: $m$", color=lm.PURPLE, fontsize=7.8)
a2.text(30, 11.5, "1F1B: $\\min(m, K)$", color=lm.GREEN, fontsize=7.8)
a2.set_xlabel("micro-batches per step $m$")
a2.set_ylabel("micro-batches held")
a2.set_title("(b) activations held by stage 1 ($K = 8$)", loc="left")
a2.set_xlim(0, 48); a2.set_ylim(0, 50)
lm.save(fig, __file__, "ch05_bubble")
