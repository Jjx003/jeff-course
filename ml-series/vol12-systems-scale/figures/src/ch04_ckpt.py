"""Chapter 4, Section 4: gradient checkpointing on a uniform chain of layers.

Simulation, not a formula: a chain of L layers, every layer's stored input
costs one unit of memory; a forward layer takes 1 time unit and a backward
layer 2.  With segment size k (m = L/k segments) the forward pass keeps only
the input of each segment (a checkpoint) except the last segment, which it
stores in full.  The backward pass walks the segments in reverse; before
each earlier segment it re-runs the segment's first k-1 layers from the
checkpoint, storing their inputs, then backpropagates through it.
Produces:
  ch04_traces.pdf  memory over time for L = 16 and k = 1, 2, 4, 8
  ch04_sqrt.pdf    peak memory and extra compute against k for L = 64
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib.pyplot as plt
import lmstyle as lm

lm.setup(accent="424949")


def simulate(L, k):
    """Return event list [(t, checkpoints, working, phase)] and totals."""
    assert L % k == 0
    m = L // k
    t, ck, wk = 0.0, 0, 0
    ev = [(t, ck, wk, "f")]
    # forward
    for j in range(m):
        for i in range(k):
            if j < m - 1:
                if i == 0:
                    ck += 1            # keep this segment's input
            else:
                wk += 1                # last segment: keep every input
            t += 1
            ev.append((t, ck, wk, "f"))
    # backward through the last segment
    for i in range(k):
        t += 2; wk -= 1
        ev.append((t, ck, wk, "b"))
    # earlier segments
    for j in range(m - 2, -1, -1):
        for i in range(k - 1):        # recompute
            t += 1; wk += 1
            ev.append((t, ck, wk, "r"))
        for i in range(k):            # backward
            t += 2
            if i < k - 1:
                wk -= 1
            else:
                ck -= 1
            ev.append((t, ck, wk, "b"))
    peak = max(c + w for _, c, w, _ in ev)
    return ev, peak, t


# check the closed forms used in the text
for L in (16, 64, 100):
    for k in [k for k in range(1, L + 1) if L % k == 0]:
        ev, pk, T = simulate(L, k)
        assert pk == L // k + k - 1, (L, k, pk)
        assert T == 3 * L + (L // k - 1) * (k - 1), (L, k, T)

# ---------------------------------------------------------------- traces
L = 16
ks = [1, 2, 4, 8]
fig, axes = plt.subplots(2, 2, figsize=(lm.WIDTHS["wide"], 3.05), sharex=True, sharey=True,
                         gridspec_kw=dict(hspace=0.42, wspace=0.08))
T0 = 3 * L
for ax, k in zip(axes.flat, ks):
    ev, pk, T = simulate(L, k)
    tt = np.array([e[0] for e in ev]); cc = np.array([e[1] for e in ev])
    ww = np.array([e[2] for e in ev])
    # recompute spans
    for a, b in zip(ev[:-1], ev[1:]):
        if b[3] == "r":
            ax.axvspan(a[0], b[0], color=lm.GOLD, alpha=0.22, lw=0)
    ax.fill_between(tt, 0, cc, step="pre", color=lm.ACCENT, alpha=0.9, lw=0)
    ax.fill_between(tt, cc, cc + ww, step="pre", color=lm.BLUE, alpha=0.75, lw=0)
    ax.step(tt, cc + ww, where="pre", color=lm.INK, lw=0.7)
    ax.axhline(pk, color=lm.CORAL, lw=0.8, ls=(0, (3, 2)))
    ax.axvline(T, color="#888888", lw=0.6, ls=":")
    extra = 100 * (T - T0) / T0
    title = "(a) $k=1$: store everything" if k == 1 else f"({'abcd'[ks.index(k)]}) checkpoint every $k={k}$ layers"
    ax.set_title(title, loc="left", fontsize=8.3)
    ax.text(T + 1, pk + 0.6, f"peak {pk}", color=lm.CORAL, fontsize=7.6, va="bottom")
    if k > 1:
        ax.text(T + 1, 11.5, f"time +{extra:.0f}%", color="#555555", fontsize=7.6, va="bottom")
    ax.set_xlim(0, 66); ax.set_ylim(0, 19.5)
    ax.set_yticks([0, 4, 8, 12, 16])
for ax in axes[1]:
    ax.set_xlabel("time (one unit = one layer's forward pass)")
for ax in axes[:, 0]:
    ax.set_ylabel("stored inputs")
from matplotlib.patches import Patch
fig.legend(handles=[Patch(color=lm.ACCENT, alpha=0.9, label="checkpoints"),
                    Patch(color=lm.BLUE, alpha=0.75, label="inputs of the segment in hand"),
                    Patch(color=lm.GOLD, alpha=0.3, label="recomputation")],
           loc="lower center", bbox_to_anchor=(0.5, -0.12), ncol=3, fontsize=7.6,
           handlelength=1.2, columnspacing=1.6)
lm.save(fig, __file__, "ch04_traces")

# ---------------------------------------------------------------- sqrt
L = 64
kd = np.array([k for k in range(1, L + 1) if L % k == 0])
pk = np.array([simulate(L, k)[1] for k in kd])
ex = np.array([100 * (simulate(L, k)[2] - 3 * L) / (3 * L) for k in kd])
kc = np.logspace(0, np.log2(L), 200, base=2)
fig, (a1, a2) = plt.subplots(1, 2, figsize=(lm.WIDTHS["wide"], 2.45),
                             gridspec_kw=dict(wspace=0.36))
a1.plot(kc, L / kc, color=lm.ACCENT, lw=1.0, ls="--", alpha=0.8)
a1.plot(kc, kc, color=lm.BLUE, lw=1.0, ls="--", alpha=0.8)
a1.plot(kc, L / kc + kc - 1, color=lm.CORAL, lw=1.6)
a1.plot(kd, pk, "o", color=lm.CORAL, ms=4, zorder=4)
a1.set_xscale("log", base=2)
a1.set_xticks(kd); a1.set_xticklabels([str(k) for k in kd])
a1.minorticks_off()
lm.annotate(a1, "$L/k$ checkpoints", xy=(1.45, 44), xytext=(2.3, 58), color=lm.ACCENT)
a1.text(1.12, 8, "$k$ inputs in hand", color=lm.BLUE, fontsize=7.6, va="center")
a1.annotate("minimum at $k=\\sqrt{L}=8$:\npeak $2\\sqrt{L}-1 = 15$", xy=(8, 15), xytext=(11, 44), ha="center",
            fontsize=7.6, color=lm.CORAL,
            arrowprops=dict(arrowstyle="-|>", color=lm.CORAL, lw=0.8, shrinkB=3))
a1.set_ylim(0, 68)
a1.set_xlabel("segment length $k$")
a1.set_ylabel("peak stored inputs")
a1.set_title(f"(a) peak memory, $L = {L}$ layers", loc="left", fontsize=8.5)

a2.plot(pk, ex, "-", color="#BBBBBB", lw=0.8, zorder=1)
a2.plot(pk, ex, "o", color=lm.ACCENT, ms=4.5, zorder=3)
for lab, p, e, dx, dy, ha in [("$k=8$", 15, 25.5, -1.5, 1.5, "right"),
                              ("$k=4$ or $16$", 19, 23.4, 2.0, 0.8, "left"),
                              ("$k=2$ or $32$", 33, 16.1, 2.0, 0.8, "left"),
                              ("$k=1$ or $64$", 64, 0.0, 0.0, 2.2, "center")]:
    a2.text(p + dx, e + dy, lab, fontsize=7.3, color=lm.INK, ha=ha)
a2.set_xlabel("peak stored inputs")
a2.set_ylabel("extra compute (%)")
a2.set_xlim(0, 72); a2.set_ylim(-3, 38)
a2.axhline(100 / 3, color=lm.GRAY, lw=0.7, ls=":")
a2.text(71, 34.5, "one full extra forward pass (33%)", fontsize=7.2, color="#666666", ha="right")
a2.set_title("(b) memory bought with compute", loc="left", fontsize=8.5)
lm.save(fig, __file__, "ch04_sqrt")
for k, p, e in zip(kd, pk, ex):
    print(k, p, round(e, 1))
