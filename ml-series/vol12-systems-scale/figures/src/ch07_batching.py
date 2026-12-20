"""Chapter 7, Section 3: static versus continuous batching.

Synthetic workload (seeded): output lengths drawn from a log-normal with
median 100 tokens (sigma 0.8), capped at 800; the queue never runs dry
(a busy server). Time is measured in decode steps, each producing one
token for every occupied slot.
(a) Static batching with 8 slots: a batch of 8 requests starts together and
    the next batch starts only when its longest member is finished.
(b) Continuous batching: a slot is refilled from the queue at the very next
    step after its request finishes.
(c) Fraction of slot-steps that produce a token, against the number of
    slots (20,000 synthetic requests per point).
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import lmstyle as lm

lm.setup(accent="424949")
rng = np.random.default_rng(7)


def lengths(k):
    return np.clip(np.round(np.exp(rng.normal(np.log(100), 0.8, k))), 4, 800).astype(int)


SLOTS, HORIZON = 8, 600
reqs = lengths(400)
palette = [lm.BLUE, lm.CORAL, lm.GREEN, lm.PURPLE, lm.GOLD, lm.ACCENT, lm.TEAL]

fig = plt.figure(figsize=(lm.WIDTHS["wide"], 2.9))
gs = fig.add_gridspec(2, 2, width_ratios=[2.35, 1], wspace=0.3, hspace=0.6)
axa = fig.add_subplot(gs[0, 0]); axb = fig.add_subplot(gs[1, 0]); axc = fig.add_subplot(gs[:, 1])


def draw(ax, bars, title, edges=()):
    for (slot, t0, ln, idx) in bars:
        if t0 >= HORIZON:
            continue
        ax.add_patch(Rectangle((t0, slot + 0.12), min(ln, HORIZON - t0), 0.76,
                               fc=palette[idx % len(palette)], alpha=0.8, ec="white", lw=0.5))
    for e in edges:
        if e < HORIZON:
            ax.axvline(e, color=lm.INK, lw=0.7, ls=(0, (2, 2)))
    ax.set_xlim(0, HORIZON); ax.set_ylim(0, SLOTS)
    ax.set_yticks([]); ax.spines["left"].set_visible(False)
    ax.set_title(title, loc="left", fontsize=8.5)


# (a) static
bars, t, i, edges = [], 0, 0, []
while t < HORIZON:
    batch = reqs[i:i + SLOTS]
    for s, ln in enumerate(batch):
        bars.append((s, t, ln, i + s))
    i += SLOTS
    t += batch.max()
    edges.append(t)
done_a = sum(min(ln, max(0, HORIZON - t0)) for (_, t0, ln, _) in bars)
draw(axa, bars, "(a) static batching: each batch waits for its longest request", edges)


# (b) continuous
bars, free, i = [], np.zeros(SLOTS), 0
while free.min() < HORIZON:
    s = int(np.argmin(free))
    bars.append((s, free[s], reqs[i], i))
    free[s] += reqs[i]
    i += 1
done_b = sum(min(ln, max(0, HORIZON - t0)) for (_, t0, ln, _) in bars)
draw(axb, bars, "(b) continuous batching: a free slot is refilled at the next step")

axb.set_xlabel("time (decode steps)")
for ax in (axa, axb):
    ax.set_ylabel("slots", fontsize=8)

# (c) utilisation vs slots
Bs = np.array([1, 2, 4, 8, 16, 32, 64, 128, 256])
util = []
for B in Bs:
    n = (20000 // B) * B
    x = lengths(n).reshape(-1, B)
    util.append(x.sum() / (x.max(axis=1).sum() * B))
axc.plot(Bs, util, "o-", color=lm.CORAL, ms=3.5)
axc.axhline(1.0, color=lm.ACCENT, lw=1.6)
axc.text(1.2, 0.94, "continuous (busy server)", color=lm.ACCENT, fontsize=7.5)
axc.text(14, util[4] + 0.08, "static", color=lm.CORAL, fontsize=7.5)
axc.set_xscale("log", base=2)
axc.set_xticks([1, 4, 16, 64, 256]); axc.set_xticklabels(["1", "4", "16", "64", "256"])
axc.set_ylim(0, 1.08)
axc.set_xlabel("slots in the batch")
axc.set_ylabel("useful fraction of slot-steps", fontsize=8)
axc.set_title("(c) utilisation", loc="left", fontsize=8.5)
print("util", dict(zip(Bs.tolist(), np.round(util, 3))), "tokens", done_a, done_b)
lm.save(fig, __file__, "ch07_batching")
