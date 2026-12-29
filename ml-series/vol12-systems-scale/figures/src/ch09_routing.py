"""Chapter 9: routing multi-turn conversations across replicas (synthetic).

8 replicas, each with an LRU prefix cache holding the histories of its 60
most recently served conversations. Requests arrive (Poisson, 4 per step)
and each stays in flight for an exponential time (mean 20 steps). 20% of
400 conversations are open at any time; each request continues one of
them, chosen with probability proportional to a heavy-tailed activity
weight (Pareto, alpha = 1.5), so a few conversations (think: agents) are
very busy. After each turn a conversation ends with probability 1/6 and a
fresh one (first turn: always a miss) takes its place.
A turn is a cache hit if its replica still holds the conversation's history.
Policies: random; least-loaded; sticky (hash of conversation id); and
cache-aware with a load bound (go to the replica holding the history unless
it has more than 1.25x the average in-flight load + 1, else least-loaded).
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
from collections import OrderedDict
import heapq
import numpy as np
import matplotlib.pyplot as plt
import lmstyle as lm

lm.setup(accent="424949")
R, K, M, LAM, DUR, STEPS = 8, 60, 400, 4.0, 20.0, 12000


def simulate(policy, seed=1):
    rng = np.random.default_rng(seed)
    caches = [OrderedDict() for _ in range(R)]
    load = np.zeros(R, int)
    ends = []  # heap of (end_time, replica)
    w = rng.pareto(1.5, M) + 1          # activity weights of the open conversations
    ids = np.arange(M)
    seen = np.zeros(M, bool)
    nid = M
    cw = np.cumsum(w)
    hits = turns = 0
    ratio = []
    for t in range(STEPS):
        while ends and ends[0][0] <= t:
            _, r = heapq.heappop(ends)
            load[r] -= 1
        for _ in range(rng.poisson(LAM)):
            j = int(np.searchsorted(cw, rng.random() * cw[-1]))
            c, first = ids[j], not seen[j]
            seen[j] = True
            holder = [r for r in range(R) if c in caches[r]]
            if policy == "random":
                r = int(rng.integers(R))
            elif policy == "least":
                m = np.flatnonzero(load == load.min())
                r = int(m[rng.integers(len(m))])
            elif policy == "sticky":
                r = int((c * 2654435761) % 2**32) % R
            else:
                bound = 1.25 * load.mean() + 1
                if holder and load[holder[0]] <= bound:
                    r = holder[0]
                else:
                    m = np.flatnonzero(load == load.min())
                    r = int(m[rng.integers(len(m))])
            if not first:
                turns += 1
                hits += c in caches[r]
            caches[r][c] = True
            caches[r].move_to_end(c)
            if len(caches[r]) > K:
                caches[r].popitem(last=False)
            load[r] += 1
            heapq.heappush(ends, (t + rng.exponential(DUR), r))
            if rng.random() < 1 / 6:        # conversation ends after ~6 turns; a new one takes its place
                ids[j] = nid; nid += 1; seen[j] = False
                w[j] = rng.pareto(1.5) + 1
                cw = np.cumsum(w)
        if t > 1000:
            ratio.append(load.max() / max(load.mean(), 1e-9))
    return hits / turns, np.quantile(ratio, 0.99), np.mean(ratio)


names = ["random", "least-loaded", "sticky\n(hash)", "cache-aware\n+ load bound"]
keys = ["random", "least", "sticky", "aware"]
res = [simulate(k) for k in keys]
for k, r in zip(keys, res):
    print(k, [round(x, 3) for x in r])

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(lm.WIDTHS["wide"], 2.4), gridspec_kw=dict(wspace=0.35))
cols = [lm.GRAY, lm.BLUE, lm.CORAL, lm.ACCENT]
x = np.arange(4)
hr = [r[0] for r in res]
ax1.bar(x, hr, color=cols, width=0.62, alpha=0.85)
for xi, v in zip(x, hr):
    ax1.text(xi, v + 0.02, f"{v:.0%}", ha="center", fontsize=8)
ax1.set_xticks(x); ax1.set_xticklabels(names, fontsize=7.5)
ax1.set_ylim(0, 1.05); ax1.set_ylabel("follow-up turns that hit")
ax1.set_title("(a) prefix-cache hit rate", loc="left", fontsize=8.5)
pk = [r[1] for r in res]
ax2.bar(x, pk, color=cols, width=0.62, alpha=0.85)
for xi, v in zip(x, pk):
    ax2.text(xi, v + 0.04, f"{v:.2f}$\\times$", ha="center", fontsize=8)
ax2.axhline(1, color=lm.INK, lw=0.6, ls=(0, (2, 2)))
ax2.set_xticks(x); ax2.set_xticklabels(names, fontsize=7.5)
ax2.set_ylim(0, max(pk) * 1.18); ax2.set_ylabel("busiest / average load")
ax2.set_title("(b) load imbalance (99th pct over time)", loc="left", fontsize=8.5)
lm.save(fig, __file__, "ch09_routing")
