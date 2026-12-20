"""Chapter 7, Section 4: Little's law, by counting.

Synthetic requests (seeded): Poisson arrivals at lambda = 1.5 per second
for 120 s; each request stays for a log-normal time (median 8 s, sigma
0.6). (a) Each bar is one request, from arrival to its last token.
(b) The number of requests in the system at each instant, its time
average over the window, and lambda * W computed from the same requests.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import lmstyle as lm

lm.setup(accent="424949")
rng = np.random.default_rng(3)
LAM, T = 1.5, 120.0
arr = np.cumsum(rng.exponential(1 / LAM, 400))
arr = arr[arr < T]
dur = np.exp(rng.normal(np.log(8), 0.6, len(arr)))
dep = arr + dur

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(lm.WIDTHS["text"], 3.0), sharex=True,
                               gridspec_kw=dict(height_ratios=[1.5, 1], hspace=0.25))
# greedy row assignment
rows_end = []
palette = [lm.BLUE, lm.CORAL, lm.GREEN, lm.PURPLE, lm.GOLD]
for i, (a, e) in enumerate(zip(arr, dep)):
    for r, end in enumerate(rows_end):
        if end <= a:
            rows_end[r] = e; break
    else:
        rows_end.append(e); r = len(rows_end) - 1
    ax1.add_patch(Rectangle((a, r + 0.15), min(e, T) - a, 0.7, fc=palette[i % 5],
                            alpha=0.75, ec="none"))
t0 = 60.0
ax1.axvline(t0, color=lm.INK, lw=0.8, ls=(0, (2, 2)))
inflight = np.sum((arr <= t0) & (dep > t0))
ax1.text(t0 + 1.5, len(rows_end) + 0.3, f"at $t={t0:.0f}$ s: {inflight} requests in flight",
         fontsize=7.5, va="bottom")
ax1.set_ylim(0, len(rows_end) + 2.2)
ax1.set_yticks([]); ax1.spines["left"].set_visible(False)
ax1.set_ylabel("requests", fontsize=8)
ax1.set_title("(a) each bar: one request, from arrival to last token", loc="left", fontsize=8.5)

t = np.linspace(0, T, 4000)
n = np.array([np.sum((arr <= x) & (dep > x)) for x in t])
ax2.fill_between(t, 0, n, step="post", color=lm.ACCENT, alpha=0.18, lw=0)
ax2.step(t, n, where="post", color=lm.ACCENT, lw=1.0)
# Little's law on the window [0, T], exactly: area under n(t) = total time in window
inwin = np.minimum(dep, T) - arr
lam_hat, W_hat = len(arr) / T, inwin.mean()
avg = inwin.sum() / T
ax2.axhline(avg, color=lm.CORAL, lw=1.4, ls="--")
ax2.text(T, max(n) + 4.5,
         f"average height {avg:.1f} $=$ arrival rate {lam_hat:.2f}/s $\\times$ mean stay {W_hat:.2f} s",
         color=lm.CORAL, fontsize=7.5, ha="right", va="center")
ax2.set_ylim(0, max(n) + 7)
ax2.set_xlim(0, T)
ax2.set_xlabel("time (s)")
ax2.set_ylabel("in flight", fontsize=8)
ax2.set_title("(b) how many are in flight at each instant", loc="left", fontsize=8.5)
print(lam_hat, W_hat, lam_hat * W_hat, avg, np.trapezoid(n, t) / T)
lm.save(fig, __file__, "ch07_little")
