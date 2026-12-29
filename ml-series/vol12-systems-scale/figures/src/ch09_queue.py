"""Chapter 9: utilisation versus tail latency in a pool of c workers.

M/M/c queue (Poisson arrivals, exponential service times with mean S,
c identical workers). (a) The 99th-percentile time in system (wait +
service), in units of S, against utilisation rho = lambda S / c, from the
exact Erlang-C distribution; dots are a seeded discrete-event simulation
for c = 4 as a check. (b) Pooling: at the same 80% utilisation, the
probability that a request has to wait at all, for c = 1 ... 64.
"""
import sys, pathlib, math
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import heapq
import numpy as np
import matplotlib.pyplot as plt
import lmstyle as lm

lm.setup(accent="424949")


def erlang_c(c, a):
    terms = [1.0]
    for k in range(1, c):
        terms.append(terms[-1] * a / k)
    s = sum(terms)
    t = terms[-1] * a / c * c / (c - a)
    return t / (s + t)


def p_sojourn_gt(t, c, lam, mu):
    C = erlang_c(c, lam / mu)
    th = c * mu - lam
    if abs(th - mu) < 1e-9:
        conv = math.exp(-mu * t) * (1 + mu * t)
    else:
        conv = (th * math.exp(-mu * t) - mu * math.exp(-th * t)) / (th - mu)
    return (1 - C) * math.exp(-mu * t) + C * conv


def sojourn_quantile(q, c, lam, mu):
    lo, hi = 0.0, 1.0
    while p_sojourn_gt(hi, c, lam, mu) > 1 - q:
        hi *= 2
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if p_sojourn_gt(mid, c, lam, mu) > 1 - q:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def simulate(c, rho, n=200_000, seed=0):
    rng = np.random.default_rng(seed)
    lam = rho * c  # mu = 1
    arr = np.cumsum(rng.exponential(1 / lam, n))
    svc = rng.exponential(1.0, n)
    free = [0.0] * c
    heapq.heapify(free)
    T = np.empty(n)
    for i in range(n):
        f = heapq.heappop(free)
        start = max(f, arr[i])
        done = start + svc[i]
        heapq.heappush(free, done)
        T[i] = done - arr[i]
    return np.quantile(T[n // 10:], 0.99)


fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(lm.WIDTHS["wide"], 2.7),
                               gridspec_kw=dict(width_ratios=[1.35, 1], wspace=0.32))
rhos = np.linspace(0.05, 0.97, 200)
cols = {1: lm.CORAL, 4: lm.ACCENT, 16: lm.BLUE, 64: lm.GREEN}
for c, col in cols.items():
    y = [sojourn_quantile(0.99, c, r * c, 1.0) for r in rhos]
    ax1.plot(rhos, y, color=col, lw=1.6)
lab = {1: (0.70, 24, "right"), 4: (0.885, 15, "right"), 16: (0.985, 10.7, "left"), 64: (0.99, 2.4, "right")}
for c, (x, y, ha) in lab.items():
    ax1.text(x, y, f"$c={c}$", color=cols[c], fontsize=8, ha=ha, va="center")
for r in [0.3, 0.5, 0.7, 0.8, 0.9]:
    ax1.plot(r, simulate(4, r, seed=int(r * 100)), "o", ms=3.2, mfc="white", mec=lm.ACCENT, mew=1.0)
ax1.axhline(math.log(100), color=lm.GRAY, lw=0.7, ls=(0, (2, 2)))
ax1.text(0.04, math.log(100) - 2.6, "no queueing at all: $\\ln 100 \\approx 4.6$",
         color=lm.GRAY, fontsize=7.5)
ax1.set_ylim(0, 40)
ax1.set_xlim(0, 1.06)
ax1.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
ax1.set_xlabel("utilisation $\\rho$")
ax1.set_ylabel("99th-pct time in system / $S$")
ax1.set_title("(a) the tail explodes near full utilisation", loc="left", fontsize=8.5)
lm.annotate(ax1, "simulation, $c=4$", xy=(0.8, simulate(4, 0.8, seed=80)), xytext=(0.16, 31),
            color=lm.ACCENT)

cs = np.array([1, 2, 4, 8, 16, 32, 64])
pw = [erlang_c(int(c), 0.8 * c) for c in cs]
ax2.plot(cs, pw, "-o", color=lm.ACCENT, ms=3.5)
for c, p in zip(cs, pw):
    ax2.text(c * 1.12, p + 0.025, f"{p:.2f}", ha="left", va="bottom", fontsize=7.2, color=lm.INK)
ax2.set_xscale("log", base=2)
ax2.set_xticks(cs)
ax2.set_xticklabels([str(c) for c in cs])
ax2.set_xlim(0.8, 100)
ax2.set_ylim(0, 0.95)
ax2.set_xlabel("workers $c$ in one shared pool")
ax2.set_ylabel("P(request must wait)")
ax2.set_title("(b) pooling, all at $\\rho=0.8$", loc="left", fontsize=8.5)
lm.save(fig, __file__, "ch09_queue")
for c in [1, 4, 16, 64]:
    print(c, [round(sojourn_quantile(0.99, c, r * c, 1.0), 2) for r in [0.5, 0.7, 0.8, 0.9]])
print("pw", [round(p, 3) for p in pw])
