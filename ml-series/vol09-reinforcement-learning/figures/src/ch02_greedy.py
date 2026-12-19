"""Ch02: why pure greedy fails on the three-arm Bernoulli running example.

ch02_greedy.pdf
  (a) one simulated greedy run (each arm tried once, then always the arm with the
      highest sample average): its estimates over time.
  (b) over 2000 simulated runs of 1000 steps: which arm greedy ends up favouring.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import lmstyle as lm

lm.setup(accent="0E6251")
A = lm.ACCENT
MU = np.array([0.30, 0.50, 0.60])
COLS = [lm.BLUE, lm.GOLD, A]
K, T = 3, 1000


def greedy_run(rng, T=T):
    Q = np.zeros(K); N = np.zeros(K)
    hist = np.zeros((T, K)); acts = np.zeros(T, int)
    for t in range(T):
        if t < K:
            a = t
        else:
            m = Q.max()
            a = rng.choice(np.flatnonzero(Q == m))
        r = float(rng.random() < MU[a])
        N[a] += 1
        Q[a] += (r - Q[a]) / N[a]
        hist[t] = Q; acts[t] = a
    return hist, acts, N


# find an illustrative run in which greedy locks onto a suboptimal arm
for seed in range(200):
    rng = np.random.default_rng(seed)
    hist, acts, N = greedy_run(rng)
    if N[1] == 1 and N[2] == 1 and hist[0, 0] == 1.0:
        print("illustrative seed", seed, "counts", N)
        break

# population statistics
rng = np.random.default_rng(1)
fav = np.zeros(K)
share_best = []
for run in range(2000):
    _, acts, N = greedy_run(rng)
    fav[N.argmax()] += 1
    share_best.append(N[2] / T)
fav /= fav.sum()
print("favoured-arm shares:", fav, "mean share of pulls on best arm:", np.mean(share_best))

fig, (ax1, ax2) = lm.figure("wide", aspect=0.36, ncols=2,
                            gridspec_kw=dict(width_ratios=[1.6, 1], wspace=0.32))
ts = np.arange(1, T + 1)
for a, lw in zip(range(K), [1.5, 3.2, 1.3]):
    ax1.plot(ts, hist[:, a], color=COLS[a], lw=lw)
    ax1.axhline(MU[a], color=COLS[a], lw=0.8, ls=(0, (3, 3)), alpha=0.9)
ax1.set_xscale("log")
ax1.set_xlim(1, T)
ax1.set_ylim(-0.04, 1.08)
ax1.set_xlabel("step $t$ (log scale)")
ax1.set_ylabel("estimate $Q_t(a)$")
lm.annotate(ax1, "arm 1 pays out on its\nfirst pull: $Q_1 = 1$", xy=(1.5, 1.0),
            xytext=(9, 0.88), color=lm.BLUE)
lm.annotate(ax1, "arms 2 and 3 paid 0 once and\nare never tried again: frozen",
            xy=(12, 0.0), xytext=(20, 0.085), color=lm.INK)
ax1.text(T * 1.05, MU[0], r"$\mu_1$", color=lm.BLUE, fontsize=8, va="center")
ax1.text(T * 1.05, MU[1], r"$\mu_2$", color=lm.GOLD, fontsize=8, va="center")
ax1.text(T * 1.05, MU[2], r"$\mu_3$", color=A, fontsize=8, va="center")
ax1.text(-0.12, 1.02, "(a)", transform=ax1.transAxes, fontsize=9, va="bottom")

bars = ax2.bar([1, 2, 3], 100 * fav, color=COLS, width=0.62)
for x, v in zip([1, 2, 3], fav):
    ax2.text(x, 100 * v + 1.5, f"{100*v:.0f}%", ha="center", fontsize=8)
ax2.set_xticks([1, 2, 3])
ax2.set_xticklabels([f"arm {k}\n$\\mu={m:.1f}$" for k, m in zip([1, 2, 3], MU)])
ax2.set_ylabel("% of runs favouring arm")
ax2.set_ylim(0, 70)
ax2.text(-0.2, 1.02, "(b)", transform=ax2.transAxes, fontsize=9, va="bottom")
lm.save(fig, __file__, "ch02_greedy")
