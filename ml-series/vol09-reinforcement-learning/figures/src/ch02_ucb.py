"""Ch02: upper confidence bounds.

ch02_ucb_snapshots.pdf -- one simulated UCB1 run on the three-arm Bernoulli example:
                          estimate, bonus sqrt(2 ln t / N) and true mean of each arm
                          after t = 10, 100, 1000, 10000 pulls
ch02_hoeffding.pdf     -- tail probability P(mean of n fair-coin flips >= 0.5 + 0.1):
                          exact binomial value vs Chebyshev and Hoeffding bounds
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
from scipy import stats
import lmstyle as lm

lm.setup(accent="0E6251")
A = lm.ACCENT
MU = np.array([0.30, 0.50, 0.60])
COLS = [lm.BLUE, lm.GOLD, A]
K = 3

# ---------------------------------------------------------------- UCB run
rng = np.random.default_rng(5)
snap_at = [10, 100, 1000, 10000]
Q = np.zeros(K); N = np.zeros(K)
snaps = {}
for t in range(1, max(snap_at) + 2):          # t = step number
    if t <= K:
        idx = np.full(K, np.nan)
        a = t - 1
    else:
        idx = Q + np.sqrt(2 * np.log(t - 1) / N)   # t - 1 pulls done so far
        a = int(np.argmax(idx))
    if t - 1 in snap_at:                     # state after t - 1 pulls, before step t
        snaps[t - 1] = (Q.copy(), N.copy(), idx.copy(), a)
    r = float(rng.random() < MU[a])
    N[a] += 1
    Q[a] += (r - Q[a]) / N[a]
for t, (q, n, idx, a) in snaps.items():
    print(t, "Q", q.round(3), "N", n, "UCB", idx.round(3), "chosen", a + 1)

fig, axs = lm.figure("wide", aspect=0.36, ncols=4, sharey=True,
                     gridspec_kw=dict(wspace=0.12))
for ax, t in zip(axs, snap_at):
    q, n, idx, a = snaps[t]
    for k in range(K):
        x = k + 1
        bonus = idx[k] - q[k]
        ax.add_patch(__import__("matplotlib").patches.FancyBboxPatch(
            (x - 0.22, q[k]), 0.44, bonus, boxstyle="round,pad=0,rounding_size=0.05",
            fc=COLS[k], ec="none", alpha=0.25))
        ax.plot([x - 0.22, x + 0.22], [idx[k], idx[k]], color=COLS[k], lw=2.2,
                solid_capstyle="butt")
        ax.plot(x, q[k], "o", color=COLS[k], ms=4.5, zorder=4)
        ax.plot([x - 0.3, x + 0.3], [MU[k], MU[k]], color=lm.INK, lw=0.9, ls=(0, (2, 1.5)))
        ax.text(x, -0.13, f"{int(n[k])}", ha="center", va="top", fontsize=7.5, color=COLS[k])
    ax.annotate("", xy=(a + 1, idx[a] + 0.04), xytext=(a + 1, idx[a] + 0.30),
                arrowprops=dict(arrowstyle="-|>", color=lm.INK, lw=1.0))
    ax.set_title(f"after $t = {t:,}$ pulls".replace(",", "{,}"), fontsize=8.5)
    ax.set_xlim(0.4, 3.6)
    ax.set_ylim(-0.32, 2.55)
    ax.set_xticks([1, 2, 3])
    ax.set_xticklabels(["arm 1", "arm 2", "arm 3"], fontsize=7.5)
    ax.spines["bottom"].set_position(("data", 0))
    ax.tick_params(axis="x", length=0, pad=14)
axs[0].set_ylabel("value")
axs[0].text(0.45, -0.13, "$N$:", ha="left", va="top", fontsize=7.5, color=lm.GRAY)
# legend-by-annotation in the first panel
q, n, idx, a = snaps[10]
axs[1].text(3.55, 2.45, "dot: estimate $Q_t(a)$\nbar top: $Q_t(a)$ + bonus\n"
            "dashes: true $\\mu_a$\narrow: arm pulled next", ha="right", va="top",
            fontsize=7.5, color=lm.GRAY, linespacing=1.35)
lm.save(fig, __file__, "ch02_ucb_snapshots")

# ---------------------------------------------------------------- Hoeffding
eps, p = 0.1, 0.5
ns = np.arange(1, 401)
exact = np.array([stats.binom.sf(np.ceil(n * (p + eps)) - 1, n, p) for n in ns])
cheb = np.minimum(1, p * (1 - p) / (ns * eps ** 2))
hoef = np.exp(-2 * ns * eps ** 2)
print("n=100: exact", exact[99], "cheb", cheb[99], "hoef", hoef[99])
print("n=400: exact", exact[399], "cheb", cheb[399], "hoef", hoef[399])

fig, ax = lm.figure(3.9, aspect=0.6)
ax.plot(ns, cheb, color=lm.GRAY, lw=1.6)
ax.plot(ns, hoef, color=A, lw=1.8)
m5 = ns % 5 == 0          # n*0.6 is an integer: avoids the parity sawtooth
ax.plot(ns[m5], exact[m5], color=lm.CORAL, lw=1.6)
ax.set_yscale("log")
ax.set_xlim(0, 400)
ax.set_ylim(1e-6, 1.5)
ax.set_xlabel("number of samples $n$")
ax.set_ylabel(r"$P(\bar X_n \geq \mu + 0.1)$")
ax.text(406, cheb[-1], "Chebyshev\n" r"$\sigma^2/(n\varepsilon^2)$", color=lm.GRAY,
        fontsize=8.5, ha="left", va="center")
ax.text(406, hoef[-1], "Hoeffding\n" r"$e^{-2n\varepsilon^2}$", color=A, fontsize=8.5,
        ha="left", va="center")
ax.text(406, exact[-1] * 0.45, "exact\n(binomial)", color=lm.CORAL, fontsize=8.5, ha="left", va="center")
lm.save(fig, __file__, "ch02_hoeffding")
