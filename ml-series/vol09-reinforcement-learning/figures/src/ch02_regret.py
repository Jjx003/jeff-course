"""Ch02: regret on the three-arm Bernoulli running example (mu = 0.3, 0.5, 0.6).

ch02_regret.pdf   -- what regret measures: per-step expected reward vs mu*, and
                     cumulative regret, for random / greedy / eps-greedy / Thompson
ch02_showdown.pdf -- cumulative regret of greedy, eps-greedy, UCB1, Thompson
                     sampling up to T = 10,000 on linear and log time axes
All curves are averages over seeded simulated runs; 'expected reward of the arm
chosen' is mu_{A_t} averaged over runs (no smoothing).
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import lmstyle as lm

lm.setup(accent="0E6251")
A = lm.ACCENT
MU = np.array([0.30, 0.50, 0.60])
K = 3
GAPS = MU.max() - MU


def simulate(policy, R, T, seed, eps=0.1):
    """Return the run-average of mu_{A_t} for t = 1..T."""
    rng = np.random.default_rng(seed)
    rows = np.arange(R)
    Q = np.zeros((R, K)); N = np.zeros((R, K)); S = np.zeros((R, K))
    exp_r = np.zeros(T)
    for t in range(T):
        if policy == "random":
            a = rng.integers(0, K, R)
        elif policy in ("greedy", "eps"):
            if t < K:                      # try every arm once
                a = np.full(R, t)
            else:
                g = (Q + rng.random((R, K)) * 1e-9).argmax(1)
                e = eps if policy == "eps" else 0.0
                a = np.where(rng.random(R) < e, rng.integers(0, K, R), g)
        elif policy == "ucb":
            if t < K:
                a = np.full(R, t)
            else:
                a = (Q + np.sqrt(2 * np.log(t) / N)).argmax(1)   # t pulls done
        elif policy == "ts":
            a = rng.beta(S + 1, N - S + 1).argmax(1)
        r = (rng.random(R) < MU[a]).astype(float)
        N[rows, a] += 1; S[rows, a] += r
        Q[rows, a] += (r - Q[rows, a]) / N[rows, a]
        exp_r[t] = MU[a].mean()
    return exp_r


COL = {"random": lm.GRAY, "greedy": lm.CORAL, "eps": lm.GOLD, "ucb": lm.PURPLE, "ts": A}

# ------------------------------------------------------------ regret picture
T1 = 1000
curves = {p: simulate(p, 2000, T1, seed=i) for i, p in enumerate(["random", "greedy", "eps", "ts"])}
for p, c in curves.items():
    print(p, "regret at 1000:", round((MU.max() - c).sum(), 1))

fig, (ax1, ax2) = lm.figure("wide", aspect=0.37, ncols=2, gridspec_kw=dict(wspace=0.3))
ts = np.arange(1, T1 + 1)
ax1.axhline(MU.max(), color=lm.INK, lw=1.0, ls=(0, (4, 2)))
ax1.text(T1, MU.max() + 0.006, r"$\mu^* = 0.6$", ha="right", va="bottom", fontsize=8)
ax1.fill_between(ts, curves["eps"], MU.max(), color=lm.GOLD, alpha=0.22, lw=0)
for p in ["random", "greedy", "eps", "ts"]:
    ax1.plot(ts, curves[p], color=COL[p], lw=1.0 if p != "ts" else 1.2)
ax1.set_xlim(0, T1)
ax1.set_ylim(0.40, 0.665)
ax1.set_xlabel("step $t$")
ax1.set_ylabel(r"expected reward  $\mathbb{E}[\mu_{A_t}]$")
ax1.text(T1, 0.452, "random", color=lm.GRAY, ha="right", va="top", fontsize=8)
ax1.text(T1, 0.526, "greedy", color=lm.CORAL, ha="right", va="top", fontsize=8)
ax1.text(570, 0.565, r"$\varepsilon$-greedy, $\varepsilon = 0.1$", color=lm.WARN, ha="center", va="top", fontsize=8)
lm.annotate(ax1, "Thompson sampling (Sec. 2.6)", xy=(420, curves["ts"][419]), xytext=(330, 0.497), color=A)
lm.annotate(ax1, "shaded gap = regret of $\\varepsilon$-greedy", xy=(45, 0.588), xytext=(170, 0.628),
            color=lm.WARN)
ax1.text(-0.14, 1.02, "(a)", transform=ax1.transAxes, fontsize=9, va="bottom")

for p in ["random", "greedy", "eps", "ts"]:
    ax2.plot(ts, np.cumsum(MU.max() - curves[p]), color=COL[p], lw=1.5)
ax2.set_xlim(0, T1)
ax2.set_ylim(0, 145)
ax2.set_xlabel("step $T$")
ax2.set_ylabel(r"cumulative regret  Regret$(T)$")
R = {p: np.cumsum(MU.max() - curves[p])[-1] for p in curves}
ax2.text(700, 0.1333 * 700 + 8, "random", color=lm.GRAY, fontsize=8, ha="right", va="bottom")
ax2.text(T1 * 0.97, R["greedy"] + 4, "greedy", color=lm.CORAL, fontsize=8, ha="right", va="bottom")
ax2.text(T1 * 0.97, R["eps"] + 4, r"$\varepsilon$-greedy", color=lm.WARN, fontsize=8, ha="right", va="bottom")
ax2.text(T1 * 0.97, R["ts"] - 4, "Thompson", color=A, fontsize=8, ha="right", va="top")
ax2.text(-0.14, 1.02, "(b)", transform=ax2.transAxes, fontsize=9, va="bottom")
lm.save(fig, __file__, "ch02_regret")

# ------------------------------------------------------------ showdown
T2, T3 = 10000, 100000
full = {p: np.cumsum(MU.max() - simulate(p, 500, T3, seed=10 + i))
        for i, p in enumerate(["greedy", "eps", "ucb", "ts"])}
show = {p: c[:T2] for p, c in full.items()}
for p, c in full.items():
    print(p, [round(c[i - 1], 1) for i in (100, 1000, 10000, 100000)])

fig, (ax1, ax2) = lm.figure("wide", aspect=0.37, ncols=2, gridspec_kw=dict(wspace=0.3))
ts = np.arange(1, T2 + 1)
names = {"greedy": "greedy", "eps": r"$\varepsilon$-greedy ($0.1$)", "ucb": "UCB1", "ts": "Thompson"}
ts3 = np.arange(1, T3 + 1)
for p in show:
    ax1.plot(ts, show[p], color=COL[p], lw=1.5)
    ax2.plot(ts3, full[p], color=COL[p], lw=1.5)
ax1.set_xlim(0, T2); ax1.set_ylim(0, 240)
ax1.set_xticks([0, 2500, 5000, 7500, 10000])
ax1.set_xticklabels(["0", "2,500", "5,000", "7,500", "10,000"])
ax1.set_xlabel("step $T$")
ax1.set_ylabel("cumulative regret")
xg = 3000
lm.annotate(ax1, f"greedy: {show['greedy'][-1]:.0f} by\n$T = 10{{,}}000$ (off the chart)",
            xy=(xg, show["greedy"][xg - 1]), xytext=(4200, 190), color=lm.CORAL)
ax1.text(T2, show["eps"][-1] + 8, names["eps"], color=lm.WARN, ha="right", va="bottom", fontsize=8)
ax1.text(T2, show["ucb"][-1] - 10, "UCB1", color=lm.PURPLE, ha="right", va="top", fontsize=8)
ax1.text(T2, show["ts"][-1] + 6, "Thompson", color=A, ha="right", va="bottom", fontsize=8)
ax1.text(-0.14, 1.02, "(a)", transform=ax1.transAxes, fontsize=9, va="bottom")

ax2.set_xscale("log")
ax2.set_xlim(1, T3); ax2.set_ylim(0, 300)
ax2.set_xlabel("step $T$ (log scale)")
ax2.text(1.4, 292, "on a log time axis,\nregret growing like $\\ln T$\nis a straight line;\n"
         "linear regret\nshoots upward", fontsize=8, color=lm.INK, va="top")
ax2.text(T3 * 0.7, full["ucb"][-1] + 8, "UCB1", color=lm.PURPLE, ha="right", va="bottom", fontsize=8)
ax2.text(T3 * 0.7, full["ts"][-1] + 8, "Thompson", color=A, ha="right", va="bottom", fontsize=8)
ax2.text(1.15e4, 230, r"$\varepsilon$-greedy", color=lm.WARN, ha="right", va="center", fontsize=8)
ax2.text(2.1e3, 150, "greedy", color=lm.CORAL, ha="right", va="center", fontsize=8)
ax2.text(-0.14, 1.02, "(b)", transform=ax2.transAxes, fontsize=9, va="bottom")
lm.save(fig, __file__, "ch02_showdown")
