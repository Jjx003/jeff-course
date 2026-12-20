"""Ch06: REINFORCE on the short corridor, and what a baseline does to it.

Corridor as in ch06_corridor.py; policy P(right) = sigmoid(theta).
REINFORCE update per episode: theta += alpha * sum_t (G_t - b_t) * dlogpi(a_t)/dtheta,
with G_t the reward-to-go (gamma = 1).

Figure ch06_reinforce: 30 seeded runs without a baseline, alpha = 1e-3,
  starting from P(right) = 0.2.
Figure ch06_variance: the one-episode gradient estimate at p = 0.3, from
  40,000 seeded episodes: (a) histograms with no baseline and with the
  true state values v(s) as baseline; (b) its standard deviation against a
  constant baseline b.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib.pyplot as plt
import lmstyle as lm
lm.setup(accent="0E6251")

PSTAR = 2 - np.sqrt(2)
J = lambda p: -2 * (2 - p) / (p * (1 - p))


def episode(p, rng):
    s, S, A = 0, [], []
    while s != 3:
        right = rng.random() < p
        S.append(s); A.append(right)
        moved_right = (not right) if s == 1 else right
        s = max(s + (1 if moved_right else -1), 0)
    return np.array(S), np.array(A)


def values(p):
    A = np.array([[p, -p, 0], [-p, 1, -(1 - p)], [0, -(1 - p), 1]])
    return np.linalg.solve(A, -np.ones(3))


def run(alpha, E, seed):
    rng = np.random.default_rng(seed)
    th, out = np.log(0.2 / 0.8), []
    for _ in range(E):
        p = 1 / (1 + np.exp(-th))
        S, A = episode(p, rng)
        T = len(A)
        G = -(T - np.arange(T)).astype(float)
        th += alpha * np.sum(G * np.where(A, 1 - p, -p))
        out.append(1 / (1 + np.exp(-th)))
    return np.array(out)


# ---------------------------------------------------------------- learning curves
E = 2000
P = np.array([run(1e-3, E, s) for s in range(30)])
print("mean p at 200/1000/2000 episodes:", P[:, [199, 999, -1]].mean(0).round(3))
fig, ax = lm.figure("text", aspect=0.5)
ep = np.arange(1, E + 1)
for row in P:
    ax.plot(ep, row, color=lm.ACCENT, lw=0.5, alpha=0.18)
ax.plot(ep, P[3], color=lm.ACCENT, lw=0.9, alpha=0.8)
ax.plot(ep, P.mean(0), color=lm.INK, lw=1.6)
ax.axhline(PSTAR, color=lm.CORAL, lw=1.0, ls=(0, (4, 2)))
lm.annotate(ax, "optimum $p^* = 0.586$", xy=(1650, PSTAR), xytext=(1380, 0.2), color=lm.CORAL)
lm.annotate(ax, "average of 30 runs", xy=(330, P.mean(0)[329]), xytext=(520, 0.27))
lm.annotate(ax, "one run", xy=(1180, P[3][1179]), xytext=(1250, 0.32), color=lm.ACCENT)
ax.set_xlim(0, E); ax.set_ylim(0.15, 0.75)
ax.set_xlabel("episode"); ax.set_ylabel("$P(\\mathrm{right})$")
lm.save(fig, __file__, "ch06_reinforce")

# ---------------------------------------------------------------- variance vs baseline
p = 0.3
v = values(p)
rng = np.random.default_rng(1)
eps = [episode(p, rng) for _ in range(40_000)]
h = 1e-6
g_exact = (J(p + h) - J(p - h)) / (2 * h) * p * (1 - p)


def estimates(bfun):
    out = np.empty(len(eps))
    for i, (S, A) in enumerate(eps):
        T = len(A)
        G = -(T - np.arange(T)).astype(float)
        out[i] = np.sum((G - bfun(S)) * np.where(A, 1 - p, -p))
    return out


g0 = estimates(lambda S: 0.0)
gv = estimates(lambda S: v[S])
bs = np.linspace(-45, 15, 31)
stds = np.array([estimates(lambda S, b=b: b).std() for b in bs])
print(f"v = {v.round(2)}, exact grad = {g_exact:.3f}")
print(f"no baseline: mean {g0.mean():.2f} sd {g0.std():.1f}; v(s): mean {gv.mean():.2f} sd {gv.std():.1f}")
print(f"best constant b = {bs[stds.argmin()]:.0f}, sd {stds.min():.1f}; variance ratio {g0.var()/gv.var():.2f}")

fig, (a1, a2) = plt.subplots(1, 2, figsize=(lm.WIDTHS["wide"], 2.5))
fig.subplots_adjust(wspace=0.3)
bins = np.linspace(-120, 140, 66)
a1.hist(g0, bins=bins, density=True, color=lm.CORAL, alpha=0.18, lw=0)
a1.hist(g0, bins=bins, density=True, color=lm.CORAL, histtype="step", lw=1.0)
a1.hist(gv, bins=bins, density=True, color=lm.ACCENT, alpha=0.22, lw=0)
a1.hist(gv, bins=bins, density=True, color=lm.ACCENT, histtype="step", lw=1.0)
a1.axvline(g_exact, color=lm.INK, lw=0.9, ls=(0, (2, 1.5)))
lm.annotate(a1, f"true gradient {g_exact:.1f}", xy=(g_exact, 0.03), xytext=(38, 0.034))
a1.text(60, 0.008, f"no baseline\nsd {g0.std():.0f}", color=lm.CORAL, fontsize=7.5)
a1.text(-118, 0.022, f"baseline $v_\\pi(s)$\nsd {gv.std():.0f}", color=lm.ACCENT, fontsize=7.5)
a1.set_xlim(-120, 140); a1.set_yticks([])
a1.set_xlabel("one-episode gradient estimate"); a1.set_ylabel("frequency")
a1.set_title("(a) same average, different spread", fontsize=8.5, loc="left")

a2.plot(bs, stds, color=lm.ACCENT, lw=1.8)
a2.axhline(gv.std(), color=lm.ACCENT, lw=0.9, ls=(0, (3, 2)))
a2.text(-44, gv.std() - 4.5, "state-dependent baseline $v_\\pi(s)$", color=lm.ACCENT, fontsize=7.5)
a2.plot([0], [g0.std()], "o", color=lm.CORAL, ms=4.5, zorder=5)
lm.annotate(a2, "no baseline", xy=(0, g0.std()), xytext=(-12, 68), color=lm.CORAL)
a2.axvline(J(p), color="#AAAAAA", lw=0.6, ls=(0, (2, 2)))
a2.text(J(p) - 1, 76, "$J = -16.2$", fontsize=7.5, color="#777777", ha="right")
a2.set_xlim(-45, 15); a2.set_ylim(15, 80)
a2.set_xlabel("constant baseline $b$"); a2.set_ylabel("standard deviation")
a2.set_title("(b) spread against the baseline", fontsize=8.5, loc="left")
lm.save(fig, __file__, "ch06_variance")
