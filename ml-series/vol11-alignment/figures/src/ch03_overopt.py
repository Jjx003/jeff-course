"""Ch 3: overoptimisation -- a reward model that learned "longer is better".

Synthetic world. A response has a hidden quality q and a (standardised) length
z; under the base policy (q, z) are standard normal with correlation 0.6
(longer answers tend to be better). Gold (true) reward: q - 0.25 z^2, so
padding beyond a moderate length hurts. A linear reward model sees length z
exactly but quality only through a noisy signal q + nu, nu ~ N(0, tau^2); it
is fitted to 20,000 comparisons labelled by Bradley-Terry with the gold
reward. Weak RM: tau = 1.5; strong RM: tau = 0.5.
(a) Gold reward vs. length under the base policy (dots: 1,500 samples; line:
the binned mean of 10^6 samples, which equals 0.6 z - 0.25 z^2; dashed:
that formula continued beyond the data)
and the weak RM's average score vs. length (aligned at z = 0).
(b) Best-of-n selection by each RM: expected RM score of the winner and its
expected gold reward, against KL = log n - (n-1)/n. Also: selecting on gold.
Monte Carlo with ~2x10^6 samples per n (seeded).
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
from scipy.optimize import minimize
import lmstyle as lm

lm.setup(accent="2E86C1")
sig = lambda z: 1 / (1 + np.exp(-z))
RHO, C = 0.6, 0.25
gold = lambda q, z: q - C * z ** 2


def sample(rng, shape):
    q = rng.standard_normal(shape)
    return q, RHO * q + np.sqrt(1 - RHO ** 2) * rng.standard_normal(shape)


def fit_rm(tau, rng, N=20000):
    (q1, z1), (q2, z2) = sample(rng, N), sample(rng, N)
    dX = np.c_[q1 + tau * rng.standard_normal(N) - q2 - tau * rng.standard_normal(N), z1 - z2]
    y = rng.random(N) < sig(gold(q1, z1) - gold(q2, z2))

    def f(w):
        m = dX @ w
        s = np.where(y, m, -m)
        return np.mean(np.logaddexp(0, -s)), dX.T @ (-(2 * y - 1) * sig(-s)) / N
    return minimize(f, np.zeros(2), jac=True).x


rng = np.random.default_rng(11)
rms = {"weak": (1.5, fit_rm(1.5, rng)), "strong": (0.5, fit_rm(0.5, rng))}
for k, (tau, w) in rms.items():
    print(k, "tau", tau, "weights (quality signal, length)", w.round(3))

ns = np.unique(np.round(np.logspace(0, np.log10(16384), 15)).astype(int))
kl = np.log(ns) - (ns - 1) / ns
out = {k: ([], []) for k in rms}
ideal, zwin = [], []
for n in ns:
    T = max(150, int(2e6 / n))
    q, z = sample(rng, (T, n))
    G = gold(q, z)
    ar = np.arange(T)
    ideal.append(G.max(1).mean())
    for k, (tau, w) in rms.items():
        P = w[0] * (q + tau * rng.standard_normal((T, n))) + w[1] * z
        i = P.argmax(1)
        out[k][0].append(P[ar, i].mean())
        out[k][1].append(G[ar, i].mean())
        if k == "weak":
            zwin.append(z[ar, i].mean())
for k in out:
    print(k, "gold:", np.round(out[k][1], 2))
print("winner length (weak):", dict(zip(ns, np.round(zwin, 2))))
print("ideal:", np.round(ideal, 2))

fig, (a1, a2) = lm.figure("wide", aspect=0.40, ncols=2,
                          gridspec_kw=dict(width_ratios=[1, 1.2], wspace=0.28))
qs, zs = sample(np.random.default_rng(5), 1500)
a1.scatter(zs, gold(qs, zs), s=3, color=lm.GRAY, alpha=0.3, lw=0)
qb, zb = sample(np.random.default_rng(6), 1_000_000)
edges = np.linspace(-3, 3.2, 32)
mid = (edges[1:] + edges[:-1]) / 2
idx = np.digitize(zb, edges) - 1
gb = gold(qb, zb)
mg = np.array([gb[idx == j].mean() for j in range(len(mid))])
tau, w = rms["weak"]
sb = w[0] * (qb + tau * np.random.default_rng(8).standard_normal(len(qb))) + w[1] * zb
ms = np.array([sb[idx == j].mean() for j in range(len(mid))])
off = np.interp(0, mid, mg) - np.interp(0, mid, ms)
zz = np.linspace(-3, 3.7, 200)
slope = np.polyfit(mid, ms, 1)[0]
a1.plot(zz, np.interp(0, mid, mg) + slope * zz, color=lm.PURPLE, lw=1.6)
a1.plot(mid, mg, color=lm.GREEN, lw=1.9)
zz2 = np.linspace(3.1, 3.7, 50)
a1.plot(zz2, RHO * zz2 - C * zz2 ** 2 + np.interp(0, mid, mg), color=lm.GREEN, lw=1.4, ls=(0, (3, 2)))
a1.text(3.85, np.interp(0, mid, mg) + slope * 3.7 - 0.45, "reward model:\n\u201clonger is\nbetter\u201d",
        color=lm.PURPLE, fontsize=7.5, va="center")
a1.text(3.95, RHO * 3.7 - C * 3.7 ** 2 + np.interp(0, mid, mg), "truth:\ngood length\nthen padding",
        color=lm.GREEN, fontsize=7.5, va="center")
zw = zwin[list(ns).index(4096)] if 4096 in ns else zwin[-2]
a1.axvspan(-2, 2, color=lm.ACCENT, alpha=0.06, lw=0)
a1.text(0, 2.3, "where the comparison data live", fontsize=7, color=lm.ACCENT, ha="center")
a1.set_xlim(-3.2, 6.2)
a1.set_ylim(-4.2, 2.7)
a1.spines["bottom"].set_bounds(-3, 3.7)
a1.set_xticks([-2, 0, 2, 4])
a1.set_xlabel("response length (standardised)")
a1.set_ylabel("gold reward")
a1.set_title("(a) what the reward model learned", loc="left", fontsize=8.5)

cw, cs_ = lm.CORAL, lm.ACCENT
a2.plot(kl, ideal, color=lm.GREEN, lw=1.1, ls=(0, (4, 2)))
a2.plot(kl, out["weak"][0], color=cw, lw=1.1, ls=(0, (1, 1.3)))
for k, c in (("weak", cw), ("strong", cs_)):
    a2.plot(kl, out[k][1], color=c, lw=1.9)
a2.axhline(0, color="#CCCCCC", lw=0.6, zorder=0)
xe = kl[-1] + 0.15
a2.text(xe, ideal[-1], "select on gold", color=lm.GREEN, fontsize=7.3, va="center")
a2.text(xe, out["strong"][1][-1], "gold, strong RM", color=cs_, fontsize=7.3, va="center")
a2.text(xe, out["weak"][1][-1], "gold, weak RM", color=cw, fontsize=7.3, va="center")
a2.text(xe, out["weak"][0][-1], "weak RM's\nown score", color=cw, fontsize=7.3, va="center")
j = int(np.argmax(out["weak"][1]))
lm.annotate(a2, "peak: more optimisation\nnow makes it worse", xy=(kl[j], out["weak"][1][j]),
            xytext=(0.6, 3.0), color=cw)
a2.set_xlim(0, 12.2)
a2.spines["bottom"].set_bounds(0, kl[-1])
a2.set_ylim(-0.6, 3.7)
a2.set_xticks([0, 2, 4, 6, 8])
a2.set_xlabel("optimisation pressure: KL from the base (nats)")
a2.set_ylabel("expected score of the winner")
a2.set_title("(b) proxy up, gold up \u2026 then down", loc="left", fontsize=8.5)
lm.save(fig, __file__, "ch03_overopt")
