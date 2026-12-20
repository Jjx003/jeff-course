"""Ch04: Q-learning in the slippery bridge gridworld.

ch04_qgrid  : greedy policy and max_a Q(s,a) after 10, 100, 1000, 10000
              episodes of one run (alpha = 0.1, eps = 0.1, Q initialised to 0)
ch04_qcurve : value of the greedy policy at S (exact evaluation), averaged
              over 20 runs, against episodes; plus the online return.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
import lmstyle as lm
import ch04_common as C

lm.setup(accent="0E6251")
ACC = lm.ACCENT
vstar, qstar = C.grid_value_iteration()
s0 = C.IDX[C.START]


P_ALL, R_ALL = C.grid_mdp()
NS = len(C.CELLS)


def greedy_value(Q, H=100):
    """Exact expected return from S of the greedy policy, with episodes cut
    off after H steps (so that policies that wander forever score badly but
    finitely)."""
    pi = Q.argmax(1)
    Pp = P_ALL[np.arange(NS), pi] * (~C.TERM)[None, :]
    rp = R_ALL[np.arange(NS), pi] * (~C.TERM)
    v = np.zeros(NS)
    for _ in range(H):
        v = rp + Pp @ v
    return v[s0]


def run(rng, episodes, checkpoints, alpha=0.1, eps=0.1):
    env = C.Grid(rng)
    Q = np.zeros((env.nS, 4))
    snaps, online = {}, np.zeros(episodes)
    for ep in range(1, episodes + 1):
        s, G = env.reset(), 0.0
        while True:
            a = C.eps_greedy(Q[s], eps, rng)
            s2, r, done = env.step(s, a)
            G += r
            target = r + (0.0 if done else Q[s2].max())
            Q[s, a] += alpha * (target - Q[s, a])
            s = s2
            if done:
                break
        online[ep - 1] = G
        if ep in checkpoints:
            snaps[ep] = Q.copy()
    return snaps, online


# ------------------------------------------------------------ strip (one run)
cks = [10, 100, 1000, 10000]
snaps, _ = run(np.random.default_rng(2), 10000, cks)
for k in cks:
    Q = snaps[k]
    agree = (Q.argmax(1) == qstar.argmax(1))[~C.TERM].mean()
    print("after %5d: max Q at S %.2f, greedy-policy value %.3f, agree %.2f"
          % (k, Q[s0].max(), greedy_value(Q), agree))
print("v*(S) = %.3f" % vstar[s0])

cm = C.value_cmap()
norm = Normalize(-10, 10)
fig, axes = plt.subplots(2, 2, figsize=(lm.WIDTHS["text"], 3.55),
                         gridspec_kw=dict(wspace=0.06, hspace=0.16))
panels = [(snaps[k], f"({'abc'[n]}) after {k:,} episodes") for n, k in enumerate(cks[1:])]
panels.append((qstar, "(d) optimal, from Chapter 3"))
for ax, (Q, title) in zip(axes.ravel(), panels):
    vals = Q.max(1)
    C.draw_bridge(ax, values=vals, norm=norm, cmap=cm, text=False, fs=6.8)
    C.draw_arrows(ax, Q.argmax(1), lm.INK, values=vals, norm=norm, cy=0.5,
                  L=0.46, lw=0.9)
    ax.set_title(title, fontsize=7.8, pad=2,
                 color=ACC if "optimal" in title else lm.INK)
lm.save(fig, __file__, "ch04_qgrid")

# ------------------------------------------------------------ curve (20 runs)
RUNS, EPI = 20, 10000
cks = sorted(set(np.unique(np.round(np.logspace(0, 4, 41)).astype(int))))
gv = np.zeros((RUNS, len(cks)))
on = np.zeros((RUNS, EPI))
rng = np.random.default_rng(7)
for i in range(RUNS):
    sn, online = run(rng, EPI, set(cks))
    gv[i] = [greedy_value(sn[k]) for k in cks]
    on[i] = online
med = np.median(gv, axis=0)
lo = np.percentile(gv, 25, axis=0)
hi = np.percentile(gv, 75, axis=0)
print("median greedy value at 10, 100, 1000, 10000:",
      [round(med[cks.index(k)], 3) for k in (10, 100, 1000, 10000)])
# online return, smoothed in log-spaced windows
edges = np.unique(np.round(np.logspace(0, 4, 30)).astype(int))
oc, om = [], []
for a, b in zip(edges[:-1], edges[1:]):
    oc.append(np.sqrt(a * b))
    om.append(on[:, a - 1:b - 1].mean())
print("online return last 1000 episodes: %.3f" % on[:, -1000:].mean())

fig, ax = lm.figure("text", aspect=0.56)
ax.set_xscale("log")
ax.axhline(vstar[s0], color=lm.INK, lw=0.9, ls=(0, (4, 2)))
ax.text(1.1, vstar[s0] + 0.35, "optimal: $v_*(\\mathrm{S}) = %.2f$" % vstar[s0],
        fontsize=7.5, color=lm.INK)
ck = np.array(cks)
ax.fill_between(ck, np.maximum(lo, -30), hi, color=ACC, alpha=0.15, lw=0)
ax.plot(ck, np.maximum(med, -30), color=ACC, lw=1.7)
ax.plot(oc, om, color=lm.CORAL, lw=1.5)
ax.set_ylim(-20, 1)
ax.set_xlim(1, 10000)
ax.set_xlabel("episodes of experience")
ax.set_ylabel("return from S")
lm.annotate(ax, "value of the greedy policy\n(median and middle\nhalf of 20 runs)",
            (330, med[np.searchsorted(ck, 330)]), (1.3, -8.0), color=ACC)
ax.annotate("", xy=(1.25, -19.7), xytext=(1.25, -12.6),
            arrowprops=dict(arrowstyle="-|>", color=lm.GRAY, lw=0.8))
ax.text(1.45, -16.2, "before ~100 episodes, both\ncurves are far below the chart\n"
        "(median greedy value at\n10 episodes: $%.0f$)" % med[cks.index(10)],
        fontsize=7.2, color=lm.GRAY, va="center")
lm.annotate(ax, "return actually earned while\nexploring ($\\varepsilon = 0.1$)",
            (oc[-4], om[-4]), (330, -9.5), color=lm.CORAL)
lm.save(fig, __file__, "ch04_qcurve")
