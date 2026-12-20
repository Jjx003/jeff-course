"""Ch04: cliff walking (4 x 12 grid; -1 per step, -100 and back to the
start for stepping off the cliff). eps-greedy with eps = 0.1, alpha = 0.5,
Q initialised to 0, 50 runs of 500 episodes.

ch04_cliff_paths  : the board and the greedy route each method ends up with
ch04_cliff_curves : reward per episode while learning (what the agent earns
                    while exploring), averaged over runs and smoothed
"""
import sys, pathlib
from collections import Counter
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyBboxPatch
import lmstyle as lm
import ch04_common as C

lm.setup(accent="0E6251")
ACC = lm.ACCENT
RUNS, EPI = 50, 500
rng = np.random.default_rng(0)
methods = [("q", "Q-learning", lm.CORAL), ("esarsa", "Expected SARSA", lm.PURPLE),
           ("sarsa", "SARSA", ACC)]
curves, paths = {}, {}
for m, _, _ in methods:
    sums, ps = [], []
    for run in range(RUNS):
        Q, s = C.cliff_run(m, EPI, rng)
        sums.append(s)
        ps.append(tuple(C.cliff_greedy_path(Q)[0]))
    curves[m] = np.mean(sums, axis=0)
    cnt = Counter(ps)
    paths[m] = list(cnt.most_common(1)[0][0])
    rets = Counter(-(len(p) - 1) for p in ps)
    print("%-7s online mean (last 100 eps) %.1f; greedy route lengths %s"
          % (m, curves[m][-100:].mean(), dict(rets)))


# ----------------------------------------- exact check: the best route for an
# agent that keeps exploring. Evaluate eps-greedy policies with the model and
# improve them until they stop changing (policy iteration over eps-greedy
# policies); also evaluate "go up k rows, across, down" for k = 1, 2, 3.
def eps_policy_eval(greedy, eps=0.1):
    nS = C.CW * C.CH
    P, R = np.zeros((nS, 4, nS)), np.zeros((nS, 4))
    for x in range(C.CW):
        for y in range(C.CH):
            c = (x, y)
            if (y == 0 and 1 <= x <= 10) or c == C.C_GOAL:
                continue                       # cliff cells / goal: absorbing, 0
            for a in range(4):
                c2, r, _ = C.cliff_step(c, a)
                P[C.cliff_s(c), a, C.cliff_s(c2)] = 1.0
                R[C.cliff_s(c), a] = r
    pi = np.full((nS, 4), eps / 4)
    pi[np.arange(nS), greedy] += 1 - eps
    Pp, rp = np.einsum("sa,sat->st", pi, P), (pi * R).sum(1)
    v = np.linalg.solve(np.eye(nS) - Pp, rp)
    return v, R + P @ v


greedy = np.zeros(C.CW * C.CH, int)
for _ in range(50):
    v, q = eps_policy_eval(greedy)
    if (q.argmax(1) == greedy).all():
        break
    greedy = q.argmax(1)
print("best eps-greedy route: %d steps, value %.2f"
      % (len(C.cliff_greedy_path(np.eye(4)[greedy])[0]) - 1, v[0]))
for k in (1, 2, 3):
    g = np.zeros(C.CW * C.CH, int)             # 0 U, 1 D, 3 R
    for x in range(C.CW):
        for y in range(C.CH):
            g[C.cliff_s((x, y))] = (0 if y < k and x < 11 else
                                    1 if x == 11 or y > k else 3)
    print("route %d row(s) up: eps-greedy value %.2f" % (k, eps_policy_eval(g)[0][0]))
# SARSA with a gentler step size settles on that route too
lens = Counter(len(C.cliff_greedy_path(C.cliff_run("sarsa", 3000, rng, alpha=0.05)[0])[0]) - 1
               for _ in range(20))
print("SARSA, alpha = 0.05, 3000 episodes, 20 runs: greedy route lengths", dict(lens))

# ------------------------------------------------------------------ paths
fig, ax = lm.figure("text", aspect=0.42)
for x in range(C.CW):
    for y in range(C.CH):
        cliff = y == 0 and 1 <= x <= 10
        fc = "#F6D5CC" if cliff else "#F4F6F8"
        ec = lm.CORAL if cliff else "#C9CED4"
        ax.add_patch(FancyBboxPatch((x + 0.05, y + 0.05), 0.9, 0.9,
                                    boxstyle="round,pad=0,rounding_size=0.08",
                                    fc=fc, ec=ec, lw=0.6))
ax.text(5.98, 0.5, "the cliff:  $-100$, back to start", ha="center", va="center",
        fontsize=7.8, color="#A63A1C", zorder=5,
        bbox=dict(boxstyle="round,pad=0.25", fc="#F6D5CC", ec=lm.CORAL, lw=0.6))
ax.text(0.5, 0.5, "S", ha="center", va="center", fontsize=9, fontweight="bold",
        zorder=6, bbox=dict(boxstyle="circle,pad=0.25", fc="white", ec=lm.INK, lw=0.7))
ax.text(11.5, 0.5, "G", ha="center", va="center", fontsize=9, fontweight="bold",
        color="#24713C", zorder=6,
        bbox=dict(boxstyle="circle,pad=0.25", fc="white", ec=lm.GREEN, lw=0.7))
offs = {"q": 0.14, "esarsa": 0.0, "sarsa": -0.14}
for m, name, col in methods:
    p = np.array(paths[m], float) + 0.5
    p[:, 0] += np.where(p[:, 0] < 6, offs[m], -offs[m])
    ax.plot(p[:, 0], p[:, 1], color=col, lw=2.2, solid_joinstyle="round",
            zorder=3, alpha=0.95)
    n = len(paths[m]) - 1
    top = p[:, 1].max()
    ax.text(6.0, top, f"{name}: {n} steps", ha="center", va="center",
            fontsize=7.6, color=col, zorder=4,
            bbox=dict(fc="white", ec=col, lw=0.6, boxstyle="round,pad=0.3"))
ax.set_xlim(-0.05, C.CW + 0.05)
ax.set_ylim(-0.05, C.CH + 0.12)
ax.set_aspect("equal")
ax.axis("off")
lm.save(fig, __file__, "ch04_cliff_paths")

# ------------------------------------------------------------------ curves
def smooth(y, k=10):
    c = np.convolve(y, np.ones(k) / k, mode="valid")
    return np.arange(k - 1, len(y)) + 1, c


fig, ax = lm.figure("text", aspect=0.52)
for m, name, col in methods:
    x, y = smooth(curves[m])
    ax.plot(x, y, color=col, lw=1.5)
    ax.text(505, y[-1], name, color=col, fontsize=7.6, va="center")
ax.set_ylim(-110, 0)
ax.set_xlim(0, 500)
ax.set_xlabel("episode")
ax.set_ylabel("sum of rewards in episode\n(%d runs, smoothed)" % RUNS)
ax.axhline(-13, color=lm.GRAY, lw=0.8, ls=(0, (3, 2)))
ax.text(8, -9.0, "best possible: $-13$ (the edge, no exploring)", fontsize=7.2,
        color=lm.GRAY)
lm.save(fig, __file__, "ch04_cliff_curves")
