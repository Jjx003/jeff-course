"""Ch08: offline RL on a gridworld logged dataset.

8 x 5 open grid, deterministic moves, reward -1 per step, episode ends at
the goal G = (7, 0); start S = (0, 0). No discounting (gamma = 1).
The dataset was logged by two behaviour policies, each taking a uniformly
random action with probability 0.15:
  * source 1 (100 episodes from S): a timid policy that goes right to
    column 3, climbs to the top row, crosses it and comes down column 7 to
    the goal (15 steps without slips);
  * source 2 (30 episodes from (3, 0)): go right, then down, to the goal.
Algorithms, all on the same fixed dataset (no further interaction):
  * behaviour cloning (BC): the most frequent logged action in each cell;
  * naive offline Q-learning: sweeps of the Q-learning update over the
    logged transitions until convergence, Q initialised to 0, max over all
    four actions in the target;
  * in-sample offline Q-learning: the same, but the max (and the final
    greedy choice) only ranges over actions that appear in the data.
Each learned policy is then run in the real grid (50-step cap, ties broken
at random, 200 evaluation episodes).

ch08_offline : (a) dataset coverage, (b) naive Q-learning, (c) in-sample
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
from collections import defaultdict
from matplotlib.patches import FancyBboxPatch
import lmstyle as lm

lm.setup(accent="0E6251")
ACC = lm.ACCENT
W, H = 8, 5
S, G = (0, 0), (7, 0)
MOV = {0: (0, 1), 1: (0, -1), 2: (-1, 0), 3: (1, 0)}      # up, down, left, right
EPS, CAP = 0.15, 40


def step(s, a):
    x, y = s[0] + MOV[a][0], s[1] + MOV[a][1]
    if not (0 <= x < W and 0 <= y < H):
        x, y = s
    return (x, y), -1.0, (x, y) == G


def timid(s):
    x, y = s
    if x == 7:
        return 1                                   # down column 7
    if y == 4:
        return 3                                   # across the top
    if x < 3 and y == 0:
        return 3                                   # along the bottom to column 3
    return 0                                       # otherwise climb


def direct(s):
    return 3 if s[0] < 7 else 1


def scripted(pol, start, rng):
    s, data = start, []
    for k in range(CAP):
        a = pol(s) if rng.random() > EPS else int(rng.integers(4))
        s2, r, d = step(s, a)
        data.append((s, a, r, s2, d))
        s = s2
        if d:
            break
    return data


rng = np.random.default_rng(0)
D = []
ret1 = []
for _ in range(100):
    ep = scripted(timid, S, rng); D += ep; ret1.append(len(ep))
for _ in range(30):
    D += scripted(direct, (3, 0), rng)
print(f"dataset: {len(D)} transitions; behaviour from S takes {np.mean(ret1):.1f} steps on average")

count = defaultdict(int)
visits = np.zeros((W, H))
for (s, a, r, s2, d) in D:
    count[(s, a)] += 1
    visits[s] += 1
seen = {s: [a for a in range(4) if count[(s, a)] > 0] for s in
        [(x, y) for x in range(W) for y in range(H)]}
print("state-action pairs in data: %d of %d" % (sum(v > 0 for v in count.values()), W * H * 4))
print("counts at (3,0):", [count[((3, 0), a)] for a in range(4)], "(up, down, left, right)")


def offline_q(in_sample, sweeps=200):
    Q = np.zeros((W, H, 4))
    for _ in range(sweeps):
        for (s, a, r, s2, d) in D:
            if d:
                tgt = r
            else:
                acts = seen[s2] if in_sample and seen[s2] else range(4)
                tgt = r + max(Q[s2][b] for b in acts)
            Q[s][a] += 0.5 * (tgt - Q[s][a])
    return Q


def policy_from_q(Q, in_sample):
    def pi(s, rng):
        acts = seen[s] if in_sample and seen[s] else list(range(4))
        q = np.array([Q[s][a] for a in acts])
        best = [a for a, v in zip(acts, q) if v == q.max()]
        return int(rng.choice(best))
    return pi


def bc_policy(s, rng):
    acts = seen[s] or list(range(4))
    c = np.array([count[(s, a)] for a in acts])
    return int(rng.choice([a for a, v in zip(acts, c) if v == c.max()]))


def evaluate(pi, n=200, seed=1):
    rng = np.random.default_rng(seed)
    rets, paths = [], []
    for _ in range(n):
        s, path = S, [S]
        for k in range(50):
            s, r, d = step(s, pi(s, rng))
            path.append(s)
            if d:
                break
        rets.append(-(len(path) - 1))
        paths.append((path, d))
    return np.array(rets), paths


Qn, Qi = offline_q(False), offline_q(True)
pols = {"bc": bc_policy, "naive": policy_from_q(Qn, False), "insample": policy_from_q(Qi, True)}
results = {}
for k, pi in pols.items():
    rets, paths = evaluate(pi)
    succ = np.mean([d for _, d in paths])
    results[k] = (rets, paths)
    print(f"{k:9s}: mean return {rets.mean():6.1f}  reaches goal in {100*succ:.0f}% of runs")
print("Q-naive at S:", np.round(Qn[S], 2), " Q-in-sample at S:", np.round(Qi[S], 2))
print("naive greedy action at S has data count", [count[(S, a)] for a in range(4)])


# ------------------------------------------------------------------ figure
def board(ax, title):
    for x in range(W):
        for y in range(H):
            ax.add_patch(FancyBboxPatch((x + 0.05, y + 0.05), 0.9, 0.9,
                                        boxstyle="round,pad=0,rounding_size=0.1",
                                        fc="#F4F6F8", ec="#C9CED4", lw=0.5, zorder=0))
    for (x, y), t, col in ((S, "S", lm.INK), (G, "G", "#24713C")):
        ax.text(x + 0.5, y + 0.5, t, ha="center", va="center", fontsize=8, fontweight="bold",
                color=col, zorder=6, bbox=dict(boxstyle="circle,pad=0.16", fc="white",
                                               ec=col, lw=0.7))
    ax.set_xlim(0, W); ax.set_ylim(0, H); ax.set_aspect("equal"); ax.axis("off")
    ax.set_title(title, fontsize=8.3, pad=3)


def arrows(ax, pick, color, only_seen=False):
    for x in range(W):
        for y in range(H):
            s = (x, y)
            if s == G:
                continue
            a = pick(s)
            if a is None:
                continue
            dx, dy = MOV[a]
            unseen = count[(s, a)] == 0
            ax.annotate("", xy=(x + 0.5 + 0.28 * dx, y + 0.5 + 0.28 * dy),
                        xytext=(x + 0.5 - 0.28 * dx, y + 0.5 - 0.28 * dy),
                        arrowprops=dict(arrowstyle="-|>", lw=1.0, mutation_scale=7,
                                        color=lm.CORAL if unseen else color), zorder=3)


fig, axes = lm.figure("text", aspect=0.66, ncols=2, nrows=2,
                      gridspec_kw=dict(wspace=0.06, hspace=0.2))
axes = axes.ravel()
bb = dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.9)
# (a) data
ax = axes[0]
board(ax, "(a) the logged data")
vmax = visits.max()
cm = lm.cmap()
for x in range(W):
    for y in range(H):
        if visits[x, y] > 0:
            ax.add_patch(FancyBboxPatch((x + 0.05, y + 0.05), 0.9, 0.9,
                                        boxstyle="round,pad=0,rounding_size=0.1",
                                        fc=cm(0.08 + 0.5 * np.log1p(visits[x, y]) / np.log1p(vmax)),
                                        ec="#C9CED4", lw=0.5, zorder=1))
r1 = np.array([(0, 0), (3, 0), (3, 4), (7, 4), (7, 0)], float) + 0.5
ax.plot(r1[:, 0] - 0.1, r1[:, 1] + 0.1, color=lm.GOLD, lw=1.8, zorder=4)
ax.plot([3.5, 7.5], [0.38, 0.38], color=lm.PURPLE, lw=1.8, zorder=4)
ax.text(5.5, 3.75, "source 1 (100 episodes)", color="#9A6F0E", fontsize=7, ha="center",
        va="top", zorder=5, bbox=bb)
ax.text(5.5, 0.95, "source 2 (30)", color=lm.PURPLE, fontsize=7, ha="center",
        va="bottom", zorder=5, bbox=bb)


def greedy_pick(Q, in_sample):
    def f(s):
        acts = seen[s] if in_sample and seen[s] else list(range(4))
        if in_sample and not seen[s]:
            return None
        q = np.array([Q[s][a] for a in acts])
        return acts[int(np.argmax(q))]
    return f


def draw_path(ax, path, color, jitter=0.0, lw=2.0, rng=None):
    p = np.array(path, float) + 0.5
    if jitter:
        p += rng.uniform(-jitter, jitter, p.shape)
    ax.plot(p[:, 0], p[:, 1], color=color, lw=lw, alpha=0.9, zorder=4,
            solid_joinstyle="round")


def bc_pick(s):
    acts = seen[s]
    if not acts:
        return None
    return acts[int(np.argmax([count[(s, a)] for a in acts]))]


ax = axes[1]
board(ax, "(b) behaviour cloning: %d steps" % -results["bc"][0].mean())
arrows(ax, bc_pick, ACC)
draw_path(ax, results["bc"][1][0][0], lm.GOLD)
ax = axes[2]
board(ax, "(c) naive offline Q-learning")
arrows(ax, greedy_pick(Qn, False), ACC)
draw_path(ax, results["naive"][1][0][0][:30], lm.CORAL, jitter=0.13, lw=1.2,
          rng=np.random.default_rng(3))
ax = axes[3]
board(ax, "(d) in-data Q-learning: %d steps" % -results["insample"][0].mean())
arrows(ax, greedy_pick(Qi, True), ACC)
draw_path(ax, results["insample"][1][0][0], ACC)
lm.save(fig, __file__, "ch08_offline")
