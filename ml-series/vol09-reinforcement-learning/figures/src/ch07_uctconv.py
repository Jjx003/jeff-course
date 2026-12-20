"""Ch07: UCT escapes the trap that fools flat Monte Carlo.
Position TRAP (O to move). Winning moves: the corners 0 and 8.
(a) one UCT run (c = sqrt 2): share of root visits going to each move as the
    number of simulations grows.
(b) over 120 seeded runs: the fraction of runs whose most-visited root move is
    a winning move, after n simulations, for flat Monte Carlo (UCB1 over the
    root moves, each pull one random playout) and for UCT.
"""
import sys, pathlib, time
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np
import lmstyle as lm
import ch07_common as C

lm.setup(accent="0E6251")
ACC = lm.ACCENT
b = C.TRAP
ms = C.moves(b)
WIN = {0, 8}
t0 = time.time()

# ---------------------------------------------------------------- (a) one run
rng = np.random.default_rng(3)
root = C.Node(b)
T = 4000
share = np.zeros((T, len(ms)))
for t in range(T):
    C.uct_simulate(root, rng)
    for j, m in enumerate(ms):
        share[t, j] = root.kids[m].N if m in root.kids else 0
share /= np.maximum(share.sum(1, keepdims=True), 1)
print("final visits", {m: root.kids[m].N for m in ms},
      "Q", {m: round(root.kids[m].W / root.kids[m].N, 3) for m in ms})

# ---------------------------------------------------------------- (b) many runs
checks = np.unique(np.round(np.logspace(np.log10(10), np.log10(10000), 18)).astype(int))
R = 100
hit = {"uct": np.zeros(len(checks)), "flat": np.zeros(len(checks))}
for r in range(R):
    rng = np.random.default_rng(1000 + r)
    root = C.Node(b); k = 0
    for t in range(1, checks[-1] + 1):
        C.uct_simulate(root, rng)
        if t == checks[k]:
            best = max(root.kids, key=lambda m: (root.kids[m].N, rng.random()))
            hit["uct"][k] += best in WIN; k += 1
    rng = np.random.default_rng(5000 + r)
    # flat MC: one long UCB1 run, read off at the checkpoints
    N = {m: 0 for m in ms}; W = {m: 0.0 for m in ms}; k = 0
    for t in range(1, checks[-1] + 1):
        if t <= len(ms):
            m = ms[t - 1]
        else:
            lt = np.log(t)
            m = max(ms, key=lambda a: W[a] / N[a] + np.sqrt(2 * lt / N[a]))
        W[m] += 1.0 - C.rollout(C.play(b, m), rng); N[m] += 1
        if t == checks[k]:
            best = max(ms, key=lambda a: (N[a], rng.random()))
            hit["flat"][k] += best in WIN; k += 1
for key in hit:
    hit[key] /= R
print("checks", list(checks))
print("uct ", np.round(hit["uct"], 2))
print("flat", np.round(hit["flat"], 2))
print("time %.1fs" % (time.time() - t0))

fig, (ax, bx) = lm.figure("wide", aspect=0.38, ncols=2,
                          gridspec_kw=dict(wspace=0.32))
cols = {0: lm.GREEN, 8: "#8CCB9C", 4: lm.CORAL, 2: "#F0A58F", 3: "#C9CED4", 7: "#AEB4BB"}
x = np.arange(1, T + 1)
order = [0, 8, 4, 2, 3, 7]
stack = np.vstack([share[:, ms.index(m)] for m in order])
ax.stackplot(x, stack, colors=[cols[m] for m in order], lw=0)
ax.set_xscale("log"); ax.set_xlim(6, T); ax.set_ylim(0, 1)
ax.set_xlabel("simulations"); ax.set_ylabel("share of root visits")
cum = np.vstack([np.zeros(T), np.cumsum(stack, 0)])


def band_label(m, xpos, text, color, win=40):
    """Put a label at the middle of move m's band, averaged around xpos."""
    j = order.index(m); i = int(xpos) - 1
    lo, hi = max(i - win, 0), min(i + win, T - 1)
    y = 0.5 * (cum[j, lo:hi].mean() + cum[j + 1, lo:hi].mean())
    ax.text(xpos, y, text, fontsize=7.6, ha="center", va="center", color=color)


band_label(0, 1100, "corner 0 (wins)", "white")
band_label(8, 60, "corner 8 (wins)", "#1D5E30")
band_label(4, 60, "centre (loses)", "white")
ax.text(60, 0.88, "other moves (all lose)", fontsize=7.6, ha="center", va="center",
        color="#4D535B")
ax.set_title("(a) one UCT run: where the simulations go", fontsize=8.8, loc="left")

bx.plot(checks, hit["uct"], color=ACC, marker="o", ms=3.2, lw=1.6)
bx.plot(checks, hit["flat"], color=lm.CORAL, marker="o", ms=3.2, lw=1.6)
bx.set_xscale("log"); bx.set_ylim(-0.03, 1.03); bx.set_xlim(9, 11000)
bx.set_xlabel("simulations"); bx.set_ylabel("fraction of runs that\nchoose a winning move")
bx.text(40, 0.80, "UCT", color=ACC, fontsize=8.4)
bx.text(14, 0.10, "flat Monte Carlo\n(UCB1 at the root only)", color=lm.CORAL, fontsize=8.0)
bx.set_title("(b) %d runs per budget" % R, fontsize=8.8, loc="left")
lm.save(fig, __file__, "ch07_uctconv")
