"""Ch07: a tiny AlphaZero learns tic-tac-toe from scratch (NumPy, ~30 s).

Network: 18 inputs (own stones, opponent stones) -> 64 -> 64 ReLU -> 9 policy
logits (illegal moves masked) and a tanh value. Search: PUCT, c_puct = 1.5.
Self-play: 30 games per iteration, 32 simulations per move, Dirichlet noise
(alpha = 1, eps = 0.25) at the root, moves sampled from visit counts for the
first 3 moves and greedy afterwards. Training: 200 Adam steps (batch 64, lr
2e-3, L2 1e-4) per iteration on the last 8,000 positions, loss
(z - v)^2 - pi^T log p.  72 iterations.

ch07_selfplay : (a) share of decisive positions (where some legal move is a
                mistake) on which the raw network's top move / a 16-simulation
                search's top move is minimax-optimal; (b) fraction of games
                lost (out of 80) against a perfect player (random among optimal moves).
ch07_improve  : on the trap position, the final network's prior p and the
                visit distribution of a 50-simulation search.
"""
import sys, pathlib, time
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np
import matplotlib.patches as mp
import lmstyle as lm
import ch07_common as C

lm.setup(accent="0E6251")
ACC = lm.ACCENT
rng = np.random.default_rng(0)
t0 = time.time()
pos = C.all_positions()
nonterm = sorted(b for b in pos if C.moves(b))
opt = {b: {m for m in C.moves(b) if -C.negamax(C.play(b, m)) == C.negamax(b)} for b in nonterm}
dec = [b for b in nonterm if len(opt[b]) < len(C.moves(b))]
sub = [dec[i] for i in rng.choice(len(dec), 500, replace=False)]
print("decisive positions", len(dec), "of", len(nonterm),
      "; random legal move is optimal on %.3f of them"
      % np.mean([len(opt[b]) / len(C.moves(b)) for b in dec]))
net = C.Net(rng)
buf = []
NS = 16


def selfplay(nsim):
    b = "." * 9; hist = []
    while C.moves(b):
        n, _ = C.puct_search(net, b, nsim, rng, noise=True)
        a = rng.choice(9, p=n / n.sum()) if len(hist) < 3 else int(np.argmax(n + rng.random(9) * 1e-3))
        hist.append((b, n / n.sum())); b = C.play(b, a)
    w = C.winner(b)
    return [(C.encode(s), np.array([c == "." for c in s]), pi,
             0.0 if w is None else (1.0 if C.player(s) == w else -1.0)) for s, pi in hist]


def agent_move(b, search):
    if search:
        n, _ = C.puct_search(net, b, NS, rng)
        return int(np.argmax(n + rng.random(9) * 1e-3))
    return int(np.argmax(net.predict(b)[0]))


def vs_perfect(search, G=80):
    lost = 0
    for g in range(G):
        b = "." * 9; me = "X" if g % 2 == 0 else "O"
        while C.moves(b):
            if C.player(b) == me:
                m = agent_move(b, search)
            else:
                o = sorted(opt[b]); m = o[rng.integers(len(o))]
            b = C.play(b, m)
        lost += C.winner(b) is not None and C.winner(b) != me
    return lost / G


def evaluate():
    raw = np.mean([int(np.argmax(net.predict(b)[0])) in opt[b] for b in dec])
    s = np.mean([int(np.argmax(C.puct_search(net, b, NS, rng)[0] + rng.random(9) * 1e-3)) in opt[b]
                 for b in sub])
    return raw, s, vs_perfect(False), vs_perfect(True)


ITERS = 72
trap_log = {}


def trap_snapshot(it):
    st = rng.bit_generator.state           # don't disturb the main random stream
    p, v = net.predict(C.TRAP)
    n, _ = C.puct_search(net, C.TRAP, 50, np.random.default_rng(99))
    rng.bit_generator.state = st
    trap_log[it] = (p, v, n)
    print("  trap @%d prior %s v %.2f visits %s" % (it, np.round(p, 2), v, n))


trap_snapshot(0)
log = [(0,) + evaluate()]
print(np.round(log[-1], 3))
for it in range(1, ITERS + 1):
    for g in range(30):
        buf += selfplay(32)
    buf = buf[-8000:]
    X = np.array([x[0] for x in buf]); M = np.array([x[1] for x in buf])
    PI = np.array([x[2] for x in buf]); Z = np.array([x[3] for x in buf])
    for st in range(200):
        idx = rng.choice(len(buf), 64)
        net.train_step(X[idx], M[idx], PI[idx], Z[idx])
    if it <= 12 or it % 6 == 0:
        trap_snapshot(it)
    if it % 6 == 0:
        log.append((it,) + evaluate())
        print(np.round(log[-1], 3), "%.1fs" % (time.time() - t0))
log = np.array(log)
p_trap, v_trap = net.predict(C.TRAP)
n_trap, _ = C.puct_search(net, C.TRAP, 50, rng)
print("trap prior", np.round(p_trap, 3), "value %.3f" % v_trap, "visits", n_trap)
print("games played in self-play:", ITERS * 30)

# ---------------------------------------------------------------- selfplay figure
fig, (ax, bx) = lm.figure("wide", aspect=0.36, ncols=2, gridspec_kw=dict(wspace=0.36))
it = log[:, 0] * 30
XM = it[-1]
ax.plot(it, log[:, 2], color=ACC, marker="o", ms=3, lw=1.6)
ax.plot(it, log[:, 1], color=lm.PURPLE, marker="o", ms=3, lw=1.6)
base = np.mean([len(opt[b]) / len(C.moves(b)) for b in dec])
ax.axhline(base, color=lm.GRAY, lw=0.8, ls=(0, (3, 2)))
ax.text(XM, base + 0.015, "random legal move", color="#5E636B", fontsize=7.4, ha="right",
        va="bottom")
ax.text(XM, log[-1, 2] + 0.025, "network + search (16 simulations)", color=ACC, fontsize=7.6,
        ha="right", va="bottom")
ax.text(XM, log[-1, 1] - 0.03, "raw network", color=lm.PURPLE, fontsize=7.6, ha="right",
        va="top")
ax.set_ylim(0.3, 1.04); ax.set_xlim(-40, XM + 40)
ax.set_xlabel("self-play games so far")
ax.set_ylabel("top move is optimal\n(share of decisive positions)")
ax.set_title("(a) move quality", fontsize=8.8, loc="left")

bx.plot(it, log[:, 3], color=lm.PURPLE, marker="o", ms=3, lw=1.6)
bx.plot(it, log[:, 4], color=ACC, marker="o", ms=3, lw=1.6)
bx.set_ylim(-0.03, 1.03); bx.set_xlim(-40, XM + 40)
bx.set_xlabel("self-play games so far")
bx.set_ylabel("share of games lost\nto a perfect player")
bx.text(200, 0.9, "raw network", color=lm.PURPLE, fontsize=7.6)
bx.text(200, 0.6, "network + search", color=ACC, fontsize=7.6)
bx.set_title("(b) against perfect play (80 games each)", fontsize=8.8, loc="left")
lm.save(fig, __file__, "ch07_selfplay")

# ---------------------------------------------------------------- improve figure
ms = C.moves(C.TRAP)
fig, axs = lm.figure("wide", aspect=0.27, ncols=4,
                     gridspec_kw=dict(width_ratios=[0.62, 1, 1, 1], wspace=0.16))
ax = axs[0]
C.draw_board(ax, C.TRAP, lw=1.0)
for m in ms:
    cx, cy = C.cell_center(m)
    win = -C.negamax(C.play(C.TRAP, m)) == 1
    ax.text(cx, cy, str(m), ha="center", va="center", fontsize=8.2,
            color="#24713C" if win else "#A63A1C", fontweight="bold")
ax.set_xlim(-0.02, 1.40); ax.set_ylim(-0.02, 1.02); ax.set_aspect("equal"); ax.axis("off")
ax.text(0.5, 1.10, "O to move", fontsize=8.4, color=lm.CORAL, ha="center", va="bottom")
x = np.arange(len(ms))
for k, (bx, itn) in enumerate(zip(axs[1:], (0, 2, ITERS))):
    p, v, n = trap_log[itn]
    pi = n / n.sum()
    bx.bar(x - 0.19, [p[m] for m in ms], 0.36, color=lm.PURPLE, alpha=0.85, lw=0)
    bx.bar(x + 0.19, [pi[m] for m in ms], 0.36, color=ACC, lw=0)
    bx.set_xticks(x)
    bx.set_xticklabels([str(m) for m in ms], fontsize=7.6)
    for t, m in zip(bx.get_xticklabels(), ms):
        t.set_color("#24713C" if -C.negamax(C.play(C.TRAP, m)) == 1 else "#A63A1C")
        t.set_fontweight("bold")
    bx.set_ylim(0, 1.0)
    if k:
        bx.set_yticklabels([])
    bx.set_title(["(a) before training", "(b) after %d games" % (2 * 30),
                  "(c) after %s games" % f"{ITERS * 30:,}"][k], fontsize=8.4, loc="left")
axs[1].text(0.04, 0.97, "network prior $\\mathbf{p}$", color=lm.PURPLE, fontsize=7.6,
            transform=axs[1].transAxes, ha="left", va="top")
axs[1].text(0.04, 0.85, "search visits $\\boldsymbol{\\pi}$", color=ACC, fontsize=7.6,
            transform=axs[1].transAxes, ha="left", va="top")
lm.save(fig, __file__, "ch07_improve")
print("total time %.1fs" % (time.time() - t0))
