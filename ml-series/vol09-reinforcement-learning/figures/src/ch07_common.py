"""Ch07 shared code: tic-tac-toe, exact solvers, UCT, flat Monte Carlo, a tiny
AlphaZero (NumPy MLP + PUCT search), and a board-drawing helper.
Imported by the other ch07_*.py scripts; running it directly prints checks.

Boards are 9-character strings, cells 0..8 row by row, '.' empty.
Scores: minimax values are +1/0/-1 for the player to move; Monte Carlo
search uses win = 1, draw = 1/2, loss = 0.
"""
import math
from functools import lru_cache
import numpy as np

LINES = [(0, 1, 2), (3, 4, 5), (6, 7, 8), (0, 3, 6), (1, 4, 7), (2, 5, 8),
         (0, 4, 8), (2, 4, 6)]
TRAP = ".X...XO.."          # the running example: O to move


def winner(b):
    for i, j, k in LINES:
        if b[i] != "." and b[i] == b[j] == b[k]:
            return b[i]
    return None


def moves(b):
    return [] if winner(b) else [i for i in range(9) if b[i] == "."]


def player(b):
    return "X" if b.count("X") == b.count("O") else "O"


def play(b, m):
    return b[:m] + player(b) + b[m + 1:]


@lru_cache(maxsize=None)
def negamax(b):
    """+1/0/-1 for the player to move under perfect play."""
    if winner(b):
        return -1
    ms = moves(b)
    if not ms:
        return 0
    return max(-negamax(play(b, m)) for m in ms)


@lru_cache(maxsize=None)
def randval(b):
    """Expected +1/0/-1 outcome for the player to move if both play uniformly at random."""
    if winner(b):
        return -1.0
    ms = moves(b)
    if not ms:
        return 0.0
    return sum(-randval(play(b, m)) for m in ms) / len(ms)


def all_positions():
    seen = set()

    def walk(b):
        if b in seen:
            return
        seen.add(b)
        for m in moves(b):
            walk(play(b, m))
    walk("." * 9)
    return seen


# ------------------------------------------------------------------ rollouts / UCT
def rollout(b, rng):
    """Random play to the end; score (1, 1/2, 0) for the player to move at b."""
    me = player(b)
    while True:
        ms = moves(b)
        if not ms:
            break
        b = play(b, ms[rng.integers(len(ms))])
    w = winner(b)
    return 0.5 if w is None else float(w == me)


class Node:
    __slots__ = ("b", "N", "W", "kids")

    def __init__(self, b):
        self.b, self.N, self.W, self.kids = b, 0, 0.0, {}


def uct_simulate(node, rng, c=math.sqrt(2)):
    """One UCT simulation; returns the score for the player who moved INTO node."""
    if node.N == 0 or not moves(node.b):
        r = 1.0 - rollout(node.b, rng)
    else:
        untried = [m for m in moves(node.b) if m not in node.kids]
        if untried:
            m = untried[rng.integers(len(untried))]
            node.kids[m] = Node(play(node.b, m))
            kid = node.kids[m]
        else:
            lnN = math.log(node.N)
            kid = max(node.kids.values(),
                      key=lambda k: k.W / k.N + c * math.sqrt(lnN / k.N))
        r = 1.0 - uct_simulate(kid, rng, c)
    node.N += 1
    node.W += r
    return r


def flat_mc_ucb(b, n, rng, c=math.sqrt(2)):
    """UCB1 over the root moves only; each pull is one random playout after the move.
    Returns visit counts per move (dict)."""
    ms = moves(b)
    N = {m: 0 for m in ms}
    W = {m: 0.0 for m in ms}
    for t in range(1, n + 1):
        if t <= len(ms):
            m = ms[t - 1]
        else:
            m = max(ms, key=lambda a: W[a] / N[a] + c * math.sqrt(math.log(t) / N[a]))
        W[m] += 1.0 - rollout(play(b, m), rng)
        N[m] += 1
    return N, W


# ------------------------------------------------------------------ tiny AlphaZero
def encode(b):
    me = player(b)
    op = "O" if me == "X" else "X"
    return np.array([c == me for c in b] + [c == op for c in b], float)


class Net:
    """18 -> H -> H -> (9 policy logits, 1 tanh value), trained with Adam."""

    def __init__(self, rng, H=64):
        r = lambda i, o: rng.normal(0, np.sqrt(2 / i), (i, o))
        self.p = {"W1": r(18, H), "b1": np.zeros(H), "W2": r(H, H), "b2": np.zeros(H),
                  "Wp": r(H, 9) * 0.1, "bp": np.zeros(9), "Wv": r(H, 1) * 0.1,
                  "bv": np.zeros(1)}
        self.m = {k: np.zeros_like(v) for k, v in self.p.items()}
        self.v = {k: np.zeros_like(v) for k, v in self.p.items()}
        self.t = 0

    def forward(self, X):
        p = self.p
        a1 = X @ p["W1"] + p["b1"]; h1 = np.maximum(a1, 0)
        a2 = h1 @ p["W2"] + p["b2"]; h2 = np.maximum(a2, 0)
        logits = h2 @ p["Wp"] + p["bp"]
        v = np.tanh(h2 @ p["Wv"] + p["bv"])[:, 0]
        return logits, v, (X, a1, h1, a2, h2)

    def predict(self, b):
        lo, v, _ = self.forward(encode(b)[None])
        lo = lo[0]; ms = moves(b)
        z = np.full(9, -np.inf); z[ms] = lo[ms]
        e = np.exp(z - z.max())
        return e / e.sum(), float(v[0])

    def train_step(self, X, M, PI, Z, lr=2e-3, c=1e-4):
        p = self.p
        lo, v, (X, a1, h1, a2, h2) = self.forward(X)
        n = len(X)
        lo = np.where(M, lo, -1e9)
        e = np.exp(lo - lo.max(1, keepdims=True)); P = e / e.sum(1, keepdims=True)
        dlo = (P - PI) / n                      # cross-entropy gradient: p - pi
        dv = 2 * (v - Z) / n * (1 - v ** 2)     # squared error through tanh
        g = {"Wp": h2.T @ dlo, "bp": dlo.sum(0), "Wv": h2.T @ dv[:, None],
             "bv": dv.sum(keepdims=True)}
        dh2 = dlo @ p["Wp"].T + dv[:, None] @ p["Wv"].T; da2 = dh2 * (a2 > 0)
        g["W2"] = h1.T @ da2; g["b2"] = da2.sum(0)
        da1 = (da2 @ p["W2"].T) * (a1 > 0)
        g["W1"] = X.T @ da1; g["b1"] = da1.sum(0)
        self.t += 1
        for k in p:
            gk = g[k] + c * p[k]
            self.m[k] = 0.9 * self.m[k] + 0.1 * gk
            self.v[k] = 0.999 * self.v[k] + 0.001 * gk ** 2
            mh = self.m[k] / (1 - 0.9 ** self.t); vh = self.v[k] / (1 - 0.999 ** self.t)
            p[k] -= lr * mh / (np.sqrt(vh) + 1e-8)


def puct_search(net, b, nsim, rng, cpuct=1.5, noise=False, alpha=1.0, eps=0.25):
    """AlphaZero-style search from b. Returns (visit counts N[9], prior P[9])."""
    N, W, P = {}, {}, {}

    def expand(s):
        pr, v = net.predict(s)
        P[s] = pr; N[s] = np.zeros(9); W[s] = np.zeros(9)
        return v

    def sim(s):                    # returns value (+1..-1) for the player to move at s
        if winner(s):
            return -1.0
        ms = moves(s)
        if not ms:
            return 0.0
        if s not in P:
            return expand(s)
        n = N[s]
        q = np.where(n > 0, W[s] / np.maximum(n, 1), 0.0)
        u = q + cpuct * P[s] * math.sqrt(n.sum() + 1) / (1 + n)
        a = max(ms, key=lambda m: u[m])
        v = -sim(play(s, a))
        N[s][a] += 1; W[s][a] += v
        return v

    expand(b)
    if noise:
        ms = moves(b)
        eta = rng.dirichlet([alpha] * len(ms))
        pr = P[b].copy(); pr[ms] = (1 - eps) * pr[ms] + eps * eta; P[b] = pr
    for _ in range(nsim):
        sim(b)
    return N[b], P[b]


# ------------------------------------------------------------------ drawing
def draw_board(ax, b, x0=0.0, y0=0.0, size=1.0, lw=1.2, xcol=None, ocol=None,
               grid="#9AA1A9", glyph=0.30, alpha=1.0):
    """Draw board b with its lower-left corner at (x0, y0), side `size`."""
    import lmstyle as lm
    xcol = xcol or lm.ACCENT
    ocol = ocol or lm.CORAL
    s = size / 3
    for k in (1, 2):
        ax.plot([x0 + k * s, x0 + k * s], [y0 + 0.04 * size, y0 + 0.96 * size],
                color=grid, lw=lw * 0.8, solid_capstyle="round", alpha=alpha)
        ax.plot([x0 + 0.04 * size, x0 + 0.96 * size], [y0 + k * s, y0 + k * s],
                color=grid, lw=lw * 0.8, solid_capstyle="round", alpha=alpha)
    for i, c in enumerate(b):
        cx, cy = cell_center(i, x0, y0, size)
        d = glyph * s
        if c == "X":
            ax.plot([cx - d, cx + d], [cy - d, cy + d], color=xcol, lw=lw * 1.7, alpha=alpha,
                    solid_capstyle="round")
            ax.plot([cx - d, cx + d], [cy + d, cy - d], color=xcol, lw=lw * 1.7, alpha=alpha,
                    solid_capstyle="round")
        elif c == "O":
            import matplotlib.patches as mp
            ax.add_patch(mp.Circle((cx, cy), d * 1.05, fill=False, ec=ocol, lw=lw * 1.7,
                                   alpha=alpha))


def cell_center(i, x0=0.0, y0=0.0, size=1.0):
    s = size / 3
    r, c = divmod(i, 3)
    return x0 + (c + 0.5) * s, y0 + (2 - r + 0.5) * s


if __name__ == "__main__":
    print("positions:", len(all_positions()), " value of empty board:", negamax("." * 9))
    for m in moves(TRAP):
        print("trap move", m, "random-playout score %.4f" % ((1 - randval(play(TRAP, m))) / 2),
              "minimax", -negamax(play(TRAP, m)))
