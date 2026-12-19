"""Chapter 4: shared environments and tabular TD algorithms.

Imported by the other ch04_*.py figure scripts. Running it directly prints
the numbers quoted in the chapter (a verification script; no figure).

Environments
  * random walk: a chain of n non-terminal states, start in the middle,
    step left/right with probability 1/2; the left end pays `left`, the
    right end pays 1 (gamma = 1).
  * the 7x5 slippery "bridge" gridworld of Chapter 1 (gamma = 1).
  * the 4x12 cliff walk: -1 per step, -100 and back to start for stepping
    into the cliff.
"""
import numpy as np

# ===================================================================== random walk


def rw_true(n, left=0.0):
    """True values of the n-state random walk (linear between the ends)."""
    i = np.arange(1, n + 1)
    return left + (1.0 - left) * i / (n + 1)


def rw_episode(n, rng, left=0.0):
    """Return lists (states, rewards) of one episode; states are 1..n,
    terminal states are 0 and n+1 and are not included."""
    s = (n + 1) // 2
    S, R = [s], []
    while True:
        s2 = s + (1 if rng.random() < 0.5 else -1)
        r = 1.0 if s2 == n + 1 else (left if s2 == 0 else 0.0)
        R.append(r)
        if s2 in (0, n + 1):
            return S, R
        S.append(s2)
        s = s2


def td0_episode(V, S, R, alpha, gamma=1.0):
    """In-place TD(0) over one recorded episode. V has length n+2 with
    terminal entries V[0] = V[n+1] = 0."""
    for t, s in enumerate(S):
        s2 = S[t + 1] if t + 1 < len(S) else None
        target = R[t] + (gamma * V[s2] if s2 is not None else 0.0)
        V[s] += alpha * (target - V[s])


def mc_episode(V, S, R, alpha, gamma=1.0):
    """Every-visit constant-alpha Monte Carlo over one recorded episode."""
    G = 0.0
    for t in reversed(range(len(S))):
        G = R[t] + gamma * G
        V[S[t]] += alpha * (G - V[S[t]])


def nstep_episode(V, S, R, alpha, n_step, gamma=1.0):
    """Online n-step TD (n_step = None means Monte Carlo)."""
    T = len(S)
    for t in range(T):
        h = T if n_step is None else min(t + n_step, T)
        G = sum(gamma ** (k - t) * R[k] for k in range(t, h))
        if h < T:
            G += gamma ** (h - t) * V[S[h]]
        V[S[t]] += alpha * (G - V[S[t]])


# ======================================================= bridge gridworld (Ch. 1)
W, H = 7, 5
WALLS = {(2, 3), (3, 3), (4, 3)}
PITS = {(2, 1), (3, 1), (4, 1)}
GOAL, START = (6, 2), (0, 2)
MOVES = {"U": (0, 1), "D": (0, -1), "L": (-1, 0), "R": (1, 0)}
G_ACTIONS = ["U", "D", "L", "R"]
PERP = {"U": "LR", "D": "LR", "L": "UD", "R": "UD"}
CELLS = [(x, y) for x in range(W) for y in range(H) if (x, y) not in WALLS]
IDX = {c: i for i, c in enumerate(CELLS)}


def terminal(c):
    return c == GOAL or c in PITS


TERM = np.array([terminal(c) for c in CELLS])


def step_dist(c, a):
    out = {}
    for b, p in [(a, 0.8), (PERP[a][0], 0.1), (PERP[a][1], 0.1)]:
        dx, dy = MOVES[b]
        n = (c[0] + dx, c[1] + dy)
        if not (0 <= n[0] < W and 0 <= n[1] < H) or n in WALLS:
            n = c
        out[n] = out.get(n, 0) + p
    return out


def grid_reward(n):
    return 10.0 if n == GOAL else (-10.0 if n in PITS else -1.0)


def grid_mdp():
    n = len(CELLS)
    P = np.zeros((n, 4, n))
    R = np.zeros((n, 4))
    for c in CELLS:
        i = IDX[c]
        for j, a in enumerate(G_ACTIONS):
            if terminal(c):
                P[i, j, i] = 1.0
                continue
            for nn, p in step_dist(c, a).items():
                P[i, j, IDX[nn]] += p
                R[i, j] += p * grid_reward(nn)
    return P, R


def grid_value_iteration(sweeps=500):
    P, R = grid_mdp()
    v = np.zeros(len(CELLS))
    for _ in range(sweeps):
        q = R + np.einsum("sat,t->sa", P, v)
        q[TERM] = 0.0
        v = q.max(1)
    return v, q


def grid_eval(pi):
    """Exact v_pi (gamma = 1) for a deterministic policy given as array of
    action indices per cell."""
    P, R = grid_mdp()
    n = len(CELLS)
    A, b = np.eye(n), np.zeros(n)
    for i in range(n):
        if TERM[i]:
            continue
        A[i] -= P[i, pi[i]] * (~TERM)
        b[i] = R[i, pi[i]]
    return np.linalg.solve(A, b)


class Grid:
    """Sampling interface for the bridge gridworld (cell indices)."""
    nS, nA = len(CELLS), 4

    def __init__(self, rng):
        self.rng = rng
        self.P, self.R = grid_mdp()
        self.cum = np.cumsum(self.P, axis=2)

    def reset(self):
        return IDX[START]

    def step(self, s, a):
        s2 = int(np.searchsorted(self.cum[s, a], self.rng.random()))
        s2 = min(s2, self.nS - 1)
        r = grid_reward(CELLS[s2])
        return s2, r, bool(TERM[s2])


# ===================================================================== cliff walk
CW, CH = 12, 4
C_START, C_GOAL = (0, 0), (11, 0)


def cliff_step(c, a):
    """a in 0..3 = U, D, L, R. Returns (next cell, reward, done)."""
    dx, dy = [(0, 1), (0, -1), (-1, 0), (1, 0)][a]
    n = (min(max(c[0] + dx, 0), CW - 1), min(max(c[1] + dy, 0), CH - 1))
    if n[1] == 0 and 1 <= n[0] <= 10:
        return C_START, -100.0, False
    if n == C_GOAL:
        return n, -1.0, True
    return n, -1.0, False


def cliff_s(c):
    return c[1] * CW + c[0]


def eps_greedy(q_row, eps, rng):
    if rng.random() < eps:
        return int(rng.integers(len(q_row)))
    best = np.flatnonzero(q_row == q_row.max())
    return int(rng.choice(best))


def cliff_run(method, episodes, rng, alpha=0.5, eps=0.1):
    """One run of tabular control on the cliff. method in
    {'sarsa', 'q', 'esarsa'}. Returns (Q, rewards per episode)."""
    Q = np.zeros((CW * CH, 4))
    sums = np.zeros(episodes)
    for ep in range(episodes):
        c = C_START
        s = cliff_s(c)
        a = eps_greedy(Q[s], eps, rng)
        total, steps = 0.0, 0
        while True:
            c2, r, done = cliff_step(c, a)
            s2 = cliff_s(c2)
            total += r
            steps += 1
            a2 = eps_greedy(Q[s2], eps, rng)
            if done:
                target = r
            elif method == "sarsa":
                target = r + Q[s2, a2]
            elif method == "q":
                target = r + Q[s2].max()
            else:  # expected sarsa under the eps-greedy policy
                qr = Q[s2]
                best = np.flatnonzero(qr == qr.max())
                pi = np.full(4, eps / 4)
                pi[best] += (1 - eps) / len(best)
                target = r + pi @ qr
            Q[s, a] += alpha * (target - Q[s, a])
            c, s, a = c2, s2, a2
            if done or steps > 10000:
                break
        sums[ep] = total
    return Q, sums


def cliff_greedy_path(Q, max_steps=60):
    c, path, G = C_START, [C_START], 0.0
    for _ in range(max_steps):
        a = int(np.argmax(Q[cliff_s(c)]))
        c, r, done = cliff_step(c, a)
        G += r
        path.append(c)
        if done:
            break
    return path, G


# ===================================================================== drawing
def draw_bridge(ax, values=None, norm=None, cmap=None, fmt="{:.1f}", fs=6.3,
                ty=0.5, text=True):
    """Draw the bridge gridworld (same look as Chapters 1 and 3)."""
    from matplotlib.patches import FancyBboxPatch
    import lmstyle as lm
    for x in range(W):
        for y in range(H):
            c = (x, y)
            tc = lm.INK
            if c in WALLS:
                fc, ec = "#5B6168", "#5B6168"
            elif c in PITS:
                fc, ec = "#F6D5CC", lm.CORAL
            elif c == GOAL:
                fc, ec = "#D3EEDB", lm.GREEN
            elif values is not None:
                val = values[IDX[c]]
                fc, ec = cmap(norm(val)), "#C9CED4"
                if abs(norm(val) - 0.5) > 0.36:
                    tc = "white"
            else:
                fc, ec = "#F4F6F8", "#C9CED4"
            ax.add_patch(FancyBboxPatch((x + 0.05, y + 0.05), 0.9, 0.9,
                                        boxstyle="round,pad=0,rounding_size=0.1",
                                        fc=fc, ec=ec, lw=0.6))
            if values is not None and text and not (c in WALLS or terminal(c)):
                lab = fmt.format(values[IDX[c]])
                ax.text(x + 0.5, y + ty, lab.replace("-", "\u2212"),
                        ha="center", va="center", fontsize=fs, color=tc)
    for p in PITS:
        ax.text(p[0] + 0.5, p[1] + 0.5, "$-10$", ha="center", va="center",
                fontsize=fs, color=lm.CORAL)
    ax.text(GOAL[0] + 0.5, GOAL[1] + 0.5, "$+10$", ha="center", va="center",
            fontsize=fs, color="#24713C")
    ax.text(START[0] + 0.13, START[1] + 0.84, "S", fontsize=5.5, ha="left",
            va="center", color=lm.INK, fontweight="bold")
    ax.set_xlim(-0.03, W + 0.03)
    ax.set_ylim(-0.03, H + 0.03)
    ax.set_aspect("equal")
    ax.axis("off")


def draw_arrows(ax, acts, color, values=None, norm=None, cy=0.3, L=0.3, lw=0.8,
                light="white"):
    from matplotlib.patches import FancyArrowPatch
    for c in CELLS:
        if terminal(c):
            continue
        a = G_ACTIONS[acts[IDX[c]]]
        dx, dy = MOVES[a]
        col = color
        if values is not None and abs(norm(values[IDX[c]]) - 0.5) > 0.36:
            col = light
        x0, y0 = c[0] + 0.5, c[1] + cy
        ax.add_patch(FancyArrowPatch((x0 - 0.5 * L * dx, y0 - 0.5 * L * dy),
                                     (x0 + 0.5 * L * dx, y0 + 0.5 * L * dy),
                                     arrowstyle="-|>", mutation_scale=5.5,
                                     color=col, lw=lw, shrinkA=0, shrinkB=0))


def value_cmap():
    from matplotlib.colors import LinearSegmentedColormap
    import lmstyle as lm
    return LinearSegmentedColormap.from_list(
        "lm_val", ["#B23A1E", lm.CORAL, "#F7C9B9", "#F7F7F5", "#A8D5C6",
                   "#3F9C83", lm.ACCENT])


if __name__ == "__main__":
    np.set_printoptions(precision=4, suppress=True)
    print("random walk 5 true:", rw_true(5))
    v, q = grid_value_iteration()
    print("grid v*(S) = %.4f" % v[IDX[START]])
