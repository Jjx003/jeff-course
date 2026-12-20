"""Chapter 8: shared environments, models and algorithms.

Imported by the other ch08_*.py figure scripts. Running it directly prints
the numbers quoted in the chapter (a verification script; no figure).

Contents
  * Grid mazes (Sutton & Barto's 6 x 9 Dyna maze and shortcut maze):
    reward 0 per step, +1 on reaching the goal, gamma = 0.95.
  * Tabular Dyna-Q and Dyna-Q+ (n planning updates per real step).
  * A damped, torque-driven pendulum (theta = 0 hanging straight down).
  * A small NumPy multilayer perceptron trained with Adam (for learned
    dynamics models and ensembles).
"""
import numpy as np

# ============================================================== mazes
ACTIONS = [(-1, 0), (1, 0), (0, -1), (0, 1)]          # up, down, left, right
ARROW = {0: (0, 1), 1: (0, -1), 2: (-1, 0), 3: (1, 0)}  # (dx, dy) for drawing


class Maze:
    """Deterministic grid maze. Cells are (row, col) with row 0 at the top."""

    def __init__(self, rows, cols, walls, start, goal):
        self.rows, self.cols = rows, cols
        self.walls = set(walls)
        self.start, self.goal = start, goal

    def step(self, s, a):
        dr, dc = ACTIONS[a]
        r, c = s[0] + dr, s[1] + dc
        if not (0 <= r < self.rows and 0 <= c < self.cols) or (r, c) in self.walls:
            r, c = s
        s2 = (r, c)
        if s2 == self.goal:
            return s2, 1.0, True
        return s2, 0.0, False

    def cells(self):
        return [(r, c) for r in range(self.rows) for c in range(self.cols)
                if (r, c) not in self.walls]

    def shortest(self):
        """Breadth-first shortest path length from start to goal."""
        from collections import deque
        d = {self.start: 0}
        q = deque([self.start])
        while q:
            s = q.popleft()
            if s == self.goal:
                return d[s]
            for a in range(4):
                s2, _, _ = self.step(s, a)
                if s2 not in d:
                    d[s2] = d[s] + 1
                    q.append(s2)
        return None


def dyna_maze():
    """The maze of Sutton & Barto (2018), Figure 8.2."""
    walls = [(1, 2), (2, 2), (3, 2), (4, 5), (0, 7), (1, 7), (2, 7)]
    return Maze(6, 9, walls, start=(2, 0), goal=(0, 8))


def shortcut_walls(open_right):
    """Shortcut maze: a wall along row 3; gap at the left end, and after the
    change also at the right end."""
    last = 7 if open_right else 8
    return [(3, c) for c in range(1, last + 1)]


def greedy(Q, s, rng):
    q = Q[s]
    best = np.flatnonzero(q == q.max())
    return int(rng.choice(best))


def eps_greedy(Q, s, eps, rng):
    if rng.random() < eps:
        return int(rng.integers(4))
    return greedy(Q, s, rng)


class DynaAgent:
    """Tabular Dyna-Q (kappa = 0) or Dyna-Q+ (kappa > 0)."""

    def __init__(self, maze, n_plan, rng, alpha=0.1, gamma=0.95, eps=0.1, kappa=0.0):
        self.maze, self.n, self.rng = maze, n_plan, rng
        self.alpha, self.gamma, self.eps, self.kappa = alpha, gamma, eps, kappa
        self.Q = {s: np.zeros(4) for s in
                  [(r, c) for r in range(maze.rows) for c in range(maze.cols)]}
        self.model = {}            # (s, a) -> (r, s2, done)
        self.last = {}             # (s, a) -> time last tried for real
        self.keys = []             # list of modelled (s, a), for sampling
        self.t = 0

    def update(self, s, a, r, s2, done):
        target = r + (0.0 if done else self.gamma * self.Q[s2].max())
        self.Q[s][a] += self.alpha * (target - self.Q[s][a])

    def act(self, s):
        return eps_greedy(self.Q, s, self.eps, self.rng)

    def observe(self, s, a, r, s2, done):
        self.t += 1
        self.update(s, a, r, s2, done)                      # direct RL
        if self.kappa > 0 and (s, a) not in self.model:
            # Dyna-Q+: untried actions of a visited state enter the model as
            # "stay put, no reward", so the bonus can tempt the agent to try them.
            for b in range(4):
                if (s, b) not in self.model:
                    self.model[(s, b)] = (0.0, s, False)
                    self.last[(s, b)] = 0
                    self.keys.append((s, b))
        if (s, a) not in self.model:
            self.keys.append((s, a))
        self.model[(s, a)] = (r, s2, done)                  # model learning
        self.last[(s, a)] = self.t
        for _ in range(self.n):                             # planning
            ps, pa = self.keys[self.rng.integers(len(self.keys))]
            pr, ps2, pdone = self.model[(ps, pa)]
            if self.kappa > 0:
                pr = pr + self.kappa * np.sqrt(self.t - self.last[(ps, pa)])
            self.update(ps, pa, pr, ps2, pdone)


def run_episodes(maze, n_plan, n_episodes, rng, **kw):
    """Steps per episode for one run of Dyna-Q on a fixed maze."""
    ag = DynaAgent(maze, n_plan, rng, **kw)
    steps = []
    for _ in range(n_episodes):
        s, k = maze.start, 0
        while True:
            a = ag.act(s)
            s2, r, done = maze.step(s, a)
            ag.observe(s, a, r, s2, done)
            k += 1
            s = s2
            if done:
                break
        steps.append(k)
    return steps, ag


def greedy_arrows(Q, maze):
    """Greedy action per cell, or None where all Q-values are still equal."""
    out = {}
    for s in maze.cells():
        if s == maze.goal:
            continue
        q = Q[s]
        out[s] = None if np.all(q == q[0]) else int(np.argmax(q))
    return out


# ============================================================== pendulum
G_L, DAMP, DT, UMAX = 9.81, 0.05, 0.05, 2.0


def pend_step(x, u, sub=10):
    """True dynamics, x = (theta, omega) (arrays of shape (..., 2)), torque u.
    theta = 0 hangs straight down. Integrated with small semi-implicit steps."""
    th, om = x[..., 0].copy(), x[..., 1].copy()
    u = np.clip(u, -UMAX, UMAX)
    h = DT / sub
    for _ in range(sub):
        om = om + h * (-G_L * np.sin(th) - DAMP * om + u)
        th = th + h * om
    return np.stack([th, om], axis=-1)


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def pend_features(x, u):
    return np.stack([np.cos(x[..., 0]), np.sin(x[..., 0]), x[..., 1] / 6.0,
                     np.asarray(u) / UMAX * np.ones_like(x[..., 0])], axis=-1)


def pend_data(n_traj, T, rng):
    """Transitions from random-torque trajectories started anywhere."""
    X0 = np.stack([rng.uniform(-np.pi, np.pi, n_traj), rng.uniform(-5, 5, n_traj)], 1)
    xs, us, ys = [], [], []
    x = X0
    for _ in range(T):
        u = rng.uniform(-UMAX, UMAX, n_traj)
        x2 = pend_step(x, u)
        xs.append(x); us.append(u); ys.append(x2)
        x = x2
    xs, us, ys = map(np.concatenate, (xs, us, ys))
    return xs, us, ys


# ============================================================== MLP + Adam
class MLP:
    """Fully connected tanh (or ReLU) network, trained by Adam on mean
    squared error."""

    def __init__(self, sizes, rng, scale=1.0, act="tanh"):
        self.act = act
        self.W, self.b = [], []
        for m, n in zip(sizes[:-1], sizes[1:]):
            self.W.append(rng.normal(0, scale / np.sqrt(m), (m, n)))
            self.b.append(np.zeros(n))
        self.params = self.W + self.b
        self.m = [np.zeros_like(p) for p in self.params]
        self.v = [np.zeros_like(p) for p in self.params]
        self.k = 0

    def forward(self, X):
        hs = [X]
        h = X
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            h = h @ W + b
            if i < len(self.W) - 1:
                h = np.tanh(h) if self.act == "tanh" else np.maximum(h, 0.0)
            hs.append(h)
        return h, hs

    __call__ = lambda self, X: self.forward(X)[0]

    def train_step(self, X, Y, lr=1e-3):
        out, hs = self.forward(X)
        g = 2 * (out - Y) / len(X)
        gW, gb = [None] * len(self.W), [None] * len(self.W)
        for i in reversed(range(len(self.W))):
            gW[i] = hs[i].T @ g
            gb[i] = g.sum(0)
            if i > 0:
                dact = (1 - hs[i] ** 2) if self.act == "tanh" else (hs[i] > 0)
                g = (g @ self.W[i].T) * dact
        grads = gW + gb
        self.k += 1
        b1, b2 = 0.9, 0.999
        for p, gr, m, v in zip(self.params, grads, self.m, self.v):
            m *= b1; m += (1 - b1) * gr
            v *= b2; v += (1 - b2) * gr * gr
            mh = m / (1 - b1 ** self.k)
            vh = v / (1 - b2 ** self.k)
            p -= lr * mh / (np.sqrt(vh) + 1e-8)
        return float(np.mean((out - Y) ** 2))

    def fit(self, X, Y, rng, epochs=200, batch=128, lr=1e-3):
        n = len(X)
        for ep in range(epochs):
            idx = rng.permutation(n)
            for i in range(0, n, batch):
                j = idx[i:i + batch]
                self.train_step(X[j], Y[j], lr)
        return float(np.mean((self(X) - Y) ** 2))


class PendModel:
    """Learned pendulum model: predicts the change (dtheta, domega)."""
    SC = np.array([0.3, 1.0])

    def __init__(self, rng, hidden=64):
        self.net = MLP([4, hidden, hidden, 2], rng)

    def fit(self, xs, us, ys, rng, epochs=60):
        X = pend_features(xs, us)
        d = ys - xs
        return self.net.fit(X, d / self.SC, rng, epochs=epochs, lr=2e-3)

    def step(self, x, u):
        return x + self.net(pend_features(x, u)) * self.SC


def train_pend_ensemble(K, n_traj, T, seed=0, epochs=60):
    rng = np.random.default_rng(seed)
    xs, us, ys = pend_data(n_traj, T, rng)
    models = []
    for k in range(K):
        idx = rng.integers(0, len(xs), len(xs))          # bootstrap resample
        m = PendModel(np.random.default_rng(100 + k))
        m.fit(xs[idx], us[idx], ys[idx], rng, epochs=epochs)
        models.append(m)
    return models, (xs, us, ys)


if __name__ == "__main__":
    mz = dyna_maze()
    print("Dyna maze shortest path:", mz.shortest(), "steps")
    rng = np.random.default_rng(0)
    for n in (0, 5, 50):
        S = np.mean([run_episodes(mz, n, 50, rng)[0] for _ in range(10)], 0)
        print(f"n={n:2d}: episode 1 {S[0]:.0f}, ep 2 {S[1]:.0f}, ep 5 {S[4]:.0f}, "
              f"ep 10 {S[9]:.0f}, ep 50 {S[-1]:.1f}")
