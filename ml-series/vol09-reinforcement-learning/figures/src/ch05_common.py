"""Chapter 5: shared pieces for the DQN figures (no figure of its own).

* CartPole: the classic cart-and-pole balancing task (Barto, Sutton and
  Anderson 1983), with the same physics constants as the widely used Gym
  version: +1 reward per step, episode ends when the pole tilts past 12
  degrees or the cart leaves [-2.4, 2.4]; episodes are cut off (truncated,
  not terminated) after 500 steps.
* A tiny NumPy multilayer perceptron with Adam, and a DQN trainer whose
  ingredients (replay size, target network, double-DQN target) can be
  switched on and off for ablations.

Running this file directly trains one DQN agent and prints its progress.
"""
import numpy as np


# ------------------------------------------------------------------ CartPole
class CartPole:
    g, mc, mp, l, F, tau = 9.8, 1.0, 0.1, 0.5, 10.0, 0.02
    x_lim, th_lim, max_steps = 2.4, 12 * 2 * np.pi / 360, 500

    def __init__(self, rng):
        self.rng = rng

    def reset(self):
        self.s = self.rng.uniform(-0.05, 0.05, size=4)
        self.t = 0
        return self.s.copy()

    def step(self, a):
        x, xd, th, thd = self.s
        f = self.F if a == 1 else -self.F
        ct, st = np.cos(th), np.sin(th)
        m = self.mc + self.mp
        tmp = (f + self.mp * self.l * thd ** 2 * st) / m
        thacc = (self.g * st - ct * tmp) / (self.l * (4 / 3 - self.mp * ct ** 2 / m))
        xacc = tmp - self.mp * self.l * thacc * ct / m
        x, xd = x + self.tau * xd, xd + self.tau * xacc
        th, thd = th + self.tau * thd, thd + self.tau * thacc
        self.s = np.array([x, xd, th, thd])
        self.t += 1
        terminated = abs(x) > self.x_lim or abs(th) > self.th_lim
        truncated = self.t >= self.max_steps
        return self.s.copy(), 1.0, terminated, truncated


SCALE = np.array([2.4, 3.0, 0.21, 3.0])   # rough input normalisation


# ------------------------------------------------------------------ MLP + Adam
class MLP:
    """x -> ReLU(W1 x + b1) -> ReLU(W2 h + b2) -> W3 h + b3 (one output per action)."""

    def __init__(self, sizes, rng):
        self.p = []
        for i, o in zip(sizes[:-1], sizes[1:]):
            self.p += [rng.normal(0, np.sqrt(2 / i), (i, o)), np.zeros(o)]
        self.m = [np.zeros_like(q) for q in self.p]
        self.v = [np.zeros_like(q) for q in self.p]
        self.k = 0

    def forward(self, x, keep=False):
        hs = [x]
        h = x
        n = len(self.p) // 2
        for j in range(n):
            h = h @ self.p[2 * j] + self.p[2 * j + 1]
            if j < n - 1:
                h = np.maximum(h, 0)
            hs.append(h)
        if keep:
            self.hs = hs
        return h

    def backward(self, gout):
        """Gradients of sum(gout * output) w.r.t. parameters (after forward(keep=True))."""
        n = len(self.p) // 2
        grads = [None] * len(self.p)
        g = gout
        for j in reversed(range(n)):
            hin = self.hs[j]
            grads[2 * j] = hin.T @ g
            grads[2 * j + 1] = g.sum(0)
            if j > 0:
                g = (g @ self.p[2 * j].T) * (self.hs[j] > 0)
        return grads

    def adam(self, grads, lr=1e-3, b1=0.9, b2=0.999, eps=1e-8):
        self.k += 1
        for i, gr in enumerate(grads):
            self.m[i] = b1 * self.m[i] + (1 - b1) * gr
            self.v[i] = b2 * self.v[i] + (1 - b2) * gr ** 2
            mh = self.m[i] / (1 - b1 ** self.k)
            vh = self.v[i] / (1 - b2 ** self.k)
            self.p[i] -= lr * mh / (np.sqrt(vh) + eps)

    def copy_from(self, other):
        self.p = [q.copy() for q in other.p]


def huber_grad(delta, kappa=1.0):
    """d/dq of the Huber loss of the TD error (q - y): the clipped error."""
    return np.clip(delta, -kappa, kappa)


# ------------------------------------------------------------------ DQN
def train_dqn(seed, steps=30000, buffer=20000, target_every=500, use_target=True,
              double=False, batch=32, gamma=0.99, lr=1e-3, warmup=1000,
              eps_decay=10000, eps_min=0.05, hidden=64, log_q=False):
    """Train DQN on CartPole. Returns (episode_end_steps, episode_returns)."""
    rng = np.random.default_rng(seed)
    env = CartPole(rng)
    net = MLP([4, hidden, hidden, 2], rng)
    tgt = MLP([4, hidden, hidden, 2], rng)
    tgt.copy_from(net)
    S = np.zeros((buffer, 4)); A = np.zeros(buffer, int); R = np.zeros(buffer)
    S2 = np.zeros((buffer, 4)); D = np.zeros(buffer)
    n_stored, ptr = 0, 0
    s = env.reset(); ret = 0.0
    ends, rets = [], []
    qlog = []
    for t in range(steps):
        eps = max(eps_min, 1 - (1 - eps_min) * t / eps_decay)
        if rng.random() < eps:
            a = int(rng.integers(2))
        else:
            a = int(net.forward(s[None] / SCALE)[0].argmax())
        s2, r, term, trunc = env.step(a)
        S[ptr], A[ptr], R[ptr], S2[ptr], D[ptr] = s, a, r, s2, float(term)
        ptr = (ptr + 1) % buffer; n_stored = min(n_stored + 1, buffer)
        ret += r
        s = s2
        if term or trunc:
            ends.append(t + 1); rets.append(ret)
            s = env.reset(); ret = 0.0
        if t >= warmup:
            idx = rng.integers(n_stored, size=batch)
            x, x2 = S[idx] / SCALE, S2[idx] / SCALE
            ev = tgt if use_target else net
            q2 = ev.forward(x2)
            if double:
                a2 = net.forward(x2).argmax(1)
                boot = q2[np.arange(batch), a2]
            else:
                boot = q2.max(1)
            y = R[idx] + gamma * (1 - D[idx]) * boot
            q = net.forward(x, keep=True)
            if t % 250 == 0:
                qlog.append((t, q.max(1).mean()))
            g = np.zeros_like(q)
            g[np.arange(batch), A[idx]] = huber_grad(q[np.arange(batch), A[idx]] - y) / batch
            net.adam(net.backward(g), lr=lr)
            if use_target and (t + 1) % target_every == 0:
                tgt.copy_from(net)
    if log_q:
        return np.array(ends), np.array(rets), np.array(qlog)
    return np.array(ends), np.array(rets)


def smooth_curve(ends, rets, grid):
    """Return of the most recent finished episode at each step of grid (0 before any)."""
    out = np.zeros(len(grid))
    j = np.searchsorted(ends, grid, side="right") - 1
    ok = j >= 0
    out[ok] = rets[j[ok]]
    return out


if __name__ == "__main__":
    import time
    t0 = time.time()
    e, r, q = train_dqn(0, steps=20000, log_q=True)
    print("one DQN run on CartPole: %.1fs, %d episodes" % (time.time() - t0, len(r)))
    print("returns of every 25th episode:", r[::25])
    print("ceiling on any value, 1/(1-gamma) =", 1 / (1 - 0.99))
