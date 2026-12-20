"""Chapter 6: shared pieces for the policy-gradient figures (no figure of its own).

* VecCartPole: N copies of the classic cart-and-pole task (Barto, Sutton and
  Anderson 1983) stepped in parallel with NumPy, same physics constants as the
  widely used Gym version: +1 reward per step, an episode terminates when the
  pole tilts past 12 degrees or the cart leaves [-2.4, 2.4], and is truncated
  after 500 steps. Finished copies reset automatically.
* Tiny NumPy networks with Adam: a linear softmax policy over the two actions
  and a one-hidden-layer tanh value network (the critic).
* rollout(): collect a batch, compute GAE advantages; train(): vanilla policy
  gradient (one step per batch) or PPO (several clipped epochs per batch).
"""
import numpy as np

SCALE = np.array([2.4, 3.0, 0.21, 3.0])    # rough input normalisation


class VecCartPole:
    g, mc, mp, l, F, tau = 9.8, 1.0, 0.1, 0.5, 10.0, 0.02
    x_lim, th_lim, max_steps = 2.4, 12 * 2 * np.pi / 360, 500

    def __init__(self, n, rng):
        self.n, self.rng = n, rng
        self.s = rng.uniform(-0.05, 0.05, size=(n, 4))
        self.t = np.zeros(n, dtype=int)
        self.ep_ret = np.zeros(n)

    def step(self, a):
        x, xd, th, thd = self.s.T
        f = np.where(a == 1, self.F, -self.F)
        ct, st = np.cos(th), np.sin(th)
        m = self.mc + self.mp
        tmp = (f + self.mp * self.l * thd ** 2 * st) / m
        thacc = (self.g * st - ct * tmp) / (self.l * (4 / 3 - self.mp * ct ** 2 / m))
        xacc = tmp - self.mp * self.l * thacc * ct / m
        s2 = np.stack([x + self.tau * xd, xd + self.tau * xacc,
                       th + self.tau * thd, thd + self.tau * thacc], axis=1)
        self.t += 1
        self.ep_ret += 1.0
        term = (np.abs(s2[:, 0]) > self.x_lim) | (np.abs(s2[:, 2]) > self.th_lim)
        trunc = (self.t >= self.max_steps) & ~term
        done = term | trunc
        finished = self.ep_ret[done].copy()
        s_next_true = s2.copy()                       # for bootstrapping on truncation
        if done.any():
            s2[done] = self.rng.uniform(-0.05, 0.05, size=(done.sum(), 4))
            self.t[done] = 0
            self.ep_ret[done] = 0.0
        self.s = s2
        return s2.copy(), np.ones(self.n), term, trunc, s_next_true, finished


class Adam:
    def __init__(self, params, lr):
        self.p, self.lr = params, lr
        self.m = [np.zeros_like(q) for q in params]
        self.v = [np.zeros_like(q) for q in params]
        self.k = 0

    def step(self, grads, ascent=False):
        self.k += 1
        sgn = 1.0 if ascent else -1.0
        for q, g, m, v in zip(self.p, grads, self.m, self.v):
            m *= 0.9; m += 0.1 * g
            v *= 0.999; v += 0.001 * g * g
            mh, vh = m / (1 - 0.9 ** self.k), v / (1 - 0.999 ** self.k)
            q += sgn * self.lr * mh / (np.sqrt(vh) + 1e-8)


class LinearSoftmax:
    """p(right | s) = sigmoid(w . s/SCALE + b): a two-action softmax policy."""

    def __init__(self, rng):
        self.w, self.b = np.zeros(4), np.zeros(1)
        self.params = [self.w, self.b]

    def prob_right(self, s):
        z = (s / SCALE) @ self.w + self.b[0]
        return 1 / (1 + np.exp(-z))

    def logp_and_grad(self, s, a):
        """log pi(a|s) and its gradient (per sample) w.r.t. (w, b)."""
        p = self.prob_right(s)
        logp = np.where(a == 1, np.log(p + 1e-12), np.log(1 - p + 1e-12))
        score = (a - p)                                # d log pi / d z
        return logp, score[:, None] * (s / SCALE), score[:, None]


class Critic:
    def __init__(self, rng, h=32):
        self.W1 = rng.normal(0, 1 / 2, (4, h)); self.b1 = np.zeros(h)
        self.W2 = rng.normal(0, 1 / np.sqrt(h), (h, 1)); self.b2 = np.zeros(1)
        self.params = [self.W1, self.b1, self.W2, self.b2]

    def __call__(self, s):
        return (np.tanh((s / SCALE) @ self.W1 + self.b1) @ self.W2 + self.b2)[:, 0]

    def grads(self, s, target):
        x = s / SCALE
        h = np.tanh(x @ self.W1 + self.b1)
        v = (h @ self.W2 + self.b2)[:, 0]
        e = (v - target)[:, None] / len(s)              # d(0.5 mean err^2)/dv
        gW2 = h.T @ e; gb2 = e.sum(0)
        dh = (e @ self.W2.T) * (1 - h ** 2)
        return [x.T @ dh, dh.sum(0), gW2, gb2]


VSCALE = 100.0   # the critic predicts returns / 100


def rollout(env, pol, crit, T, rng, gamma=0.99, lam=0.95):
    n = env.n
    S = np.zeros((T, n, 4)); A = np.zeros((T, n), int); R = np.zeros((T, n))
    V = np.zeros((T, n)); Vn = np.zeros((T, n)); D = np.zeros((T, n)); LP = np.zeros((T, n))
    finished = []
    s = env.s.copy()
    for t in range(T):
        p = pol.prob_right(s)
        a = (rng.random(n) < p).astype(int)
        S[t], A[t] = s, a
        LP[t] = np.where(a == 1, np.log(p), np.log(1 - p))
        V[t] = crit(s) * VSCALE
        s2, r, term, trunc, s_true, fin = env.step(a)
        finished += list(fin)
        R[t] = r
        Vn[t] = np.where(term, 0.0, crit(s_true) * VSCALE)   # bootstrap unless truly terminal
        D[t] = term | trunc
        s = s2
    delta = R + gamma * Vn - V
    adv = np.zeros((T, n)); last = np.zeros(n)
    for t in reversed(range(T)):
        last = delta[t] + gamma * lam * (1 - D[t]) * last
        adv[t] = last
    ret = adv + V
    f = lambda X: X.reshape(T * n, *X.shape[2:])
    return f(S), f(A), f(LP), f(adv), f(ret), finished


def train(method, seed, total_steps=150_000, n_envs=8, T=256, lr=3e-3,
          epochs=10, minibatch=256, clip=0.2, gamma=0.99, lam=0.95):
    """Returns (env steps at each finished episode, its return)."""
    rng = np.random.default_rng(seed)
    env = VecCartPole(n_envs, rng)
    pol, crit = LinearSoftmax(rng), Critic(rng)
    opt_p, opt_v = Adam(pol.params, lr), Adam(crit.params, 1e-3)
    steps, xs, ys = 0, [], []
    while steps < total_steps:
        S, A, LP, ADV, RET, fin = rollout(env, pol, crit, T, rng, gamma, lam)
        steps += T * n_envs
        xs += [steps] * len(fin); ys += fin
        ADV = (ADV - ADV.mean()) / (ADV.std() + 1e-8)
        N = len(S)
        if method == "pg":
            _, gw, gb = pol.logp_and_grad(S, A)
            opt_p.step([(ADV[:, None] * gw).mean(0), (ADV[:, None] * gb).mean(0)], ascent=True)
            for _ in range(epochs):
                for idx in np.array_split(rng.permutation(N), N // minibatch):
                    opt_v.step(crit.grads(S[idx], RET[idx] / VSCALE))
        else:  # ppo
            for _ in range(epochs):
                for idx in np.array_split(rng.permutation(N), N // minibatch):
                    lp, gw, gb = pol.logp_and_grad(S[idx], A[idx])
                    ratio = np.exp(lp - LP[idx]); adv = ADV[idx]
                    # gradient of min(r A, clip(r) A): r A grad-log-pi where unclipped term is active
                    active = ~(((adv > 0) & (ratio > 1 + clip)) | ((adv < 0) & (ratio < 1 - clip)))
                    wgt = (ratio * adv * active)[:, None]
                    opt_p.step([(wgt * gw).mean(0), (wgt * gb).mean(0)], ascent=True)
                    opt_v.step(crit.grads(S[idx], RET[idx] / VSCALE))
    return np.array(xs), np.array(ys)


if __name__ == "__main__":   # quick self-test
    import time
    for m, lr in [("pg", 3e-3), ("pg", 3e-2), ("ppo", 3e-3)]:
        t0 = time.time()
        x, y = train(m, 0, lr=lr)
        print(m, lr, f"{time.time()-t0:.1f}s", [int(np.mean(y[(x > k) & (x <= k + 15000)])) if ((x > k) & (x <= k + 15000)).any() else -1 for k in range(0, 150000, 15000)])
