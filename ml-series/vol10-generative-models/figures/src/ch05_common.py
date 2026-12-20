"""Chapter 5 shared helpers: the DDPM noise schedule, a 2D Swiss-roll toy
dataset, a tiny NumPy MLP noise predictor (manual backprop + Adam), and a
DDPM trainer/sampler.  Used by ch05_toy.py.  Seeded and deterministic."""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")   # tiny matrices: threads only add overhead
import numpy as np

T = 1000
BETA = np.linspace(1e-4, 0.02, T)          # BETA[t-1] = beta_t, t = 1..T
ALPHA = 1.0 - BETA
ABAR = np.cumprod(ALPHA)                    # ABAR[t-1] = alpha-bar_t


def abar(t):
    """alpha-bar_t for integer array t in 0..T (alpha-bar_0 = 1)."""
    t = np.asarray(t)
    return np.where(t == 0, 1.0, ABAR[np.maximum(t, 1) - 1])


def cosine_abar(t, s=0.008):
    f = lambda u: np.cos((u / T + s) / (1 + s) * np.pi / 2) ** 2
    return f(np.asarray(t, float)) / f(0.0)


def swiss_roll(n, rng, noise=0.02):
    u = 1.5 * np.pi * (1 + 2 * rng.random(n))
    x = np.stack([u * np.cos(u), u * np.sin(u)], 1) / 10.0
    return x + noise * rng.standard_normal(x.shape)


def time_embed(t, dim=32):
    """Sinusoidal embedding of the step index (as in Transformers)."""
    t = np.asarray(t, float)[:, None]
    k = np.arange(dim // 2)[None, :]
    freq = np.exp(-np.log(1000.0) * k / (dim // 2))
    return np.concatenate([np.sin(t * freq), np.cos(t * freq)], 1)


class MLP:
    """[x, emb(t)] -> hidden (SiLU) x 3 -> 2.  Manual backprop."""

    def __init__(self, din, h, dout, rng, depth=3):
        sizes = [din] + [h] * depth + [dout]
        self.W = [rng.standard_normal((a, b)) * np.sqrt(2.0 / a) for a, b in zip(sizes[:-1], sizes[1:])]
        self.b = [np.zeros(b) for b in sizes[1:]]
        self.W[-1] *= 0.1

    def params(self):
        return self.W + self.b

    def forward(self, x):
        self.cache = []
        h = x
        L = len(self.W)
        for i in range(L):
            a = h @ self.W[i] + self.b[i]
            self.cache.append((h, a))
            if i < L - 1:
                s = 1 / (1 + np.exp(-a))
                h = a * s
            else:
                h = a
        return h

    def backward(self, g):
        L = len(self.W)
        gW, gb = [None] * L, [None] * L
        for i in reversed(range(L)):
            h, a = self.cache[i]
            if i < L - 1:
                s = 1 / (1 + np.exp(-a))
                g = g * (s * (1 + a * (1 - s)))
            gW[i] = h.T @ g
            gb[i] = g.sum(0)
            g = g @ self.W[i].T
        return gW + gb


class Adam:
    def __init__(self, params, lr=1e-3, b1=0.9, b2=0.999, eps=1e-8):
        self.p, self.lr, self.b1, self.b2, self.eps = params, lr, b1, b2, eps
        self.m = [np.zeros_like(q) for q in params]
        self.v = [np.zeros_like(q) for q in params]
        self.k = 0

    def step(self, grads, lr=None):
        lr = self.lr if lr is None else lr
        self.k += 1
        for q, g, m, v in zip(self.p, grads, self.m, self.v):
            m *= self.b1; m += (1 - self.b1) * g
            v *= self.b2; v += (1 - self.b2) * g * g
            mh = m / (1 - self.b1 ** self.k)
            vh = v / (1 - self.b2 ** self.k)
            q -= lr * mh / (np.sqrt(vh) + self.eps)


def eps_net(net, x, t):
    return net.forward(np.concatenate([x, time_embed(t)], 1))


def train(rng, iters=12000, batch=512, h=128, lr=2e-3, log_every=100):
    """Train epsilon-prediction (L_simple) on the Swiss roll. Returns net, losses."""
    net = MLP(2 + 32, h, 2, rng)
    opt = Adam(net.params(), lr=lr)
    losses = []
    ema_loss = None
    for it in range(iters):
        x0 = swiss_roll(batch, rng)
        t = rng.integers(1, T + 1, batch)
        e = rng.standard_normal(x0.shape)
        ab = abar(t)[:, None]
        xt = np.sqrt(ab) * x0 + np.sqrt(1 - ab) * e
        out = eps_net(net, xt, t)
        diff = out - e
        loss = (diff ** 2).sum(1).mean()
        grads = net.backward(2 * diff / batch)
        cur_lr = lr * 0.5 * (1 + np.cos(np.pi * it / iters))   # cosine decay
        opt.step(grads, cur_lr)
        ema_loss = loss if ema_loss is None else 0.98 * ema_loss + 0.02 * loss
        if it % log_every == 0:
            losses.append((it, loss, ema_loss))
    return net, np.array(losses)


def sample(net, n, rng, keep=(), x=None):
    """Ancestral DDPM sampling with sigma_t^2 = beta_t. Returns final x and
    a dict of snapshots {t: x_t} for t in keep (t = T means the start)."""
    if x is None:
        x = rng.standard_normal((n, 2))
    snaps = {T: x.copy()} if T in keep else {}
    for t in range(T, 0, -1):
        tt = np.full(n, t)
        e = eps_net(net, x, tt)
        a, ab, b = ALPHA[t - 1], ABAR[t - 1], BETA[t - 1]
        mean = (x - b / np.sqrt(1 - ab) * e) / np.sqrt(a)
        z = rng.standard_normal(x.shape) if t > 1 else 0.0
        x = mean + np.sqrt(b) * z
        if (t - 1) in keep:
            snaps[t - 1] = x.copy()
    return x, snaps
