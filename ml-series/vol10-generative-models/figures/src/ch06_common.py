"""Chapter 6 shared helpers (seeded, deterministic, NumPy only).

* Gaussian-mixture "data" in any dimension, and the EXACT quantities of its
  noised versions under a general Gaussian path x_t = a x_0 + b eps:
  density, score grad log p_t, posterior means E[eps | x_t], E[x_0 | x_t],
  and the path velocity E[a' x_0 + b' eps | x_t].  Because a Gaussian mixture
  stays a Gaussian mixture when Gaussian noise is added, every field and
  every trajectory drawn from these helpers is computed from the true maths.
* The variance-preserving (VP) SDE schedule beta(t) = 0.1 + 19.9 t on [0, 1]
  (the continuous limit of the DDPM linear schedule, T = 1000).
* A tiny MLP with manual backprop and Adam, for the flow-matching demo.
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import numpy as np

# ---------------------------------------------------------------- mixtures


class Mixture:
    """sum_k pi_k N(m_k, v_k I) in R^D.  means: (K, D); var: (K,) or scalar."""

    def __init__(self, pis, means, var):
        self.pi = np.asarray(pis, float) / np.sum(pis)
        self.m = np.atleast_2d(np.asarray(means, float))
        if self.m.shape[0] != len(self.pi):
            self.m = self.m.T
        self.v = np.broadcast_to(np.asarray(var, float), self.pi.shape).copy()
        self.D = self.m.shape[1]

    def sample(self, n, rng):
        k = rng.choice(len(self.pi), size=n, p=self.pi)
        return self.m[k] + np.sqrt(self.v[k])[:, None] * rng.standard_normal((n, self.D))

    # -- noised marginal under x_t = a x0 + b eps -------------------------
    def _resp(self, x, a, b):
        x = np.atleast_2d(x)
        var = a * a * self.v + b * b                       # (K,)
        d = x[:, None, :] - a * self.m[None]               # (N, K, D)
        logw = (np.log(self.pi) - 0.5 * self.D * np.log(2 * np.pi * var)
                - 0.5 * (d ** 2).sum(-1) / var)            # (N, K)
        mx = logw.max(1, keepdims=True)
        w = np.exp(logw - mx)
        logp = (mx[:, 0] + np.log(w.sum(1)))
        r = w / w.sum(1, keepdims=True)
        return r, d, var, logp

    def logpdf(self, x, a=1.0, b=0.0):
        return self._resp(x, a, b)[3]

    def score(self, x, a=1.0, b=0.0):
        r, d, var, _ = self._resp(x, a, b)
        return (r[:, :, None] * (-d / var[None, :, None])).sum(1)

    def eps_hat(self, x, a, b):
        r, d, var, _ = self._resp(x, a, b)
        return (r[:, :, None] * (b * d / var[None, :, None])).sum(1)

    def x0_hat(self, x, a, b):
        r, d, var, _ = self._resp(x, a, b)
        e = self.m[None] + (a * self.v / var)[None, :, None] * d
        return (r[:, :, None] * e).sum(1)

    def velocity(self, x, a, b, da, db):
        """E[a' x0 + b' eps | x_t = x]: the marginal velocity of the path."""
        r, d, var, _ = self._resp(x, a, b)
        e0 = self.m[None] + (a * self.v / var)[None, :, None] * d
        ee = (b / var)[None, :, None] * d
        return (r[:, :, None] * (da * e0 + db * ee)).sum(1)


# ---------------------------------------------------------------- VP SDE
BMIN, BMAX = 0.1, 20.0


def beta(t):
    return BMIN + (BMAX - BMIN) * np.asarray(t, float)


def vp_alpha(t):
    """alpha(t) = exp(-1/2 int_0^t beta)  (the signal coefficient)."""
    t = np.asarray(t, float)
    return np.exp(-0.5 * (BMIN * t + 0.5 * (BMAX - BMIN) * t * t))


def vp_sigma(t):
    return np.sqrt(1.0 - vp_alpha(t) ** 2)


# ---------------------------------------------------------------- tiny MLP


def time_embed(t, dim=16):
    t = np.asarray(t, float)[:, None]
    k = np.arange(dim // 2)[None, :]
    freq = np.exp(np.log(100.0) * k / (dim // 2 - 1))     # 1 .. 100
    return np.concatenate([np.sin(t * freq), np.cos(t * freq)], 1)


class MLP:
    """Fully connected, SiLU hidden activations, manual backprop."""

    def __init__(self, din, h, dout, rng, depth=3):
        sizes = [din] + [h] * depth + [dout]
        self.W = [rng.standard_normal((a, b)) * np.sqrt(2.0 / a)
                  for a, b in zip(sizes[:-1], sizes[1:])]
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
            h = a / (1 + np.exp(-a)) if i < L - 1 else a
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
            q -= lr * (m / (1 - self.b1 ** self.k)) / (np.sqrt(v / (1 - self.b2 ** self.k)) + self.eps)


def clean_axes(ax, lim=None, box=True):
    if lim is not None:
        ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)
    ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(box); s.set_color("#cccccc"); s.set_linewidth(0.5)
