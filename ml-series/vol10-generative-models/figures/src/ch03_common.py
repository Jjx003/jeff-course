"""Chapter 3 shared helpers (imported by the other ch03_*.py scripts).

A tiny NumPy GAN toolkit: a multilayer perceptron with leaky-ReLU hidden
layers and hand-written backpropagation, Adam, and one alternating GAN
training step (discriminator update, then non-saturating generator update).
Also the "ring of eight Gaussians" toy dataset used for the mode-collapse
figures.  Everything is seeded, so every run gives the same pictures.

Running this file directly only performs a quick gradient self-test.
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")       # tiny matrices: threads only hurt
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np


class MLP:
    """MLP with leaky-ReLU (or tanh) hidden layers and a linear output layer."""

    def __init__(self, sizes, rng, slope=0.2, act="lrelu"):
        self.act = act
        self.W = [rng.standard_normal((a, b)) * np.sqrt(2.0 / a)
                  for a, b in zip(sizes[:-1], sizes[1:])]
        self.b = [np.zeros(b) for b in sizes[1:]]
        self.slope = slope

    def params(self):
        return self.W + self.b

    def forward(self, x):
        self.cache = []
        h = x
        L = len(self.W)
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            a = h @ W + b
            self.cache.append((h, a))
            if i == L - 1:
                h = a
            elif self.act == "tanh":
                h = np.tanh(a)
            else:
                h = np.where(a > 0, a, self.slope * a)
        return h

    def backward(self, gout):
        """Given dLoss/dOutput, return (param grads, dLoss/dInput)."""
        L = len(self.W)
        gW, gb = [None] * L, [None] * L
        g = gout
        for i in reversed(range(L)):
            h, a = self.cache[i]
            if i != L - 1:
                if self.act == "tanh":
                    g = g * (1 - np.tanh(a) ** 2)
                else:
                    g = g * np.where(a > 0, 1.0, self.slope)
            gW[i] = h.T @ g
            gb[i] = g.sum(0)
            g = g @ self.W[i].T
        return gW + gb, g


class Adam:
    def __init__(self, params, lr=1e-3, b1=0.5, b2=0.999, eps=1e-8):
        self.p, self.lr, self.b1, self.b2, self.eps = params, lr, b1, b2, eps
        self.m = [np.zeros_like(q) for q in params]
        self.v = [np.zeros_like(q) for q in params]
        self.t = 0

    def step(self, grads):
        self.t += 1
        for q, g, m, v in zip(self.p, grads, self.m, self.v):
            m *= self.b1; m += (1 - self.b1) * g
            v *= self.b2; v += (1 - self.b2) * g * g
            mh = m / (1 - self.b1 ** self.t)
            vh = v / (1 - self.b2 ** self.t)
            q -= self.lr * mh / (np.sqrt(vh) + self.eps)


def sig(a):
    return 0.5 * (1 + np.tanh(0.5 * a))


def softplus(a):
    return np.logaddexp(0, a)


def d_step(G, D, optD, xreal, z):
    """Discriminator: minimise -mean log D(x) - mean log(1 - D(G(z)))."""
    n = len(xreal)
    xf = G.forward(z)
    ar = D.forward(xreal)
    g1, _ = D.backward(-(1 - sig(ar)) / n)        # d/da softplus(-a)
    af = D.forward(xf)
    g2, _ = D.backward(sig(af) / n)               # d/da softplus(a)
    optD.step([a + b for a, b in zip(g1, g2)])
    return softplus(-ar).mean() + softplus(af).mean()


def g_step(G, D, optG, z):
    """Generator, non-saturating loss: minimise -mean log D(G(z))."""
    n = len(z)
    af = D.forward(G.forward(z))
    _, gx = D.backward(-(1 - sig(af)) / n)
    gG, _ = G.backward(gx)
    optG.step(gG)
    return softplus(-af).mean()


def ring(n, rng, K=8, R=2.0, s=0.05):
    """Mixture of K small Gaussians evenly spaced on a circle of radius R."""
    k = rng.integers(0, K, n)
    th = 2 * np.pi * k / K
    return np.c_[R * np.cos(th), R * np.sin(th)] + s * rng.standard_normal((n, 2))


def ring_modes(K=8, R=2.0):
    th = 2 * np.pi * np.arange(K) / K
    return R * np.cos(th), R * np.sin(th)


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    net = MLP([2, 5, 1], rng)
    x = rng.standard_normal((4, 2))
    out = net.forward(x)
    _, gx = net.backward(np.ones_like(out))
    e = 1e-6
    num = (net.forward(x + [e, 0]).sum() - net.forward(x - [e, 0]).sum()) / (2 * e)
    assert abs(num - gx[:, 0].sum()) < 1e-6
    print("ch03_common self-test passed")
