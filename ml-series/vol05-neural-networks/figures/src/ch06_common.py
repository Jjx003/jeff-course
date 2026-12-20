"""Chapter 6: shared NumPy machinery for the optimiser figures.

A synthetic three-arm spiral classification problem, a small ReLU MLP with
hand-written backprop (as in Chapter 3), and the optimisers of the chapter
(SGD, SGD+momentum in the PyTorch convention, Adam with optional L2 term,
AdamW) plus warmup/cosine schedules. Imported by the other ch06_*.py
scripts; run directly it performs a gradient check and draws no figure."""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np


def spirals(N=1500, K=3, noise=0.15, seed=0):
    """Synthetic: K interleaved spiral arms in the plane, N points in total."""
    rng = np.random.default_rng(seed)
    n = N // K
    X, y = [], []
    for k in range(K):
        r = np.linspace(0.15, 1.0, n)
        t = 10.0 * r + 2 * np.pi * k / K + rng.normal(0, noise, n)
        X.append(np.c_[r * np.cos(t), r * np.sin(t)])
        y.append(np.full(n, k))
    return np.vstack(X), np.concatenate(y)


def init_mlp(sizes, seed=0):
    """He initialisation (Chapter 5): W ~ N(0, 2/fan_in), b = 0."""
    rng = np.random.default_rng(seed)
    params = []
    for i in range(len(sizes) - 1):
        params.append(rng.standard_normal((sizes[i + 1], sizes[i])) * np.sqrt(2.0 / sizes[i]))
        params.append(np.zeros(sizes[i + 1]))
    return params


def loss_and_grads(params, X, y, act="relu"):
    """Softmax cross-entropy of a ReLU (or tanh) MLP; returns loss, grads."""
    L = len(params) // 2
    hs, As = [X], []
    for l in range(L):
        a = hs[-1] @ params[2 * l].T + params[2 * l + 1]
        As.append(a)
        if l < L - 1:
            hs.append(np.maximum(a, 0) if act == "relu" else np.tanh(a))
    z = As[-1] - As[-1].max(1, keepdims=True)
    p = np.exp(z); p /= p.sum(1, keepdims=True)
    n = len(y)
    loss = -np.mean(np.log(p[np.arange(n), y] + 1e-12))
    d = p.copy(); d[np.arange(n), y] -= 1; d /= n
    grads = [None] * len(params)
    for l in range(L - 1, -1, -1):
        grads[2 * l] = d.T @ hs[l]
        grads[2 * l + 1] = d.sum(0)
        if l > 0:
            d = d @ params[2 * l]
            d = d * (As[l - 1] > 0) if act == "relu" else d * (1 - hs[l] ** 2)
    return loss, grads


class Optimizer:
    """One class, five optimisers. kind in {sgd, momentum, adam, adam_l2, adamw}."""
    def __init__(self, params, kind, lr, beta1=0.9, beta2=0.999, eps=1e-8, wd=0.0):
        self.kind, self.lr, self.b1, self.b2, self.eps, self.wd = kind, lr, beta1, beta2, eps, wd
        self.m = [np.zeros_like(p) for p in params]
        self.v = [np.zeros_like(p) for p in params]
        self.k = 0

    def step(self, params, grads, lr_scale=1.0):
        self.k += 1
        lr = self.lr * lr_scale
        steps = []
        for i, (p, g) in enumerate(zip(params, grads)):
            if self.kind in ("sgd", "momentum", "adam_l2") and self.wd:
                g = g + self.wd * p                      # L2 term in the gradient
            if self.kind == "sgd":
                d = lr * g
            elif self.kind == "momentum":                # PyTorch convention
                self.m[i] = self.b1 * self.m[i] + g
                d = lr * self.m[i]
            else:                                        # the Adam family
                self.m[i] = self.b1 * self.m[i] + (1 - self.b1) * g
                self.v[i] = self.b2 * self.v[i] + (1 - self.b2) * g * g
                mh = self.m[i] / (1 - self.b1 ** self.k)
                vh = self.v[i] / (1 - self.b2 ** self.k)
                d = lr * mh / (np.sqrt(vh) + self.eps)
                if self.kind == "adamw" and self.wd:
                    d = d + lr * self.wd * p             # decoupled decay
            p -= d
            steps.append(d)
        return steps


def warmup_cosine(k, K, warm, floor=0.0):
    """Multiplier on the peak learning rate at step k (0-based) of K."""
    if k < warm:
        return (k + 1) / warm
    s = (k - warm) / max(1, K - warm)
    return floor + (1 - floor) * 0.5 * (1 + np.cos(np.pi * s))


def train(kind, lr, sizes=(2, 64, 64, 64, 3), steps=3000, B=64, seed=0,
          data_seed=0, wd=0.0, sched=None, record_every=25, act="relu",
          stop_below=None, **kw):
    """Minibatch training on the spirals. Returns steps, full-batch losses."""
    X, y = spirals(seed=data_seed)
    params = init_mlp(list(sizes), seed=seed)
    opt = Optimizer(params, kind, lr, wd=wd, **kw)
    rng = np.random.default_rng(1000 + seed)
    ks, losses = [], []
    perm, pos = rng.permutation(len(y)), 0
    for k in range(steps):
        if pos + B > len(y):
            perm, pos = rng.permutation(len(y)), 0
        idx = perm[pos:pos + B]; pos += B
        _, g = loss_and_grads(params, X[idx], y[idx], act)
        scale = 1.0 if sched is None else sched(k, steps)
        opt.step(params, g, scale)
        if (k + 1) % record_every == 0 or k == 0:
            Lf, _ = loss_and_grads(params, X, y, act)
            ks.append(k + 1); losses.append(Lf if np.isfinite(Lf) else np.nan)
            if not np.isfinite(Lf) or Lf > 50:
                ks.append(steps); losses.append(np.nan)
                break
            if stop_below is not None and Lf < stop_below:
                break
    return np.array(ks), np.array(losses), params


if __name__ == "__main__":
    X, y = spirals(N=60)
    P = init_mlp([2, 8, 8, 3], seed=1)
    L0, G = loss_and_grads(P, X, y)
    h, worst = 1e-6, 0.0
    for i, p in enumerate(P):
        for j in range(min(p.size, 6)):
            old = p.flat[j]
            p.flat[j] = old + h; Lp, _ = loss_and_grads(P, X, y)
            p.flat[j] = old - h; Lm, _ = loss_and_grads(P, X, y)
            p.flat[j] = old
            worst = max(worst, abs((Lp - Lm) / (2 * h) - G[i].flat[j]))
    print("max gradient-check error:", worst)
    assert worst < 1e-6
