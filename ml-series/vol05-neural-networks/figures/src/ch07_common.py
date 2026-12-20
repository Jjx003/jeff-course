"""Chapter 7: shared NumPy machinery for the normalisation and
regularisation figures.

A tiny layer library with hand-written backward passes (as in Chapters 3-4):
Linear, ReLU, BatchNorm, LayerNorm, RMSNorm, Dropout and Residual blocks,
softmax cross-entropy, and minibatch SGD with optional momentum and weight
decay. Imported by the other ch07_*.py scripts; run directly it performs a
gradient check of every layer and draws no figure."""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np


# ---------------------------------------------------------------- data
def spirals(N=600, K=3, noise=0.2, seed=0):
    """Synthetic: K interleaved spiral arms in the plane, N points in total."""
    rng = np.random.default_rng(seed)
    n = N // K
    X, y = [], []
    for k in range(K):
        r = np.sqrt(rng.uniform(0.02, 1.0, n))
        t = 7.0 * r + 2 * np.pi * k / K + rng.normal(0, noise, n)
        X.append(np.c_[r * np.cos(t), r * np.sin(t)])
        y.append(np.full(n, k))
    return np.vstack(X), np.concatenate(y)


def moons(N=200, noise=0.25, seed=0):
    """Synthetic: two interleaving half-circles with Gaussian jitter."""
    rng = np.random.default_rng(seed)
    n = N // 2
    t1, t2 = rng.uniform(0, np.pi, n), rng.uniform(0, np.pi, N - n)
    X = np.r_[np.c_[np.cos(t1), np.sin(t1)], np.c_[1 - np.cos(t2), 0.5 - np.sin(t2)]]
    X = X + rng.normal(0, noise, X.shape)
    X = (X - np.array([0.5, 0.25])) / np.array([0.9, 0.55])
    return X, np.r_[np.zeros(n, int), np.ones(N - n, int)]


# ---------------------------------------------------------------- layers
class Layer:
    params: dict
    def __init__(self):
        self.params, self.grads, self.decay = {}, {}, set()
    def forward(self, X, train=True):
        raise NotImplementedError
    def backward(self, dY):
        raise NotImplementedError
    def layers(self):
        return [self]


class Linear(Layer):
    def __init__(self, din, dout, rng, gain=2.0, bias=True):
        super().__init__()
        self.params["W"] = rng.standard_normal((dout, din)) * np.sqrt(gain / din)
        if bias:
            self.params["b"] = np.zeros(dout)
        self.decay = {"W"}
    def forward(self, X, train=True):
        self.X = X
        Y = X @ self.params["W"].T
        return Y + self.params["b"] if "b" in self.params else Y
    def backward(self, dY):
        self.grads["W"] = dY.T @ self.X
        if "b" in self.params:
            self.grads["b"] = dY.sum(0)
        return dY @ self.params["W"]


class ReLU(Layer):
    def forward(self, X, train=True):
        self.mask = X > 0
        return X * self.mask
    def backward(self, dY):
        return dY * self.mask


class BatchNorm(Layer):
    """Normalise each column (feature) over the rows (examples) of a batch."""
    def __init__(self, d, momentum=0.1, eps=1e-5):
        super().__init__()
        self.params = {"gamma": np.ones(d), "beta": np.zeros(d)}
        self.run_mean, self.run_var = np.zeros(d), np.ones(d)
        self.m, self.eps = momentum, eps
    def forward(self, X, train=True):
        if train:
            mu, var = X.mean(0), X.var(0)
            n = X.shape[0]
            self.run_mean = (1 - self.m) * self.run_mean + self.m * mu
            self.run_var = (1 - self.m) * self.run_var + self.m * var * n / max(n - 1, 1)
        else:
            mu, var = self.run_mean, self.run_var
        self.inv = 1.0 / np.sqrt(var + self.eps)
        self.xhat = (X - mu) * self.inv
        return self.params["gamma"] * self.xhat + self.params["beta"]
    def backward(self, dY):
        self.grads["gamma"] = (dY * self.xhat).sum(0)
        self.grads["beta"] = dY.sum(0)
        g = dY * self.params["gamma"]                       # dL/dxhat
        # project out the mean and the component along xhat (Section 7.2)
        return self.inv * (g - g.mean(0) - self.xhat * (g * self.xhat).mean(0))


class LayerNorm(Layer):
    """Normalise each row (example) over its columns (features)."""
    def __init__(self, d, eps=1e-5, rms=False):
        super().__init__()
        self.params = {"gamma": np.ones(d)}
        if not rms:
            self.params["beta"] = np.zeros(d)
        self.eps, self.rms = eps, rms
    def forward(self, X, train=True):
        mu = 0.0 if self.rms else X.mean(1, keepdims=True)
        ms = ((X - mu) ** 2).mean(1, keepdims=True)
        self.inv = 1.0 / np.sqrt(ms + self.eps)
        self.xhat = (X - mu) * self.inv
        out = self.params["gamma"] * self.xhat
        return out + self.params["beta"] if not self.rms else out
    def backward(self, dY):
        self.grads["gamma"] = (dY * self.xhat).sum(0)
        if not self.rms:
            self.grads["beta"] = dY.sum(0)
        g = dY * self.params["gamma"]
        proj = self.xhat * (g * self.xhat).mean(1, keepdims=True)
        if self.rms:
            return self.inv * (g - proj)
        return self.inv * (g - g.mean(1, keepdims=True) - proj)


class Dropout(Layer):
    """Inverted dropout: keep each unit with probability p, divide by p."""
    def __init__(self, p_keep, rng):
        super().__init__()
        self.p, self.rng = p_keep, rng
    def forward(self, X, train=True):
        if not train or self.p >= 1:
            self.mask = 1.0
            return X
        self.mask = (self.rng.random(X.shape) < self.p) / self.p
        return X * self.mask
    def backward(self, dY):
        return dY * self.mask


class Seq(Layer):
    def __init__(self, *layers):
        super().__init__()
        self.ls = list(layers)
    def forward(self, X, train=True):
        for l in self.ls:
            X = l.forward(X, train)
        return X
    def backward(self, dY):
        for l in reversed(self.ls):
            dY = l.backward(dY)
        return dY
    def layers(self):
        return [m for l in self.ls for m in l.layers()]


class Residual(Seq):
    """out = X + body(X)."""
    def forward(self, X, train=True):
        return X + super().forward(X, train)
    def backward(self, dY):
        return dY + super().backward(dY)


# ---------------------------------------------------------------- loss / training
def xent(Z, y):
    """Mean softmax cross-entropy and its gradient with respect to the logits."""
    Z = Z - Z.max(1, keepdims=True)
    P = np.exp(Z); P /= P.sum(1, keepdims=True)
    n = len(y)
    loss = -np.mean(np.log(P[np.arange(n), y] + 1e-300))
    dZ = P.copy(); dZ[np.arange(n), y] -= 1
    return loss, dZ / n, P


def sgd_step(model, lr, wd=0.0, mom=0.0, state=None):
    """SGD (PyTorch-style momentum) with weight decay on 'decay' params only."""
    for i, l in enumerate(model.layers()):
        for k, p in l.params.items():
            g = l.grads[k]
            if wd and k in l.decay:
                g = g + wd * p
            if mom:
                key = (i, k)
                state[key] = mom * state.get(key, 0.0) + g
                g = state[key]
            p -= lr * g


def accuracy(model, X, y):
    return np.mean(model.forward(X, train=False).argmax(1) == y)


def mlp(din, dout, width, depth, rng, norm=None, residual=False, p_keep=1.0):
    """A ReLU MLP. With residual=True, each hidden block is
    h + W2 relu(norm(W1 h)) style: h + Linear(ReLU(Norm(Linear(h))))."""
    L = [Linear(din, width, rng)]
    for _ in range(depth):
        body = [Linear(width, width, rng)]
        if norm == "bn":
            body.append(BatchNorm(width))
        elif norm == "ln":
            body.append(LayerNorm(width))
        body.append(ReLU())
        if p_keep < 1:
            body.append(Dropout(p_keep, rng))
        L.append(Residual(*body) if residual else Seq(*body))
    L.append(Linear(width, dout, rng, gain=1.0))
    return Seq(*L)


# ---------------------------------------------------------------- self-test
def _gradcheck():
    rng = np.random.default_rng(1)
    X = rng.standard_normal((7, 4)); y = rng.integers(0, 3, 7)
    for name, model in [
        ("bn", Seq(Linear(4, 5, rng), BatchNorm(5), ReLU(), Linear(5, 3, rng))),
        ("ln", Seq(Linear(4, 5, rng), LayerNorm(5), ReLU(), Linear(5, 3, rng))),
        ("rms", Seq(Linear(4, 5, rng), LayerNorm(5, rms=True), ReLU(), Linear(5, 3, rng))),
        ("res", Seq(Linear(4, 5, rng), Residual(Linear(5, 5, rng), BatchNorm(5), ReLU()),
                    Linear(5, 3, rng))),
    ]:
        for l in model.layers():                       # random gamma/beta
            for k in ("gamma", "beta"):
                if k in l.params:
                    l.params[k] += rng.normal(0, 0.3, l.params[k].shape)
        loss, dZ, _ = xent(model.forward(X), y); model.backward(dZ)
        worst = 0
        for l in model.layers():
            for k, p in l.params.items():
                num = np.zeros_like(p)
                for idx in np.ndindex(p.shape):
                    old = p[idx]
                    p[idx] = old + 1e-6; lp = xent(model.forward(X), y)[0]
                    p[idx] = old - 1e-6; lm_ = xent(model.forward(X), y)[0]
                    p[idx] = old; num[idx] = (lp - lm_) / 2e-6
                worst = max(worst, np.abs(num - l.grads[k]).max() / (np.abs(num).max() + 1e-3))
        print(f"gradcheck {name}: worst relative error {worst:.1e}")
        assert worst < 1e-5


if __name__ == "__main__":
    _gradcheck()
