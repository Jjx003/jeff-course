"""Chapter 8: shared NumPy machinery for the craft-of-training figures.

* synth_digits(): a SYNTHETIC stand-in for MNIST (no internet, no real data).
  Digits 0-9 are rendered with nine TeX Gyre font faces, then randomly
  rotated, scaled, sheared, shifted, elastically warped, thickened or thinned,
  and sprinkled with noise, on a 28x28 grid with values in [0, 1].
* MLP: a ReLU multilayer perceptron with hand-written backward pass
  (Chapters 3-4), optional inverted dropout (Chapter 7), softmax
  cross-entropy computed stably with log-sum-exp.
* AdamW (Chapter 6), warmup-cosine schedule, gradient-norm clipping.

Imported by the other ch08_*.py scripts. Run directly, it gradient-checks the
MLP and prints dataset statistics; it draws no figure."""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
import pathlib
import numpy as np
from scipy import ndimage

_FONT_DIRS = [
    "/usr/share/texlive/texmf-dist/fonts/opentype/public/tex-gyre",
    "/usr/share/texmf/fonts/opentype/public/tex-gyre",
    "/usr/local/texlive/texmf-dist/fonts/opentype/public/tex-gyre",
]
FACES = ["pagella-regular", "termes-bold", "heros-regular", "heros-bold",
         "adventor-regular", "bonum-bold", "schola-italic", "chorus-mediumitalic",
         "cursor-bold"]


def _font_path(face):
    for d in _FONT_DIRS:
        p = pathlib.Path(d) / f"texgyre{face}.otf"
        if p.exists():
            return str(p)
    return None


def _templates(size=28, up=4):
    """One clean 28x28 rendering per (face, digit), shape (F, 10, 28, 28)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties
    out = []
    for face in FACES:
        path = _font_path(face)
        fp = FontProperties(fname=path) if path else FontProperties(family="serif")
        row = []
        for d in range(10):
            f = plt.figure(figsize=(1, 1), dpi=size * up)
            f.text(0.5, 0.5, str(d), ha="center", va="center", fontsize=58, fontproperties=fp)
            f.canvas.draw()
            img = 1 - np.asarray(f.canvas.buffer_rgba())[..., 0].astype(float) / 255.0
            plt.close(f)
            img = img.reshape(size, up, size, up).mean(axis=(1, 3))
            # centre by mass and normalise the height to about 20 px, like MNIST
            ys, xs = np.nonzero(img > 0.15)
            h = ys.max() - ys.min() + 1
            img = ndimage.zoom(img, 19.0 / h, order=1)
            canvas = np.zeros((size, size))
            cy, cx = ndimage.center_of_mass(img)
            oy, ox = int(round(size / 2 - cy)), int(round(size / 2 - cx))
            hh, ww = img.shape
            y0, x0 = max(0, oy), max(0, ox)
            y1, x1 = min(size, oy + hh), min(size, ox + ww)
            canvas[y0:y1, x0:x1] = img[y0 - oy:y1 - oy, x0 - ox:x1 - ox]
            row.append(np.clip(canvas / canvas.max(), 0, 1))
        out.append(row)
    return np.array(out)


def _distort(img, rng):
    s = img.shape[0]
    c = (s - 1) / 2
    ang = np.deg2rad(rng.uniform(-14, 14))
    sc = rng.uniform(0.82, 1.12)
    sh = rng.uniform(-0.25, 0.25)
    A = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]]) @ np.array([[1, sh], [0, 1]]) / sc
    off = c - A @ np.array([c, c]) + rng.uniform(-2.0, 2.0, 2)
    out = ndimage.affine_transform(img, A, offset=off, order=1)
    # elastic warp
    a = rng.uniform(1.0, 2.3)
    dy = ndimage.gaussian_filter(rng.uniform(-1, 1, (s, s)), 3.5) * a * 12
    dx = ndimage.gaussian_filter(rng.uniform(-1, 1, (s, s)), 3.5) * a * 12
    yy, xx = np.meshgrid(np.arange(s), np.arange(s), indexing="ij")
    out = ndimage.map_coordinates(out, [yy + dy, xx + dx], order=1)
    # stroke weight
    t = rng.integers(0, 3)
    if t == 0:
        out = ndimage.grey_dilation(out, size=(2, 2))
    elif t == 1:
        out = ndimage.grey_erosion(out, size=(2, 1)) * 0.5 + out * 0.5
    out = ndimage.gaussian_filter(out, rng.uniform(0.3, 0.8))
    out = out / max(out.max(), 1e-6) * rng.uniform(0.75, 1.0)
    out = out + rng.normal(0, rng.uniform(0.0, 0.08), out.shape)
    return np.clip(out, 0, 1)


def synth_digits(n=20000, seed=0):
    """Return X (n, 28, 28) float32 in [0,1], y (n,) int, face (n,) int.
    Synthetic: font-rendered digits with random distortions (not MNIST)."""
    rng = np.random.default_rng(seed)
    T = _templates()
    y = rng.integers(0, 10, n)
    face = rng.integers(0, len(FACES), n)
    X = np.empty((n, 28, 28), np.float32)
    for i in range(n):
        X[i] = _distort(T[face[i], y[i]], rng)
    return X, y, face


def splits(n_train=8000, n_val=2000, n_test=4000, seed=0):
    X, y, f = synth_digits(n_train + n_val + n_test, seed)
    X = X.reshape(len(X), -1)
    a, b = n_train, n_train + n_val
    return (X[:a], y[:a]), (X[a:b], y[a:b]), (X[b:], y[b:])


# ---------------------------------------------------------------- the model
def log_softmax(Z):
    m = Z.max(axis=1, keepdims=True)
    return Z - m - np.log(np.exp(Z - m).sum(axis=1, keepdims=True))


class MLP:
    """ReLU MLP. params: list of (W, b) with W shape (d_out, d_in)."""

    def __init__(self, sizes, seed=0, out_scale=1.0, p_keep=1.0, dtype=np.float32):
        rng = np.random.default_rng(seed)
        self.sizes, self.p_keep, self.rng = sizes, p_keep, np.random.default_rng(seed + 1000)
        self.W, self.b = [], []
        for i, (din, dout) in enumerate(zip(sizes[:-1], sizes[1:])):
            s = np.sqrt(2.0 / din) * (out_scale if i == len(sizes) - 2 else 1.0)
            self.W.append((rng.standard_normal((dout, din)) * s).astype(dtype))
            self.b.append(np.zeros(dout, dtype))

    @property
    def params(self):
        return self.W + self.b

    def forward(self, X, train=False):
        self.cache = []
        H = X
        L = len(self.W)
        for i in range(L):
            A = H @ self.W[i].T + self.b[i]
            if i < L - 1:
                Hn = np.maximum(A, 0)
                M = None
                if train and self.p_keep < 1.0:
                    M = (self.rng.random(Hn.shape) < self.p_keep) / self.p_keep
                    Hn = Hn * M
                self.cache.append((H, A, M))
                H = Hn
            else:
                self.cache.append((H, A, None))
                return A

    def loss_grads(self, X, y, train=True, logit_fn=None):
        """Mean cross-entropy and gradients (dW list, db list).
        logit_fn: optional (forward, backward) pair applied to the logits,
        used to simulate bugs such as a double softmax."""
        Z = self.forward(X, train)
        if logit_fn is not None:
            Zt, back = logit_fn(Z)
        else:
            Zt, back = Z, None
        lp = log_softmax(Zt)
        N = len(y)
        loss = -lp[np.arange(N), y].mean()
        dZ = np.exp(lp)
        dZ[np.arange(N), y] -= 1
        dZ /= N
        if back is not None:
            dZ = back(dZ)
        dW, db = [None] * len(self.W), [None] * len(self.W)
        G = dZ.astype(self.W[0].dtype)
        for i in reversed(range(len(self.W))):
            H, A, M = self.cache[i]
            dW[i] = G.T @ H
            db[i] = G.sum(0)
            if i > 0:
                G = G @ self.W[i]
                Hp, Ap, Mp = self.cache[i - 1]
                if Mp is not None:
                    G = G * Mp
                G = G * (Ap > 0)
        return loss, dW + db

    def predict(self, X, bs=4000):
        return np.concatenate([self.forward(X[i:i + bs]).argmax(1) for i in range(0, len(X), bs)])

    def evaluate(self, X, y, bs=4000):
        tot, corr = 0.0, 0
        for i in range(0, len(X), bs):
            Z = self.forward(X[i:i + bs])
            lp = log_softmax(Z)
            yy = y[i:i + bs]
            tot += -lp[np.arange(len(yy)), yy].sum()
            corr += (Z.argmax(1) == yy).sum()
        return tot / len(X), corr / len(X)


class AdamW:
    def __init__(self, params, lr=1e-3, b1=0.9, b2=0.999, eps=1e-8, wd=0.0, n_decay=None):
        self.lr, self.b1, self.b2, self.eps, self.wd = lr, b1, b2, eps, wd
        self.m = [np.zeros_like(p) for p in params]
        self.v = [np.zeros_like(p) for p in params]
        self.k = 0
        self.n_decay = len(params) if n_decay is None else n_decay  # decay only the first n (weights)

    def step(self, params, grads, lr=None):
        lr = self.lr if lr is None else lr
        self.k += 1
        c1, c2 = 1 - self.b1 ** self.k, 1 - self.b2 ** self.k
        ups = []
        for i, (p, g) in enumerate(zip(params, grads)):
            self.m[i] = self.b1 * self.m[i] + (1 - self.b1) * g
            self.v[i] = self.b2 * self.v[i] + (1 - self.b2) * g * g
            u = lr * (self.m[i] / c1) / (np.sqrt(self.v[i] / c2) + self.eps)
            if self.wd and i < self.n_decay:
                u = u + lr * self.wd * p
            p -= u.astype(p.dtype)
            ups.append(u)
        return ups


def sgd_step(params, grads, lr):
    ups = []
    for p, g in zip(params, grads):
        u = lr * g
        p -= u.astype(p.dtype)
        ups.append(u)
    return ups


def global_norm(grads):
    return float(np.sqrt(sum(float((g.astype(np.float64) ** 2).sum()) for g in grads)))


def clip_by_norm(grads, max_norm):
    n = global_norm(grads)
    if n > max_norm:
        s = max_norm / n
        grads = [g * s for g in grads]
    return grads, n


def warmup_cosine(k, K, W, peak):
    """Equation (6.x): linear warmup over W steps, cosine to zero at K. k = 1..K."""
    if k <= W:
        return peak * k / W
    return 0.5 * peak * (1 + np.cos(np.pi * (k - W) / (K - W)))


def ema(x, beta=0.9):
    """Bias-corrected exponential moving average (as in Adam)."""
    out, m = [], 0.0
    for k, v in enumerate(x, 1):
        m = beta * m + (1 - beta) * v
        out.append(m / (1 - beta ** k))
    return np.array(out)


def augment(X, rng, max_shift=2.0, max_rot=10.0):
    """Random small rotation + shift of a batch of flattened 28x28 images
    (label-preserving for digits, Chapter 7)."""
    B = len(X)
    imgs = X.reshape(B, 28, 28)
    ang = np.deg2rad(rng.uniform(-max_rot, max_rot, B))
    sh = rng.uniform(-max_shift, max_shift, (B, 2))
    c = 13.5
    yy, xx = np.meshgrid(np.arange(28) - c, np.arange(28) - c, indexing="ij")
    ca, sa = np.cos(ang)[:, None, None], np.sin(ang)[:, None, None]
    sy = ca * yy[None] - sa * xx[None] + c + sh[:, 0, None, None]
    sx = sa * yy[None] + ca * xx[None] + c + sh[:, 1, None, None]
    bb = np.broadcast_to(np.arange(B)[:, None, None], sy.shape)
    out = ndimage.map_coordinates(imgs, [bb, sy, sx], order=1, cval=float(imgs.min()))
    return out.reshape(B, -1).astype(X.dtype)


def train(net, tr, va, *, opt="adamw", lr=1e-3, wd=0.0, epochs=10, B=128, warm=100,
          schedule="cosine", clip=None, aug=False, shuffle=True, seed=0,
          eval_every=None, b2=0.999, eps=1e-8, logit_fn=None, max_steps=None,
          track_updates=False):
    """Minibatch training with full logging. Returns a dict of arrays.
    tr, va: (X, y) pairs (va may be None)."""
    Xtr, ytr = tr
    rng = np.random.default_rng(seed)
    nb = len(ytr) // B
    K = epochs * nb if max_steps is None else max_steps
    eval_every = eval_every or nb
    nW = len(net.W)
    o = AdamW(net.params, lr=lr, b2=b2, eps=eps, wd=wd, n_decay=nW) if opt == "adamw" else None
    log = dict(step=[], loss=[], gnorm=[], lr=[], ev_step=[], tr_loss=[], va_loss=[], va_acc=[],
               tr_acc=[], ratio=[])
    k = 0
    while k < K:
        perm = rng.permutation(len(ytr)) if shuffle else np.arange(len(ytr))
        for i in range(nb):
            if k >= K:
                break
            k += 1
            idx = perm[i * B:(i + 1) * B]
            Xb = Xtr[idx]
            if aug:
                Xb = augment(Xb, rng)
            loss, G = net.loss_grads(Xb, ytr[idx], train=True, logit_fn=logit_fn)
            if clip is not None:
                G, gn = clip_by_norm(G, clip)
            else:
                gn = global_norm(G)
            if schedule == "cosine":
                lk = warmup_cosine(k, K, warm, lr)
            elif callable(schedule):
                lk = schedule(k)
            else:
                lk = lr * min(1.0, k / warm) if warm else lr
            if not np.isfinite(loss):
                log["step"].append(k); log["loss"].append(np.nan); log["gnorm"].append(np.nan); log["lr"].append(lk)
                log["diverged"] = k
                break
            ups = o.step(net.params, G, lr=lk) if o else sgd_step(net.params, G, lk)
            log["step"].append(k); log["loss"].append(float(loss)); log["gnorm"].append(gn); log["lr"].append(lk)
            if track_updates:
                log["ratio"].append([float(np.sqrt((u ** 2).mean()) / np.sqrt((w ** 2).mean()))
                                     for u, w in zip(ups[:nW], net.W)])
            if va is not None and (k % eval_every == 0 or k == K):
                l1, a1 = net.evaluate(Xtr[:4000], ytr[:4000])
                l2, a2 = net.evaluate(*va)
                log["ev_step"].append(k); log["tr_loss"].append(l1); log["tr_acc"].append(a1)
                log["va_loss"].append(l2); log["va_acc"].append(a2)
        if "diverged" in log:
            break
    return {key: (np.array(v) if isinstance(v, list) else v) for key, v in log.items()}


def standardised_splits(**kw):
    (Xtr, ytr), (Xva, yva), (Xte, yte) = splits(**kw)
    mu, sd = Xtr.mean(), Xtr.std()
    f = lambda X: ((X - mu) / sd).astype(np.float32)
    return (f(Xtr), ytr), (f(Xva), yva), (f(Xte), yte), (mu, sd)


def _gradcheck():
    rng = np.random.default_rng(0)
    net = MLP([5, 7, 6, 3], seed=1, dtype=np.float64)
    X = rng.standard_normal((4, 5)); y = rng.integers(0, 3, 4)
    _, G = net.loss_grads(X, y, train=False)
    worst = 0
    for P, Gp in zip(net.params, G):
        for idx in np.ndindex(P.shape):
            old = P[idx]
            P[idx] = old + 1e-6; lp, _ = net.loss_grads(X, y, train=False)
            P[idx] = old - 1e-6; lm_, _ = net.loss_grads(X, y, train=False)
            P[idx] = old
            num = (lp - lm_) / 2e-6
            worst = max(worst, abs(num - Gp[idx]) / max(1e-8, abs(num) + abs(Gp[idx])))
    print("gradcheck worst relative error:", worst)


if __name__ == "__main__":
    _gradcheck()
    import time
    t = time.time()
    (Xtr, ytr), (Xva, yva), (Xte, yte) = splits()
    print("dataset", Xtr.shape, Xva.shape, Xte.shape, f"{time.time() - t:.1f}s")
    print("pixel mean/std", Xtr.mean(), Xtr.std(), "class counts", np.bincount(ytr))
