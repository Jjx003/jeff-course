"""Chapter 5 helper module (imported by the other ch05_*.py scripts; running it
directly only runs a quick self-test and writes no figure).

Everything in Chapter 5 is computed on a synthetic "toy world" because the book
must build offline, without pretrained ImageNet networks:

* render_shapes(): 32x32 grey-scale images, one object (ring, cross, triangle,
  square) at a random position, size and rotation, on a noisy background with
  random clutter strokes.
* render_textured(): silhouettes (disk, square, triangle, plus) filled with
  a texture (stripes, checks, dots, zigzag), for the shape-vs-texture study.
* TinyCNN: conv5x5(8) -> ReLU -> maxpool2 -> conv3x3(16) -> ReLU -> maxpool2
  -> conv3x3(32) -> ReLU -> global average pool -> linear(K).  Pure NumPy, with
  a hand-written backward pass that also returns the gradient with respect to
  the input image (needed for saliency maps, feature visualisation and
  adversarial examples).
"""
from __future__ import annotations

import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")   # tiny matrices: threads only add overhead

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

SHAPES = ["ring", "cross", "triangle", "square"]
S = 32          # image side
SS = 4          # supersampling factor for anti-aliasing


# ----------------------------------------------------------------- rendering
def _grid(n=S, ss=SS):
    t = (np.arange(n * ss) + 0.5) / ss
    return np.meshgrid(t, t)          # X (columns), Y (rows), in pixel units


_GX, _GY = _grid()


def _down(m):
    return m.reshape(S, SS, S, SS).mean(axis=(1, 3))


def shape_mask(kind, cx, cy, size, angle, thick=2.2):
    """Anti-aliased coverage mask in [0,1] for one object."""
    u0, v0 = _GX - cx, _GY - cy
    c, s = np.cos(angle), np.sin(angle)
    u, v = c * u0 + s * v0, -s * u0 + c * v0
    if kind == "ring":
        r = np.hypot(u, v)
        m = np.abs(r - size * 0.85) < thick / 2
    elif kind == "cross":
        L = size
        m = ((np.abs(u) < thick / 2) & (np.abs(v) < L)) | ((np.abs(v) < thick / 2) & (np.abs(u) < L))
    elif kind == "triangle":
        # filled equilateral triangle with circumradius `size`
        # intersection of three half-planes whose normals are 120 degrees apart
        m = np.ones_like(u, bool)
        for k in range(3):
            a = np.pi / 2 + 2 * np.pi * k / 3
            m &= (u * np.cos(a) + v * np.sin(a)) > -size / 2
    elif kind == "square":
        L = size * 0.8
        d = np.maximum(np.abs(u), np.abs(v))
        m = (d < L) & (d > L - thick)
    elif kind == "disk":
        m = np.hypot(u, v) < size
    elif kind == "box":
        m = np.maximum(np.abs(u), np.abs(v)) < size * 0.85
    elif kind == "plus":
        a = size * 0.38
        m = ((np.abs(u) < a) & (np.abs(v) < size)) | ((np.abs(v) < a) & (np.abs(u) < size))
    elif kind == "bigtriangle":
        m = np.ones_like(u, bool)
        for k in range(3):
            a = np.pi / 2 + 2 * np.pi * k / 3
            m &= (u * np.cos(a) + v * np.sin(a)) > -size * 0.65

    else:
        raise ValueError(kind)
    return _down(m.astype(float))


def render_shapes(n, rng, classes=SHAPES, clutter=3, noise=0.07):
    X = np.zeros((n, 1, S, S))
    y = rng.integers(0, len(classes), n)
    for i in range(n):
        bg = rng.uniform(0.1, 0.3)
        img = np.full((S, S), bg)
        # clutter: short faint strokes
        for _ in range(rng.integers(0, clutter + 1)):
            x0, y0 = rng.uniform(0, S, 2)
            ang = rng.uniform(0, np.pi)
            ln = rng.uniform(3, 7)
            u0, v0 = _GX - x0, _GY - y0
            c, s = np.cos(ang), np.sin(ang)
            u, v = c * u0 + s * v0, -s * u0 + c * v0
            m = _down(((np.abs(v) < 0.6) & (np.abs(u) < ln)).astype(float))
            img = img + m * rng.uniform(0.15, 0.4)
        size = rng.uniform(5.0, 8.0)
        cx, cy = rng.uniform(size + 1, S - size - 1, 2)
        m = shape_mask(classes[y[i]], cx, cy, size, rng.uniform(0, 2 * np.pi))
        val = rng.uniform(0.75, 1.0)
        img = img * (1 - m) + val * m
        img = img + rng.normal(0, noise, (S, S))
        X[i, 0] = np.clip(img, 0, 1)
    return X, y


TEXTURES = ["stripes", "checks", "dots", "zigzag"]


def texture(kind, rng, period=6.0):
    """A full 32x32 texture pattern in [0,1] with a random phase."""
    ph = rng.uniform(0, period, 2)
    x, y = _GX + ph[0], _GY + ph[1]
    if kind == "stripes":
        t = (np.mod(y, period) < period / 2)
    elif kind == "checks":
        t = (np.mod(x, period) < period / 2) ^ (np.mod(y, period) < period / 2)
    elif kind == "dots":
        t = np.hypot(np.mod(x, period) - period / 2, np.mod(y, period) - period / 2) < period * 0.28
    elif kind == "zigzag":
        tri = np.abs(np.mod(x, period) - period / 2)
        t = np.mod(y + tri, period) < period / 2
    elif kind == "vstripes":
        t = (np.mod(x, period) < period / 2)
    elif kind == "noise":
        t = rng.random((S, S)).repeat(SS, 0).repeat(SS, 1) > 0.5
    elif kind == "grid":
        t = (np.mod(x, period) < 1.0) | (np.mod(y, period) < 1.0)
    elif kind == "diag":
        t = np.mod(x + y, period) < period / 2
    else:
        raise ValueError(kind)
    return _down(t.astype(float))


SILHOUETTES = ["disk", "box", "bigtriangle", "plus"]


def render_textured(shape_idx, tex_kinds, rng, noise=0.05, bg=(0.05, 0.15), lo=0.3, amp=0.7):
    """shape_idx: array of silhouette indices; tex_kinds: list of texture names.
    A dark background (grey level in `bg`) and a silhouette whose pixels run
    from `lo` (texture 'off') to `lo + amp` (texture 'on')."""
    n = len(shape_idx)
    X = np.zeros((n, 1, S, S))
    for i in range(n):
        size = rng.uniform(8.5, 11.0)
        cx, cy = rng.uniform(size + 1.5, S - size - 1.5, 2)
        m = shape_mask(SILHOUETTES[shape_idx[i]], cx, cy, size, rng.uniform(0, 2 * np.pi))
        tex = texture(tex_kinds[i], rng)
        b = rng.uniform(*bg)
        img = b * (1 - m) + m * (lo + amp * tex)
        img = img + rng.normal(0, noise, (S, S))
        X[i, 0] = np.clip(img, 0, 1)
    return X


# ----------------------------------------------------------------- network
# Internally activations are stored channels-first-then-batch, (C, N, H, W),
# so that the im2col matrix and the convolution output need no transposes.
F = np.float32


def _cols(x, k, pad):
    C, N, H, W = x.shape
    xp = np.pad(x, ((0, 0), (0, 0), (pad, pad), (pad, pad)))
    Ho, Wo = H + 2 * pad - k + 1, W + 2 * pad - k + 1
    cols = np.empty((C, k, k, N, Ho, Wo), x.dtype)
    for u in range(k):
        for v in range(k):
            cols[:, u, v] = xp[:, :, u:u + Ho, v:v + Wo]
    return cols.reshape(C * k * k, -1), Ho, Wo


def conv(x, W, b, pad):
    """x: (Ci,N,H,W), W: (Co,Ci,k,k) -> (Co,N,Ho,Wo). Cross-correlation."""
    Co, Ci, k, _ = W.shape
    cols, Ho, Wo = _cols(x, k, pad)
    out = W.reshape(Co, -1) @ cols
    if not np.isscalar(b):
        out += b[:, None]
    return out.reshape(Co, x.shape[1], Ho, Wo), cols


def conv_back(dy, cols, W, pad, need_dx=True):
    Co = dy.shape[0]
    k = W.shape[2]
    d2 = dy.reshape(Co, -1)
    dW = (d2 @ cols.T).reshape(W.shape)
    db = d2.sum(1)
    dx = None
    if need_dx:
        Wf = np.ascontiguousarray(W.transpose(1, 0, 2, 3)[:, :, ::-1, ::-1])
        dx, _ = conv(dy, Wf, 0.0, k - 1 - pad)
    return dx, dW, db


def pool(x):
    C, N, H, W = x.shape
    r = x.reshape(C, N, H // 2, 2, W // 2, 2)
    m = np.maximum(np.maximum(r[:, :, :, 0, :, 0], r[:, :, :, 0, :, 1]),
                   np.maximum(r[:, :, :, 1, :, 0], r[:, :, :, 1, :, 1]))
    return m, (r == m[:, :, :, None, :, None])


def pool_back(dy, mask, shape):
    return (mask * dy[:, :, :, None, :, None]).reshape(shape)


class TinyCNN:
    """conv5x5 -> ReLU -> pool -> conv3x3 -> ReLU -> pool -> conv3x3 -> ReLU -> GAP -> linear.
    Public methods take and return batches in the usual (N, C, H, W) layout."""

    def __init__(self, K=4, seed=0, widths=(8, 16, 32)):
        rng = np.random.default_rng(seed)
        c1, c2, c3 = widths
        he = lambda *s: rng.normal(0, np.sqrt(2.0 / np.prod(s[1:])), s).astype(F)
        self.p = {
            "W1": he(c1, 1, 5, 5), "b1": np.zeros(c1, F),
            "W2": he(c2, c1, 3, 3), "b2": np.zeros(c2, F),
            "W3": he(c3, c2, 3, 3), "b3": np.zeros(c3, F),
            "Wf": rng.normal(0, np.sqrt(1.0 / c3), (K, c3)).astype(F), "bf": np.zeros(K, F),
        }

    def forward(self, x):
        p = self.p
        x = np.ascontiguousarray(x.transpose(1, 0, 2, 3), dtype=F)
        a1, c1 = conv(x, p["W1"], p["b1"], 2); h1 = np.maximum(a1, 0)
        q1, i1 = pool(h1)
        a2, c2 = conv(q1, p["W2"], p["b2"], 1); h2 = np.maximum(a2, 0)
        q2, i2 = pool(h2)
        a3, c3 = conv(q2, p["W3"], p["b3"], 1); h3 = np.maximum(a3, 0)
        g = h3.mean(axis=(2, 3))                    # (C3, N)
        z = (p["Wf"] @ g).T + p["bf"]               # (N, K)
        self.cache = (x, a1, c1, h1, q1, i1, a2, c2, h2, q2, i2, a3, c3, h3, g)
        return z.astype(np.float64)

    def acts(self, layer):
        """Activations of layer 1, 2 or 3 (after ReLU) from the last forward, as (N,C,H,W)."""
        h = {1: self.cache[3], 2: self.cache[8], 3: self.cache[13]}[layer]
        return h.transpose(1, 0, 2, 3)

    def backward(self, dz, need_dx=False):
        p = self.p
        x, a1, c1, h1, q1, i1, a2, c2, h2, q2, i2, a3, c3, h3, g = self.cache
        dz = dz.astype(F)
        gr = {"Wf": dz.T @ g.T, "bf": dz.sum(0)}
        dg = p["Wf"].T @ dz.T                       # (C3, N)
        da3 = (dg[:, :, None, None] / F(h3.shape[2] * h3.shape[3])) * (a3 > 0)
        dq2, gr["W3"], gr["b3"] = conv_back(da3, c3, p["W3"], 1)
        da2 = pool_back(dq2, i2, h2.shape) * (a2 > 0)
        dq1, gr["W2"], gr["b2"] = conv_back(da2, c2, p["W2"], 1)
        da1 = pool_back(dq1, i1, h1.shape) * (a1 > 0)
        dx, gr["W1"], gr["b1"] = conv_back(da1, c1, p["W1"], 2, need_dx)
        if dx is not None:
            dx = dx.transpose(1, 0, 2, 3).astype(np.float64)
        return gr, dx

    # convenience -----------------------------------------------------
    def predict(self, x, bs=500):
        return np.concatenate([self.forward(x[i:i + bs]) for i in range(0, len(x), bs)])

    def input_grad(self, x, cls):
        """Gradient of logit `cls` (int or array) w.r.t. the input batch."""
        z = self.forward(x)
        dz = np.zeros_like(z)
        dz[np.arange(len(x)), cls] = 1.0
        return self.backward(dz, need_dx=True)[1], z

    def loss_grad_input(self, x, y):
        """Gradient of the cross-entropy loss w.r.t. the input batch."""
        z = self.forward(x)
        pr = softmax(z)
        dz = pr.copy(); dz[np.arange(len(x)), y] -= 1
        return self.backward(dz, need_dx=True)[1], pr


def softmax(z):
    e = np.exp(z - z.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def train(net, X, y, steps=1200, bs=64, lr=3e-3, seed=0, augment=None, log=False):
    rng = np.random.default_rng(seed)
    m = {k: np.zeros_like(v) for k, v in net.p.items()}
    v = {k: np.zeros_like(v) for k, v in net.p.items()}
    b1, b2 = 0.9, 0.999
    for t in range(1, steps + 1):
        idx = rng.integers(0, len(X), bs)
        xb, yb = X[idx], y[idx]
        if augment is not None:
            xb = augment(xb, rng)
        z = net.forward(xb)
        pr = softmax(z)
        dz = pr.copy(); dz[np.arange(bs), yb] -= 1; dz /= bs
        gr, _ = net.backward(dz)
        lr_t = lr * 0.5 * (1 + np.cos(np.pi * t / steps))
        for k in net.p:
            m[k] = b1 * m[k] + (1 - b1) * gr[k]
            v[k] = b2 * v[k] + (1 - b2) * gr[k] ** 2
            net.p[k] -= lr_t * (m[k] / (1 - b1 ** t)) / (np.sqrt(v[k] / (1 - b2 ** t)) + 1e-8)
        if log and t % 200 == 0:
            loss = -np.log(pr[np.arange(bs), yb] + 1e-12).mean()
            print(f"step {t} loss {loss:.3f}")
    return net


def cam(net, x, cls):
    """Class activation maps (8x8) for a batch x and class index/array cls."""
    net.forward(x)
    h3 = net.acts(3).astype(np.float64)
    w = net.p["Wf"][np.atleast_1d(cls)].astype(np.float64)    # (N or 1, C)
    if w.shape[0] == 1:
        w = np.repeat(w, len(x), 0)
    return np.einsum("nc,nchw->nhw", w, h3)


def upsample(m, f=4):
    """Bilinear upsampling of (..., h, w) maps by integer factor f (pixel-centre aligned)."""
    h, w = m.shape[-2:]
    def coords(n):
        t = (np.arange(n * f) + 0.5) / f - 0.5
        t = np.clip(t, 0, n - 1)
        i0 = np.floor(t).astype(int); i1 = np.minimum(i0 + 1, n - 1)
        return i0, i1, t - i0
    r0, r1, fr = coords(h)
    c0, c1, fc = coords(w)
    top = m[..., r0, :][..., c0] * (1 - fc) + m[..., r0, :][..., c1] * fc
    bot = m[..., r1, :][..., c0] * (1 - fc) + m[..., r1, :][..., c1] * fc
    return top * (1 - fr[:, None]) + bot * fr[:, None]


def cached(name, builder):
    """Optional train-once cache used while developing the figures: if the
    environment variable CH05_CACHE_DIR is set, results are pickled there, keyed
    by this module's source. Without it (as in the normal build) nothing is cached."""
    import hashlib, pathlib, pickle
    d = os.environ.get("CH05_CACHE_DIR")
    if not d:
        return builder()
    here = pathlib.Path(__file__).resolve()
    key = hashlib.sha1(here.read_bytes()).hexdigest()[:12]
    f = pathlib.Path(d) / f"ch05_{name}_{key}.pkl"
    if f.exists():
        return pickle.loads(f.read_bytes())
    val = builder()
    f.write_bytes(pickle.dumps(val))
    return val


def main_model(seed=0, n_train=6000, steps=1400):
    """The chapter's main toy classifier, trained on the four-shape world.
    Returns (net, (Xtr, ytr, Xte, yte), test accuracy)."""
    def build():
        rng = np.random.default_rng(seed)
        Xtr, ytr = render_shapes(n_train, rng)
        Xte, yte = render_shapes(1000, rng)
        net = TinyCNN(K=4, seed=seed)
        train(net, Xtr, ytr, steps=steps, seed=seed)
        acc = (net.predict(Xte).argmax(1) == yte).mean()
        return net.p, acc
    p, acc = cached("main_model", build)
    rng = np.random.default_rng(seed)          # regenerate the same data
    Xtr, ytr = render_shapes(n_train, rng)
    Xte, yte = render_shapes(1000, rng)
    net = TinyCNN(K=4, seed=seed); net.p = p
    return net, (Xtr, ytr, Xte, yte), acc


if __name__ == "__main__":
    # self-test: numerical gradient check of the backward pass, no figure output
    rng = np.random.default_rng(1)
    net = TinyCNN(K=4, seed=1)
    x = rng.random((2, 1, S, S)); y = np.array([0, 2])
    def L(xx):
        pr = softmax(net.forward(xx)); return -np.log(pr[np.arange(2), y]).sum()
    gx, _ = net.loss_grad_input(x, y)
    for _ in range(3):
        i = tuple(rng.integers(0, s) for s in x.shape)
        e = np.zeros_like(x); e[i] = 1e-3
        num = (L(x + e) - L(x - e)) / 2e-3
        print("input grad check", gx[i], num)
