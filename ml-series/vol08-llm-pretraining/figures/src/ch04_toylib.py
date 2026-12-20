"""Chapter 4: a tiny character-level language model in NumPy (no figures).

Shared by the Chapter 4 experiment scripts. The data is the frozen snapshot
of this series' own prose used in Chapters 1-2 (ch01_corpus.txt.gz), read
as characters (89 distinct symbols). The model is a Bengio-style MLP that
reads the previous K = 8 characters (16-dimensional embeddings), has two
ReLU hidden layers of width d, and outputs logits over the characters.
It is trained with Adam. It stands in for a Transformer: it is small enough
that a learning-rate sweep over several widths runs in about a minute.

Two parametrisations are implemented, both written so that they coincide at
the base width d0 = 64:
  "sp"   standard: every weight matrix W ~ N(0, 1/fan_in); one global LR.
  "mup"  maximal-update (muP, Adam version of Yang et al. 2022, Table 3):
         hidden and output matrices get Adam LR scaled by d0/d; the output
         matrix is initialised with variance d0/d^2 instead of 1/d.
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import sys, pathlib
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
K, EMB, D0 = 8, 16, 64
_DATA = None


def data():
    global _DATA
    if _DATA is None:
        from ch01_bpelib import load_corpus
        text = load_corpus()
        chars = sorted(set(text))
        idx = {ch: i for i, ch in enumerate(chars)}
        _DATA = (np.array([idx[ch] for ch in text], dtype=np.int32), chars)
    return _DATA


def batch(rng, B, split="train"):
    arr, _ = data()
    cut = int(0.95 * len(arr))
    lo, hi = (0, cut - K - 1) if split == "train" else (cut, len(arr) - K - 1)
    s = rng.integers(lo, hi, B)
    return arr[s[:, None] + np.arange(K)], arr[s + K]


def init(d, rng, param="sp"):
    V = len(data()[1]); n0 = K * EMB
    f32 = np.float32
    P = {"E": rng.standard_normal((V, EMB)).astype(f32),
         "W1": (rng.standard_normal((n0, d)) / np.sqrt(n0)).astype(f32), "b1": np.zeros(d, f32),
         "W2": (rng.standard_normal((d, d)) / np.sqrt(d)).astype(f32), "b2": np.zeros(d, f32)}
    s3 = 1 / np.sqrt(d) if param == "sp" else np.sqrt(D0) / d
    P["W3"] = (rng.standard_normal((d, V)) * s3).astype(f32)
    P["b3"] = np.zeros(V, f32)
    lrmult = {k: 1.0 for k in P}
    if param == "mup":
        lrmult["W2"] = lrmult["W3"] = D0 / d
    return P, lrmult


def forward(P, X):
    B = X.shape[0]
    x0 = P["E"][X].reshape(B, -1)
    a1 = x0 @ P["W1"] + P["b1"]; h1 = np.maximum(a1, 0)
    a2 = h1 @ P["W2"] + P["b2"]; h2 = np.maximum(a2, 0)
    z = h2 @ P["W3"] + P["b3"]
    return dict(x0=x0, a1=a1, h1=h1, a2=a2, h2=h2, z=z)


def loss_grad(P, X, Y, need_grad=True):
    B = X.shape[0]
    c = forward(P, X); z = c["z"]
    zm = z.max(1, keepdims=True); ez = np.exp(z - zm); S = ez.sum(1, keepdims=True)
    logZ = (np.log(S) + zm)[:, 0]
    loss = float(np.mean(logZ - z[np.arange(B), Y]))
    if not need_grad:
        return loss
    dz = ez / S; dz[np.arange(B), Y] -= 1; dz /= B
    G = {"W3": c["h2"].T @ dz, "b3": dz.sum(0)}
    da2 = (dz @ P["W3"].T) * (c["a2"] > 0)
    G["W2"] = c["h1"].T @ da2; G["b2"] = da2.sum(0)
    da1 = (da2 @ P["W2"].T) * (c["a1"] > 0)
    G["W1"] = c["x0"].T @ da1; G["b1"] = da1.sum(0)
    dx0 = (da1 @ P["W1"].T).reshape(B, K, EMB)
    gE = np.zeros_like(P["E"]); np.add.at(gE, X, dx0); G["E"] = gE
    return loss, G, dict(da1=da1, da2=da2, dz=dz)


class Adam:
    def __init__(self, P, lrmult, b1=0.9, b2=0.95, eps=1e-8):
        self.m = {k: np.zeros_like(v) for k, v in P.items()}
        self.v = {k: np.zeros_like(v) for k, v in P.items()}
        self.lrmult, self.b1, self.b2, self.eps, self.t = lrmult, b1, b2, eps, 0

    def step(self, P, G, lr):
        self.t += 1; t, b1, b2 = self.t, self.b1, self.b2
        upd2 = par2 = 0.0
        for k in P:
            self.m[k] = b1 * self.m[k] + (1 - b1) * G[k]
            self.v[k] = b2 * self.v[k] + (1 - b2) * G[k] ** 2
            mh = self.m[k] / (1 - b1 ** t); vh = self.v[k] / (1 - b2 ** t)
            u = lr * self.lrmult[k] * mh / (np.sqrt(vh) + self.eps)
            P[k] -= u
            upd2 += float((u ** 2).sum()); par2 += float((P[k] ** 2).sum())
        return np.sqrt(upd2 / par2)


def global_norm(G):
    return float(np.sqrt(sum(float((g ** 2).sum()) for g in G.values())))


def train(d, lr, steps, param="sp", seed=0, warmup=0, B=128, clip=None, b2=0.95,
          eval_every=0, n_eval=2048):
    """Returns dict with per-step train loss, grad norm; optional val curve."""
    rng = np.random.default_rng(seed)
    P, lm_ = init(d, rng, param)
    opt = Adam(P, lm_, b2=b2)
    if eval_every:
        Xv, Yv = batch(np.random.default_rng(12345), n_eval, "val")
    tl, gn, val = [], [], []
    for t in range(1, steps + 1):
        X, Y = batch(rng, B)
        loss, G, _ = loss_grad(P, X, Y)
        g = global_norm(G)
        if clip and g > clip:
            for k in G:
                G[k] *= clip / g
        f = min(1.0, t / warmup) if warmup else 1.0
        opt.step(P, G, lr * f)
        tl.append(loss); gn.append(g)
        if not np.isfinite(loss):
            break
        if eval_every and t % eval_every == 0:
            val.append((t, loss_grad(P, Xv, Yv, need_grad=False)))
    return dict(train=np.array(tl), gnorm=np.array(gn), val=np.array(val), P=P)


if __name__ == "__main__":
    pass   # library only
