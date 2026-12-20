"""Chapter 8 helper: a tiny, real, attention-only Transformer trained in NumPy.
Heads are named layer.head counting from 1 (code indices (l, r) are 0-based).

Everything the Chapter 8 figures say about "the toy model" comes from this
file.  The model is the kind analysed in Elhage et al. (2021): two layers of
attention (H heads each), no MLPs, no layer norm, no biases, learned
positional embeddings, and an unembedding.  Because nothing but attention and
addition happens, the logits are an exact sum of the contributions of the
embeddings and of every head (the residual stream is a plain sum).

Shapes (row convention, as in Volume 7):
    X0 = E[x] + P            (T, d)      E: (V, d), P: (Tmax, d)
    head (l, r):  Q = X Wq, K = X Wk, Vv = X Wv  (T, dh);  A = causal softmax
                  out = A Vv Wo               (T, d),   Wo: (dh, d)
    X_l = X_{l-1} + sum_r out_{l,r}
    logits = X_2 Wu          (T, V)      Wu: (d, V)

Training data (synthetic, disclosed in the captions): sequences of T = 48
tokens from a random first-order Markov chain over V = 24 symbols, into which
we paste three copies of earlier stretches of the same sequence (lengths 6-12).
So two skills pay off: learning the bigram statistics (easy) and copying
from earlier in the context (needs an induction circuit).

Training (4000 Adam steps, batch 64, seeded) takes about two minutes on one
CPU core; weights, a snapshot at step 1000 and the training log are cached
in ch08_model.npz.  load() trains only if the cache is missing; running this
file prints statistics (delete the cache to retrain from scratch).
"""
from __future__ import annotations

import pathlib
import time

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
CACHE = HERE / "ch08_model.npz"

V, T, D, H, DH, L = 24, 48, 32, 2, 16, 2
STEPS, BATCH, LR = 4000, 64, 1e-2
NPASTE = 3
SNAP_EVERY = 25
SNAPS = (1000,)
SEED = 0

_rng_chain = np.random.default_rng(123)
TRANS = _rng_chain.dirichlet(np.full(V, 0.25), size=V)   # Markov chain rows
TRANS = 0.98 * TRANS + 0.02 / V


# ---------------------------------------------------------------- data
def sample_batch(rng, B=BATCH, T=T):
    x = np.empty((B, T), dtype=np.int64)
    x[:, 0] = rng.integers(V, size=B)
    cum = np.cumsum(TRANS, axis=1)
    for t in range(1, T):
        u = rng.random(B)
        x[:, t] = (u[:, None] > cum[x[:, t - 1]]).sum(1).clip(max=V - 1)
    for b in range(B):                       # paste NPASTE earlier stretches
        for _ in range(NPASTE):
            Ls = rng.integers(6, 13)
            src = rng.integers(0, T - 2 * Ls + 1)
            dst = rng.integers(src + Ls, T - Ls + 1)
            x[b, dst:dst + Ls] = x[b, src:src + Ls].copy()
    return x


def repeated_random(rng, B, half):
    """`half` distinct random tokens, then the same tokens again (the ICL probe).
    Distinct tokens make the copy unambiguous: each token occurs once per half."""
    a = np.argsort(rng.random((B, V)), axis=1)[:, :half]
    return np.concatenate([a, a], axis=1)


# ---------------------------------------------------------------- model
def init_params(rng):
    p = {"E": rng.normal(0, 1 / np.sqrt(D), (V, D)),
         "P": rng.normal(0, 1 / np.sqrt(D), (T, D)),
         "Wu": rng.normal(0, 1 / np.sqrt(D), (D, V))}
    for l in range(L):
        for r in range(H):
            for m in "qkv":
                p[f"W{m}{l}{r}"] = rng.normal(0, 1 / np.sqrt(D), (D, DH))
            p[f"Wo{l}{r}"] = rng.normal(0, 1 / np.sqrt(DH), (DH, D))
    for k in p:
        p[k] = p[k].astype(np.float32)
    return p


def _softmax(s):
    s = s - s.max(-1, keepdims=True)
    e = np.exp(s)
    return e / e.sum(-1, keepdims=True)


def forward(p, x, ablate=(), keep_cache=False, patch=None):
    """x: (B, T) ints.  ablate: set of (l, r) heads whose output is zeroed.
    patch: optional dict {(l, r): out_array} replacing head outputs.
    Returns logits and a dict with streams, attention patterns, head outputs."""
    B, Tn = x.shape
    X = p["E"][x] + p["P"][:Tn]
    mask = np.triu(np.full((Tn, Tn), -1e9), 1)
    cache = {"X0": X, "A": {}, "out": {}, "Z": {}, "Q": {}, "K": {}, "Vv": {}, "Xin": {}}
    streams = [X]
    for l in range(L):
        Xin = X
        add = np.zeros_like(X)
        for r in range(H):
            Q = Xin @ p[f"Wq{l}{r}"]
            K = Xin @ p[f"Wk{l}{r}"]
            Vv = Xin @ p[f"Wv{l}{r}"]
            S = Q @ K.transpose(0, 2, 1) / np.sqrt(DH) + mask
            A = _softmax(S)
            Z = A @ Vv
            out = Z @ p[f"Wo{l}{r}"]
            if patch is not None and (l, r) in patch:
                out = patch[(l, r)]
            if (l, r) in ablate:
                out = np.zeros_like(out)
            add = add + out
            cache["A"][(l, r)] = A
            cache["out"][(l, r)] = out
            if keep_cache:
                cache["Q"][(l, r)], cache["K"][(l, r)] = Q, K
                cache["Vv"][(l, r)], cache["Z"][(l, r)] = Vv, Z
        cache["Xin"][l] = Xin
        X = Xin + add
        streams.append(X)
    logits = X @ p["Wu"]
    cache["streams"] = streams
    return logits, cache


def xent(logits, x):
    """Per-position next-token loss (nats): predict x[:, t+1] from position t."""
    lg = logits[:, :-1]
    lg = lg - lg.max(-1, keepdims=True)
    lse = np.log(np.exp(lg).sum(-1))
    tgt = np.take_along_axis(lg, x[:, 1:, None], -1)[..., 0]
    return lse - tgt                              # (B, T-1)


def loss_and_grads(p, x):
    B, Tn = x.shape
    logits, c = forward(p, x, keep_cache=True)
    lg = logits[:, :-1]
    pr = _softmax(lg)
    nll = xent(logits, x)
    loss = nll.mean()
    dlog = pr.copy()
    np.put_along_axis(dlog, x[:, 1:, None], np.take_along_axis(dlog, x[:, 1:, None], -1) - 1, -1)
    dlog /= nll.size
    dlogits = np.zeros_like(logits)
    dlogits[:, :-1] = dlog
    g = {k: np.zeros_like(v) for k, v in p.items()}
    Xf = c["streams"][-1]
    g["Wu"] = Xf.reshape(-1, D).T @ dlogits.reshape(-1, V)
    dX = dlogits @ p["Wu"].T
    for l in reversed(range(L)):
        Xin = c["Xin"][l]
        dXin = dX.copy()                          # residual path
        for r in range(H):
            A, Q, K = c["A"][(l, r)], c["Q"][(l, r)], c["K"][(l, r)]
            Vv, Z = c["Vv"][(l, r)], c["Z"][(l, r)]
            dout = dX
            g[f"Wo{l}{r}"] = Z.reshape(-1, DH).T @ dout.reshape(-1, D)
            dZ = dout @ p[f"Wo{l}{r}"].T
            dA = dZ @ Vv.transpose(0, 2, 1)
            dVv = A.transpose(0, 2, 1) @ dZ
            dS = A * (dA - (dA * A).sum(-1, keepdims=True)) / np.sqrt(DH)
            dQ = dS @ K
            dK = dS.transpose(0, 2, 1) @ Q
            for m, dM in (("q", dQ), ("k", dK), ("v", dVv)):
                g[f"W{m}{l}{r}"] = Xin.reshape(-1, D).T @ dM.reshape(-1, DH)
                dXin += dM @ p[f"W{m}{l}{r}"].T
        dX = dXin
    np.add.at(g["E"], x, dX)
    g["P"][:Tn] = dX.sum(0)
    return loss, g


# ---------------------------------------------------------------- diagnostics
def head_scores(p, rng=None, B=200, half=16):
    """Previous-token and induction scores of every head on repeated random tokens."""
    rng = rng or np.random.default_rng(7)
    x = repeated_random(rng, B, half)
    _, c = forward(p, x)
    out = {}
    Tn = 2 * half
    for (l, r), A in c["A"].items():
        prev = np.mean([A[:, t, t - 1].mean() for t in range(1, Tn)])
        ind = np.mean([A[:, t, t - half + 1].mean() for t in range(half, Tn)])
        out[(l, r)] = (prev, ind)
    return out


def icl_loss(p, rng=None, B=200, half=16, ablate=()):
    rng = rng or np.random.default_rng(7)
    x = repeated_random(rng, B, half)
    logits, _ = forward(p, x, ablate=ablate)
    return xent(logits, x).mean(0)               # (2*half - 1,)


def train(verbose=True):
    rng = np.random.default_rng(SEED)
    p = init_params(rng)
    m = {k: np.zeros_like(v) for k, v in p.items()}
    v2 = {k: np.zeros_like(v) for k, v in p.items()}
    b1, b2, eps = 0.9, 0.98, 1e-8
    log = {"step": [], "loss": [], "snap_step": [], "icl": [], "prev": [], "ind": []}
    snaps = {}
    erng = np.random.default_rng(99)
    xeval = sample_batch(erng, B=256)
    t0 = time.time()
    for step in range(1, STEPS + 1):
        x = sample_batch(rng)
        loss, g = loss_and_grads(p, x)
        lr = LR * min(1.0, step / 100) * (0.55 + 0.45 * np.cos(np.pi * step / STEPS))
        for k in p:
            m[k] = b1 * m[k] + (1 - b1) * g[k]
            v2[k] = b2 * v2[k] + (1 - b2) * g[k] ** 2
            mh = m[k] / (1 - b1 ** step)
            vh = v2[k] / (1 - b2 ** step)
            p[k] -= lr * mh / (np.sqrt(vh) + eps)
        if step % SNAP_EVERY == 0 or step == 1:
            lg, _ = forward(p, xeval)
            log["step"].append(step)
            log["loss"].append(xent(lg, xeval).mean())
            il = icl_loss(p, B=100)
            log["icl"].append(il[16:].mean())
            hs = head_scores(p, B=100)
            log["prev"].append(max(s[0] for s in hs.values()))
            log["ind"].append(max(s[1] for (l, r), s in hs.items() if l == 1))
            log["snap_step"].append(step)
            if verbose and step % 250 == 0:
                print(f"step {step:5d}  loss {log['loss'][-1]:.3f}  icl {log['icl'][-1]:.3f}"
                      f"  prev {log['prev'][-1]:.2f}  ind {log['ind'][-1]:.2f}  ({time.time()-t0:.0f}s)")
        if step in SNAPS:
            snaps[step] = {k: v.copy() for k, v in p.items()}
    return p, log, snaps


def save(p, log, snaps):
    d = {f"p_{k}": v for k, v in p.items()}
    d.update({f"log_{k}": np.array(v) for k, v in log.items()})
    for s, ps in snaps.items():
        d.update({f"s{s}_{k}": v for k, v in ps.items()})
    np.savez_compressed(CACHE, **d)


def load():
    if not CACHE.exists():
        save(*train(verbose=False))
    z = np.load(CACHE)
    p = {k[2:]: z[k] for k in z.files if k.startswith("p_")}
    log = {k[4:]: z[k] for k in z.files if k.startswith("log_")}
    snaps = {}
    for k in z.files:
        if k.startswith("s") and "_" in k and k[1].isdigit():
            s, name = k[1:].split("_", 1)
            snaps.setdefault(int(s), {})[name] = z[k]
    return p, log, snaps


def bigram_entropy():
    """Entropy rate (nats) of the Markov chain: the floor for a bigram-only model."""
    w, vec = np.linalg.eig(TRANS.T)
    pi = np.real(vec[:, np.argmin(abs(w - 1))]); pi /= pi.sum()
    return float(-(pi[:, None] * TRANS * np.log(TRANS)).sum())


if __name__ == "__main__":
    if not CACHE.exists():
        save(*train())
    p, log, snaps = load()
    n_par = sum(v.size for k, v in p.items())
    print("parameters", n_par)
    print("bigram entropy rate", bigram_entropy(), "log V", np.log(V))
    print(head_scores(p))
