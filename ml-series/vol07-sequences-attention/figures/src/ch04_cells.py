"""Chapter 4: shared NumPy code for the recurrent-cell experiments.

Not a figure script itself. Imported by ch04_delay.py and ch04_forgetbias.py.
Run directly, it gradient-checks all three cells (vanilla RNN, LSTM, GRU) and
writes no figure.

Everything is "seed-batched": every array has a leading axis S that indexes
independent networks (different random seeds) trained side by side.

The task is Chapter 3's delayed recall: a bit b = +-1 arrives on input channel
0 at step 1, random +-1 distractors arrive on channel 1 at steps 2..L, and
after step L a logistic read-out of the final hidden state must report b.

Cells (row-vector convention, x @ U):
  rnn : h = tanh(x U + h W + b)
  lstm: [i f g o] = [sig sig tanh sig](x U + h W + b);  c = f*c + i*g;  h = o*tanh(c)
  gru : [z r] = sig(x U_zr + h W_zr + b_zr);  n = tanh(x U_n + (r*h) W_n + b_n)
        h = (1 - z)*h + z*n
"keep_bias" initialises the LSTM forget-gate bias to +keep_bias and the GRU
update-gate bias to -keep_bias, so that both start out keeping a fraction
sigmoid(keep_bias) of their state per step.
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import math  # noqa: E402

import numpy as np  # noqa: E402


def sig(a):
    return 1 / (1 + np.exp(-a))


def make_batch(rng, S, n, L):
    X = np.zeros((S, n, L, 2))
    b = rng.choice([-1.0, 1.0], (S, n))
    X[:, :, 0, 0] = b
    X[:, :, 1:, 1] = rng.choice([-1.0, 1.0], (S, n, L - 1))
    return X, (b > 0).astype(float)


def init(kind, S, H, rng, keep_bias=1.0, D=2):
    def orth():
        return np.stack([np.linalg.qr(rng.normal(size=(H, H)))[0] for _ in range(S)])
    P = {"v": rng.normal(0, 1 / math.sqrt(H), (S, H, 1)), "c": np.zeros((S, 1, 1))}
    if kind == "rnn":
        P.update(U=rng.normal(0, 1, (S, D, H)) / math.sqrt(D), W=orth(),
                 b=np.zeros((S, 1, H)))
    elif kind == "lstm":
        P.update(U=rng.normal(0, 1, (S, D, 4 * H)) / math.sqrt(D),
                 W=np.concatenate([orth() for _ in range(4)], 2),
                 b=np.zeros((S, 1, 4 * H)))
        P["b"][:, :, H:2 * H] = keep_bias
    elif kind == "gru":
        P.update(U=rng.normal(0, 1, (S, D, 3 * H)) / math.sqrt(D),
                 W=np.concatenate([orth() for _ in range(2)], 2), Wn=orth(),
                 b=np.zeros((S, 1, 3 * H)))
        P["b"][:, :, :H] = -keep_bias
    return P


def forward(kind, P, X):
    S, n, L, _ = X.shape
    H = P["v"].shape[1]
    h = np.zeros((S, n, H))
    c = np.zeros((S, n, H))
    cache = []
    for t in range(L):
        x = X[:, :, t]
        if kind == "rnn":
            hn = np.tanh(x @ P["U"] + h @ P["W"] + P["b"])
            cache.append((x, h, hn))
            h = hn
        elif kind == "lstm":
            a = x @ P["U"] + h @ P["W"] + P["b"]
            i, f, o = sig(a[..., :H]), sig(a[..., H:2 * H]), sig(a[..., 3 * H:])
            g = np.tanh(a[..., 2 * H:3 * H])
            cn = f * c + i * g
            tc = np.tanh(cn)
            cache.append((x, h, c, i, f, g, o, cn, tc))
            h, c = o * tc, cn
        else:
            a = x @ P["U"][..., :2 * H] + h @ P["W"] + P["b"][..., :2 * H]
            z, r = sig(a[..., :H]), sig(a[..., H:])
            nn_ = np.tanh(x @ P["U"][..., 2 * H:] + (r * h) @ P["Wn"] + P["b"][..., 2 * H:])
            cache.append((x, h, z, r, nn_))
            h = (1 - z) * h + z * nn_
    p = sig(h @ P["v"] + P["c"])[..., 0]
    return p, h, cache


def backward(kind, P, cache, h, dlogit):
    """dlogit: (S, n) gradient w.r.t. the output logit. Returns (grads, dx0)
    where dx0[t] (shape S, n) is the gradient w.r.t. input channel 0 at step t."""
    H = P["v"].shape[1]
    T = lambda A: np.swapaxes(A, 1, 2)  # noqa: E731
    dz = dlogit[..., None]
    G = {k: np.zeros_like(v) for k, v in P.items()}
    G["v"] = T(h) @ dz
    G["c"] = dz.sum(1, keepdims=True)
    dh = dz @ T(P["v"])
    dc = np.zeros_like(dh)
    dx0 = []
    for t in reversed(range(len(cache))):
        if kind == "rnn":
            x, hp, hn = cache[t]
            da = dh * (1 - hn ** 2)
            G["U"] += T(x) @ da; G["W"] += T(hp) @ da; G["b"] += da.sum(1, keepdims=True)
            dx0.append((da @ T(P["U"]))[..., 0])
            dh = da @ T(P["W"])
        elif kind == "lstm":
            x, hp, cp, i, f, g, o, cn, tc = cache[t]
            do = dh * tc
            dc = dc + dh * o * (1 - tc ** 2)
            da = np.concatenate([dc * g * i * (1 - i), dc * cp * f * (1 - f),
                                 dc * i * (1 - g ** 2), do * o * (1 - o)], 2)
            G["U"] += T(x) @ da; G["W"] += T(hp) @ da; G["b"] += da.sum(1, keepdims=True)
            dx0.append((da @ T(P["U"]))[..., 0])
            dh = da @ T(P["W"])
            dc = dc * f
        else:
            x, hp, z, r, nn_ = cache[t]
            dzg = dh * (nn_ - hp)
            dhp = dh * (1 - z)
            dan = dh * z * (1 - nn_ ** 2)
            G["U"][..., 2 * H:] += T(x) @ dan
            G["Wn"] += T(r * hp) @ dan
            G["b"][..., 2 * H:] += dan.sum(1, keepdims=True)
            drh = dan @ T(P["Wn"])
            dhp += drh * r
            da = np.concatenate([dzg * z * (1 - z), drh * hp * r * (1 - r)], 2)
            G["U"][..., :2 * H] += T(x) @ da
            G["W"] += T(hp) @ da
            G["b"][..., :2 * H] += da.sum(1, keepdims=True)
            dx0.append((dan @ T(P["U"][..., 2 * H:]) + da @ T(P["U"][..., :2 * H]))[..., 0])
            dh = dhp + da @ T(P["W"])
    return G, np.array(dx0[::-1])


def train(kind, L, S=3, H=32, steps=1200, bs=64, lr=3e-3, keep_bias=1.0, seed=0, clip=1.0):
    """Adam + gradient-norm clipping (per network). Returns params, test accuracy
    per network (S,), and the training loss curve (steps, S)."""
    rng = np.random.default_rng(seed)
    P = init(kind, S, H, rng, keep_bias)
    M = {k: np.zeros_like(v) for k, v in P.items()}
    V = {k: np.zeros_like(v) for k, v in P.items()}
    losses = np.zeros((steps, S))
    for it in range(1, steps + 1):
        X, y = make_batch(rng, S, bs, L)
        p, h, cache = forward(kind, P, X)
        losses[it - 1] = -np.mean(y * np.log(p + 1e-12) + (1 - y) * np.log(1 - p + 1e-12), 1)
        G, _ = backward(kind, P, cache, h, (p - y) / bs)
        gn = np.sqrt(sum((g ** 2).sum(axis=(1, 2)) for g in G.values()))
        scale = np.minimum(1.0, clip / gn)[:, None, None]
        for k in P:
            g = G[k] * scale
            M[k] = 0.9 * M[k] + 0.1 * g
            V[k] = 0.999 * V[k] + 0.001 * g ** 2
            P[k] -= lr * M[k] / (1 - 0.9 ** it) / (np.sqrt(V[k] / (1 - 0.999 ** it)) + 1e-8)
    Xt, yt = make_batch(np.random.default_rng(10_000 + seed), S, 2000, L)
    p, _, _ = forward(kind, P, Xt)
    acc = np.mean((p > 0.5) == (yt > 0.5), 1)
    return P, acc, losses


def gradcheck(kind):
    rng = np.random.default_rng(1)
    P = init(kind, 2, 5, rng)
    for k in P:
        P[k] = P[k] + rng.normal(0, 0.3, P[k].shape)
    X, y = make_batch(rng, 2, 7, 6)

    def loss(P):
        p, _, _ = forward(kind, P, X)
        return -np.sum(y * np.log(p) + (1 - y) * np.log(1 - p))
    p, h, cache = forward(kind, P, X)
    G, _ = backward(kind, P, cache, h, p - y)
    worst = 0.0
    for k in P:
        for _ in range(6):
            idx = tuple(rng.integers(0, s) for s in P[k].shape)
            e = 1e-6
            P[k][idx] += e; lp = loss(P)
            P[k][idx] -= 2 * e; lq = loss(P)
            P[k][idx] += e
            num = (lp - lq) / (2 * e)
            worst = max(worst, abs(num - G[k][idx]) / (abs(num) + abs(G[k][idx]) + 1e-9))
    return worst


if __name__ == "__main__":
    for kind in ["rnn", "lstm", "gru"]:
        print(f"{kind:4s}: worst relative gradient error {gradcheck(kind):.1e}")
