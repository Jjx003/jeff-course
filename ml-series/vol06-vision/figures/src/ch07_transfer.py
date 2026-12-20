"""Chapter 7: transfer learning in a toy world of parts.

Each input is 6 slots x 8 numbers. A class is a set of 3 of 10 random "part"
vectors, placed in random slots, plus Gaussian noise. A two-hidden-layer ReLU
network (48-128-64) is pretrained on a SOURCE task with 20 classes. A TARGET
task uses 5 new 3-part sets (same parts, new combinations). For each number N
of labelled target examples we compare
  scratch   : the same network trained on the target data only,
  probe     : pretrained layers frozen, a new linear softmax head trained,
  fine-tune : start from the probe, then train every layer with a small rate.
All training is mini-batch Adam with manual backprop (NumPy).

ch07_transfer : test accuracy on the target task against N (mean of 4 seeds).
"""
import sys, pathlib, itertools, os
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
os.environ.setdefault("OMP_NUM_THREADS", "1")
import logging
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
import numpy as np
import lmstyle as lm
import matplotlib.pyplot as plt

lm.setup(accent="AF601A")

rng = np.random.default_rng(0)
K, S, E, NOISE = 12, 6, 8, 0.3
parts = rng.normal(size=(K, E))
parts /= np.linalg.norm(parts, axis=1, keepdims=True)
old = list(itertools.combinations(range(10), 3))
rng.shuffle(old)
src_sets = old[:20]                       # source task: parts 0-9 only
tgt_sets = old[20:23] + [(1, 4, 10), (3, 7, 11)]   # target: two sets use new parts
DX = S * E


def gen(n, r, sets):
    y = r.integers(0, len(sets), n)
    x = NOISE * r.normal(size=(n, S, E))
    slots = np.argsort(r.random((n, S)), 1)[:, :3]
    ks = np.array(sets)[y]
    amp = r.uniform(0.8, 1.2, (n, 3, 1))
    np.add.at(x, (np.arange(n)[:, None], slots), parts[ks] * amp)
    return x.reshape(n, -1), y


def init(sizes, r):
    return [[r.normal(size=(a, b)) * np.sqrt(2 / a), np.zeros(b)]
            for a, b in zip(sizes[:-1], sizes[1:])]


def forward(P, x):
    hs = [x]
    for i, (W, b) in enumerate(P):
        a = hs[-1] @ W + b
        hs.append(np.maximum(a, 0) if i < len(P) - 1 else a)
    return hs


def grads(P, x, y):
    hs = forward(P, x)
    lo = hs[-1] - hs[-1].max(1, keepdims=True)
    p = np.exp(lo); p /= p.sum(1, keepdims=True)
    n = len(y)
    d = p; d[np.arange(n), y] -= 1; d /= n
    G = [None] * len(P)
    for i in reversed(range(len(P))):
        W, b = P[i]
        G[i] = [hs[i].T @ d, d.sum(0)]
        if i > 0:
            d = (d @ W.T) * (hs[i] > 0)
    return G


def train(P, x, y, steps, lr, r, trainable=None, wd=1e-3, bs=128):
    trainable = range(len(P)) if trainable is None else trainable
    m = [[np.zeros_like(a) for a in layer] for layer in P]
    v = [[np.zeros_like(a) for a in layer] for layer in P]
    for t in range(1, steps + 1):
        idx = r.integers(0, len(y), min(bs, len(y)))
        G = grads(P, x[idx], y[idx])
        for i in trainable:
            for j in range(2):
                g = G[i][j] + (wd * P[i][j] if j == 0 else 0)
                m[i][j] = 0.9 * m[i][j] + 0.1 * g
                v[i][j] = 0.999 * v[i][j] + 0.001 * g * g
                P[i][j] -= lr * (m[i][j] / (1 - 0.9 ** t)) / (np.sqrt(v[i][j] / (1 - 0.999 ** t)) + 1e-8)
    return P


def acc(P, x, y):
    return (np.argmax(forward(P, x)[-1], 1) == y).mean()


H = [DX, 128, 64]
xs, ys = gen(20000, rng, src_sets)
P = train(init(H + [20], rng), xs, ys, 6000, 2e-3, rng)
xq, yq = gen(4000, rng, src_sets)
print("source-task accuracy", acc(P, xq, yq))
xt, yt = gen(4000, rng, tgt_sets)

Ns = [10, 20, 50, 100, 200, 500, 1000, 2000, 5000]
res = {k: np.zeros((len(Ns), 4)) for k in ["scratch", "probe", "ft"]}
for a, N in enumerate(Ns):
    for s in range(4):
        r = np.random.default_rng(100 + s)
        x, y = gen(N, r, tgt_sets)
        Q = train(init(H + [5], r), x, y, 800, 2e-3, r)
        res["scratch"][a, s] = acc(Q, xt, yt)
        Q = [[W.copy(), b.copy()] for W, b in P[:-1]] + init([64, 5], r)
        Q = train(Q, x, y, 800, 5e-3, r, trainable=[2])
        res["probe"][a, s] = acc(Q, xt, yt)
        Q = train(Q, x, y, 800, 3e-4, r)
        res["ft"][a, s] = acc(Q, xt, yt)
for k in res:
    print(k, np.round(res[k].mean(1), 3))

fig, ax = lm.figure("text", aspect=0.56)
cols = {"scratch": lm.GRAY, "probe": lm.BLUE, "ft": lm.ACCENT}
for k, c in cols.items():
    mu = res[k].mean(1); se = res[k].std(1) / np.sqrt(res[k].shape[1])
    ax.fill_between(Ns, mu - se, mu + se, color=c, alpha=0.18, lw=0)
    ax.plot(Ns, mu, color=c, marker="o", ms=3)
ax.axhline(0.2, color=lm.GRAY, lw=0.7, ls=(0, (3, 2)))
ax.text(11, 0.215, "chance (5 classes)", fontsize=7.5, color=lm.GRAY)
ax.set_xscale("log")
ax.set_xticks(Ns); ax.set_xticklabels([str(n) for n in Ns])
ax.minorticks_off()
ax.set_ylim(0.15, 0.95)
ax.set_xlabel("labelled examples of the new task, $N$")
ax.set_ylabel("test accuracy, new task")
mu = {k: res[k].mean(1) for k in res}
ax.text(11, 0.80, "linear probe\n(frozen features)", color=lm.BLUE,
        fontsize=8, va="bottom")
ax.text(Ns[5] * 0.95, mu["ft"][5] + 0.05, "fine-tune all layers", color=lm.ACCENT, fontsize=8,
        ha="right")
ax.text(Ns[3] * 1.15, mu["scratch"][3] - 0.05, "train from scratch", color="#666A70", fontsize=8,
        va="top")
lm.save(fig, __file__, "ch07_transfer")
