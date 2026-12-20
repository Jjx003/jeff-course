"""Chapter 7: what a built-in prior buys, and what it costs (a toy).

Each input is a noisy 1-D signal of length 40 holding two motifs, each either
a "bump" A = (0.5, 1, 0.5) or a "zig-zag" B = (1, -1, 1), at random positions
at least 8 apart and at least 4 from either end. Label: 1 if the LEFT-most motif is a bump, else 0.
Knowing which motifs are present settles AA (1) and BB (0); for AB vs BA you
also need their order, a non-local fact.

  local model : 8 convolution filters of width 5, ReLU, global max-pool,
                linear layer (translation-invariant by construction: it can
                see which motifs occur, not where)
  MLP         : 40-64-64-2 fully connected (no built-in prior at all)

Both trained with Adam on N labelled signals (mean of 3 seeds), tested on 3000.
These are stand-ins for "CNN vs Vision Transformer", not those models.

ch07_bias : (a) the four kinds of signal; (b) test accuracy against N.
"""
import sys, pathlib, os
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
os.environ.setdefault("OMP_NUM_THREADS", "1")
import logging
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
import numpy as np
import lmstyle as lm
import matplotlib.pyplot as plt

lm.setup(accent="AF601A")

L = 40
MA = np.array([0.5, 1, 0.5]); MB = np.array([1, -1, 1.0])
PAIRS = {0: (MA, MA), 1: (MB, MB), 2: (MA, MB), 3: (MB, MA)}
LABEL = np.array([1, 0, 1, 0])


def gen(n, r, noise=0.25):
    kind = r.integers(0, 4, n)
    x = noise * r.normal(size=(n, L))
    for i in range(n):
        while True:
            p = np.sort(r.integers(4, L - 6, 2))   # away from the ends: no edge clues
            if p[1] - p[0] >= 8:
                break
        m1, m2 = PAIRS[kind[i]]
        x[i, p[0]:p[0] + 3] += m1; x[i, p[1]:p[1] + 3] += m2
    return x, LABEL[kind]


def softmax_grad(lo, y):
    lo = lo - lo.max(1, keepdims=True); p = np.exp(lo); p /= p.sum(1, keepdims=True)
    d = p.copy(); d[np.arange(len(y)), y] -= 1
    return d / len(y)


W, F = 5, 8


def conv_init(r):
    return [r.normal(size=(W, F)) * np.sqrt(2 / W), np.zeros(F),
            r.normal(size=(F, 2)) * np.sqrt(2 / F), np.zeros(2)]


def conv_fwd(p, x):
    cols = np.lib.stride_tricks.sliding_window_view(x, W, axis=1)     # n, positions, W
    a = cols @ p[0] + p[1]; h = np.maximum(a, 0)
    idx = h.argmax(1); g = h.max(1)
    return cols, a, h, idx, g, g @ p[2] + p[3]


def conv_grad(p, x, y):
    cols, a, h, idx, g, lo = conv_fwd(p, x)
    d = softmax_grad(lo, y)
    gW2 = g.T @ d; gb2 = d.sum(0); dg = d @ p[2].T
    dh = np.zeros_like(h)
    dh[np.arange(len(x))[:, None], idx, np.arange(F)[None, :]] = dg  # max-pool routes to argmax
    da = dh * (a > 0)
    return [np.einsum("npw,npf->wf", cols, da), da.sum((0, 1)), gW2, gb2]


def mlp_init(r):
    return [r.normal(size=(L, 64)) * np.sqrt(2 / L), np.zeros(64),
            r.normal(size=(64, 64)) * np.sqrt(2 / 64), np.zeros(64),
            r.normal(size=(64, 2)) * np.sqrt(2 / 64), np.zeros(2)]


def mlp_fwd(p, x):
    a1 = x @ p[0] + p[1]; h1 = np.maximum(a1, 0)
    a2 = h1 @ p[2] + p[3]; h2 = np.maximum(a2, 0)
    return a1, h1, a2, h2, h2 @ p[4] + p[5]


def mlp_grad(p, x, y):
    a1, h1, a2, h2, lo = mlp_fwd(p, x)
    d = softmax_grad(lo, y)
    g4 = h2.T @ d; g5 = d.sum(0); d = d @ p[4].T * (a2 > 0)
    g2 = h1.T @ d; g3 = d.sum(0); d = d @ p[2].T * (a1 > 0)
    return [x.T @ d, d.sum(0), g2, g3, g4, g5]


def train(init, gradf, x, y, r, steps=1800, lr=3e-3, wd=1e-4):
    p = init(r)
    m = [np.zeros_like(q) for q in p]; v = [np.zeros_like(q) for q in p]
    for t in range(1, steps + 1):
        idx = r.integers(0, len(y), min(128, len(y)))
        g = [gi + wd * pi for gi, pi in zip(gradf(p, x[idx], y[idx]), p)]
        for k in range(len(p)):
            m[k] = 0.9 * m[k] + 0.1 * g[k]; v[k] = 0.999 * v[k] + 0.001 * g[k] ** 2
            p[k] -= lr * (m[k] / (1 - 0.9 ** t)) / (np.sqrt(v[k] / (1 - 0.999 ** t)) + 1e-8)
    return p


xt, yt = gen(3000, np.random.default_rng(9))
Ns = [10, 30, 100, 300, 1000, 3000, 10000, 30000]
res = {"conv": np.zeros((len(Ns), 3)), "mlp": np.zeros((len(Ns), 3))}
for a, N in enumerate(Ns):
    for s in range(3):
        r = np.random.default_rng(s)
        x, y = gen(N, r)
        p = train(conv_init, conv_grad, x, y, r)
        res["conv"][a, s] = (conv_fwd(p, xt)[-1].argmax(1) == yt).mean()
        p = train(mlp_init, mlp_grad, x, y, r)
        res["mlp"][a, s] = (mlp_fwd(p, xt)[-1].argmax(1) == yt).mean()
for k in res:
    print(k, np.round(res[k].mean(1), 3))

fig = plt.figure(figsize=(lm.WIDTHS["text"], 2.1))
r = np.random.default_rng(4)
names = ["bump, bump", "zig-zag, zig-zag", "bump, zig-zag", "zig-zag, bump"]
pos = [(6, 27), (9, 30), (12, 26), (5, 29)]
for k in range(4):
    ax = fig.add_axes([0.0, 0.69 - k * 0.215, 0.33, 0.17])
    x = 0.12 * r.normal(size=L)
    m1, m2 = PAIRS[k]; p0, p1 = pos[k]
    x[p0:p0 + 3] += m1; x[p1:p1 + 3] += m2
    ax.plot(np.arange(L), x, color="#888888", lw=0.9)
    for pp, mm in [(p0, m1), (p1, m2)]:
        ax.plot(np.arange(pp - 1, pp + 4), x[pp - 1:pp + 4],
                color=lm.ACCENT if mm is MA else lm.BLUE, lw=1.6)
    ax.set_ylim(-1.4, 1.5); ax.set_xlim(-1, L + 13); ax.axis("off")
    ax.text(L + 1.5, 0.05, f"label {LABEL[k]}", fontsize=7.5, va="center",
            color=lm.INK)
fig.text(0.0, 0.94, "(a) is the left-most motif a bump?", fontsize=8.5)
ax = fig.add_axes([0.47, 0.19, 0.52, 0.68])
for k, c in [("conv", lm.BLUE), ("mlp", lm.ACCENT)]:
    mu = res[k].mean(1); se = res[k].std(1) / np.sqrt(3)
    ax.fill_between(Ns, mu - se, mu + se, color=c, alpha=0.18, lw=0)
    ax.plot(Ns, mu, color=c, marker="o", ms=3)
ax.axhline(0.75, color=lm.GRAY, lw=0.7, ls=(0, (3, 2)))
ax.text(30000, 0.762, "best possible without order", fontsize=7, color="#666A70", ha="right", va="bottom")
ax.set_xscale("log"); ax.minorticks_off()
ax.set_xticks(Ns); ax.set_xticklabels(["10", "30", "100", "300", "1k", "3k", "10k", "30k"])
ax.tick_params(labelsize=7)
ax.set_ylim(0.45, 1.02)
ax.set_xlabel("labelled training examples, $N$", fontsize=8)
ax.set_ylabel("test accuracy", fontsize=8)
ax.text(12, 0.86, "local, translation-\ninvariant model", color=lm.BLUE, fontsize=7.5)
ax.text(2500, 0.86, "MLP (no prior)", color=lm.ACCENT, fontsize=7.5, ha="left")
fig.text(0.42, 0.94, "(b) accuracy", fontsize=8.5)
lm.save(fig, __file__, "ch07_bias")
