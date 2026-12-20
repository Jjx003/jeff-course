"""Chapter 5: does it train? A 20-hidden-layer MLP (width 32) on the
synthetic disk-versus-ring problem (400 points), full-batch gradient descent
with learning rate 0.05 for 1,000 steps, logistic loss. Four activation/init
pairings, 3 random seeds each (thin lines), median in bold.
A fifth run, ReLU with W ~ N(0, 0.5^2), has loss ~2.6e4 at step 1, ~1e51 at
step 2 and NaN at step 3."""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1"); os.environ.setdefault("OMP_NUM_THREADS", "1")
import sys, pathlib, warnings
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import lmstyle as lm

warnings.filterwarnings("ignore")
lm.setup(accent="283593")

def disk_ring(N=400, seed=0):
    """Synthetic: class 0 uniform in radius on a disk, class 1 on a ring around it."""
    rng = np.random.default_rng(seed); n = N // 2
    r = np.r_[rng.uniform(0, 0.5, n), rng.uniform(0.8, 1.2, n)]
    t = rng.uniform(0, 2 * np.pi, N)
    return np.c_[r * np.cos(t), r * np.sin(t)], np.r_[np.zeros(n), np.ones(n)]

sig = lambda a: 1 / (1 + np.exp(-a))
ACT = {"sigmoid": (sig, lambda a, h: h * (1 - h)),
       "tanh": (np.tanh, lambda a, h: 1 - h ** 2),
       "relu": (lambda a: np.maximum(a, 0), lambda a, h: (a > 0) * 1.0)}

def train(act, std_fn, depth=20, width=32, steps=1000, lr=0.05, seed=0):
    X, y = disk_ring(); f, df = ACT[act]
    rng = np.random.default_rng(seed)
    sizes = [2] + [width] * depth + [1]
    Ws = [rng.standard_normal((sizes[i + 1], sizes[i])) * std_fn(sizes[i], sizes[i + 1]) for i in range(depth + 1)]
    bs = [np.zeros(s) for s in sizes[1:]]
    losses = []
    for _ in range(steps):
        hs, As = [X], []
        for l in range(depth + 1):
            a = hs[-1] @ Ws[l].T + bs[l]; As.append(a)
            hs.append(f(a) if l < depth else a)
        z = As[-1][:, 0]
        L = np.mean(np.logaddexp(0, z) - y * z)
        losses.append(L)
        if not np.isfinite(L): break
        d = ((sig(z) - y) / len(y))[:, None]
        for l in range(depth, -1, -1):
            gW, gb = d.T @ hs[l], d.sum(0)
            if l > 0: d = (d @ Ws[l]) * df(As[l - 1], hs[l])
            Ws[l] -= lr * gW; bs[l] -= lr * gb
    return np.array(losses)

glorot = lambda i, o: np.sqrt(2 / (i + o))
he = lambda i, o: np.sqrt(2 / i)
runs = [("sigmoid + Glorot", "sigmoid", glorot, lm.GOLD),
        ("tanh + Glorot", "tanh", glorot, lm.GREEN),
        ("ReLU + Glorot", "relu", glorot, lm.CORAL),
        ("ReLU + He", "relu", he, lm.ACCENT)]
fig, ax = lm.figure("text", aspect=0.58)
steps = np.arange(1, 1001)
for name, act, fn, col in runs:
    cache = pathlib.Path(os.environ.get("LM_CACHE", "/nonexistent")) / (name.replace(" ", "") + "_dr.npy")
    if cache.exists(): Ls = np.load(cache)
    else:
        Ls = np.array([train(act, fn, seed=s) for s in range(3)])
        if cache.parent.exists(): np.save(cache, Ls)
    for L in Ls: ax.plot(steps, L, color=col, lw=0.6, alpha=0.5)
    med = np.median(Ls, axis=0)
    ax.plot(steps, med, color=col, lw=1.9)
    print(name, [np.round(L[[0, 50, 100, 300, 700, 999]], 4) for L in Ls])
big = train("relu", lambda i, o: 0.5)
print("big init:", big[:3])
ax.set_xscale("log"); ax.set_xlim(1, 1000); ax.set_ylim(0, 0.78)
ax.set_xticks([1, 10, 100, 1000]); ax.set_xticklabels(["1", "10", "100", "1000"])
ax.axhline(np.log(2), color="#BBBBBB", lw=0.6, ls=(0, (2, 2)), zorder=0)
ax.text(1.2, 0.715, r"$\ln 2\approx0.69$: no better than a coin flip", fontsize=7.5, color=lm.GRAY)
ax.set_xlabel("gradient-descent step (log scale)"); ax.set_ylabel("training loss")
ax.text(980, 0.715, "sigmoid + Glorot:\nnever moves", color=lm.WARN, fontsize=8, ha="right", va="bottom")
lm.annotate(ax, "tanh + Glorot:\nerratic, then trains", xy=(62, 0.52), xytext=(1.25, 0.05), color="#2A7A43")
ax.text(590, 0.2, "ReLU +\nGlorot:\nlong\nplateau", color=lm.CORAL, fontsize=8)
ax.text(3.2, 0.25, "ReLU + He:\ntrains at once", color=lm.ACCENT, fontsize=8)
lm.save(fig, __file__, "ch05_training")
