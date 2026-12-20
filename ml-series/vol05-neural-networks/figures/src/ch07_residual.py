"""Chapter 7: residual connections make depth trainable.
Blocks LayerNorm -> Linear -> ReLU -> Linear (width 32, He initialisation),
stacked with or without a skip connection around each block, on the
synthetic three-arm spiral problem (600 points). (a) Training loss after 600
steps of minibatch SGD (batch 64), at the best of three learning rates
(0.01, 0.03, 0.1), against the number of blocks. (b) At initialisation, the
size of the gradient for the first weight matrix of each block, in a stack of
48 blocks (one batch of 256 points)."""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1"); os.environ.setdefault("OMP_NUM_THREADS", "1")
import sys, pathlib, pickle, warnings
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np
import lmstyle as lm
import ch07_common as c

warnings.filterwarnings("ignore")
lm.setup(accent="283593")
X, y = c.spirals(600, 3, 0.15, seed=0)
n = 32


def build(skip, depth, rng):
    L = [c.Linear(2, n, rng)]
    for _ in range(depth):
        body = [c.LayerNorm(n), c.Linear(n, n, rng, 2.0), c.ReLU(), c.Linear(n, n, rng, 1.0)]
        L.append(c.Residual(*body) if skip else c.Seq(*body))
    L += [c.LayerNorm(n), c.Linear(n, 3, rng, 1.0)]
    return c.Seq(*L)


def run(skip, depth, lr, steps=600, seed=0):
    rng = np.random.default_rng(seed)
    m = build(skip, depth, rng)
    for _ in range(steps):
        idx = rng.choice(len(X), 64, replace=False)
        loss, dZ, _ = c.xent(m.forward(X[idx]), y[idx])
        if not np.isfinite(loss) or loss > 30:
            return np.nan
        m.backward(dZ)
        c.sgd_step(m, lr)
    return c.xent(m.forward(X, train=False), y)[0]


depths = [2, 4, 8, 16, 32, 48]
cache = pathlib.Path(os.environ.get("LM_CACHE", "/nonexistent")) / "ch07_residual.pkl"
if cache.exists():
    res = pickle.loads(cache.read_bytes())
else:
    res = {s: [[run(s, d, lr) for lr in (0.01, 0.03, 0.1)] for d in depths] for s in (False, True)}
    if cache.parent.exists():
        cache.write_bytes(pickle.dumps(res))
for s in res:
    print("skip" if s else "plain", [np.round(r, 4).tolist() for r in res[s]])

fig, (ax, bx) = lm.figure("wide", aspect=0.36, ncols=2)
cols = {False: lm.GRAY, True: lm.ACCENT}
for s in (False, True):
    best = np.nanmin(np.array(res[s], float), axis=1)
    ax.plot(depths, best, "-o", color=cols[s], ms=4, lw=1.6)
ax.set_yscale("log"); ax.set_xscale("log", base=2)
ax.set_xticks(depths); ax.set_xticklabels([str(d) for d in depths])
ax.axhline(np.log(3), color="#BBBBBB", lw=0.6, ls=(0, (2, 2)), zorder=0)
ax.text(2.1, 0.5, r"$\ln 3$: guessing", fontsize=7, color=lm.GRAY)
ax.set_ylim(4e-4, 2)
ax.set_xlabel("number of blocks"); ax.set_ylabel("training loss after 600 steps")
ax.set_title("(a) deeper is harder, unless you skip", loc="left")
ax.text(19, 0.12, "without\nskips", color=lm.GRAY, fontsize=8)
ax.text(2.6, 5.6e-4, "with skips", color=lm.ACCENT, fontsize=8)

for s in (False, True):
    rng = np.random.default_rng(0)
    m = build(s, 48, rng)
    loss, dZ, _ = c.xent(m.forward(X[:256]), y[:256])
    m.backward(dZ)
    g = [np.linalg.norm(b.ls[1].grads["W"]) for b in m.ls[1:49]]
    bx.plot(np.arange(1, 49), g, "-", color=cols[s], lw=1.5, marker="o", ms=2.2)
    print("skip" if s else "plain", "grad min/max", min(g), max(g))
bx.set_yscale("log")
bx.set_xlabel("block (1 = nearest the input)")
bx.set_ylabel(r"gradient size $\|\partial\mathcal{L}/\partial\mathbf{W}\|$")
bx.set_title("(b) gradients at initialisation, 48 blocks", loc="left")
bx.text(8, 4.5, "without skips: erratic", color=lm.GRAY, fontsize=8)
bx.text(20, 0.16, "with skips: smooth", color=lm.ACCENT, fontsize=8)
bx.set_xlim(0, 49); bx.set_ylim(0.1, 20)
fig.tight_layout(w_pad=2.0)
lm.save(fig, __file__, "ch07_residual")
