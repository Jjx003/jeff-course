"""Chapter 7: skip connections smooth the loss landscape.
Two networks of 32 blocks (LayerNorm -> Linear -> ReLU -> Linear, width 32,
He initialisation), identical except for the skip connection around each
block, at their random initial weights. The training loss on the synthetic
spiral problem (300 points) is evaluated on a plane through the initial
weights spanned by two random directions, each weight row scaled to the
length of the corresponding row of the network ("filter normalisation", after
Li et al. 2018). (a), (b): the plane, log-loss shading on a shared scale.
(c) A finely sampled line through the same point along the first direction."""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1"); os.environ.setdefault("OMP_NUM_THREADS", "1")
import sys, pathlib, pickle
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np
import lmstyle as lm
import ch07_common as c

lm.setup(accent="283593")
X, y = c.spirals(600, 3, 0.15, seed=0)
X, y = X[::2], y[::2]
n, depth = 32, 32


def build(skip, rng):
    L = [c.Linear(2, n, rng)]
    for _ in range(depth):
        body = [c.LayerNorm(n), c.Linear(n, n, rng, 2.0), c.ReLU(), c.Linear(n, n, rng, 1.0)]
        L.append(c.Residual(*body) if skip else c.Seq(*body))
    L += [c.LayerNorm(n), c.Linear(n, 3, rng, 1.0)]
    return c.Seq(*L)


def directions(m, seed):
    r = np.random.default_rng(seed)
    out = []
    for l in m.layers():
        for k, p in l.params.items():
            v = r.standard_normal(p.shape)
            if p.ndim == 2:   # filter normalisation: each row as long as the weight row
                v *= np.linalg.norm(p, axis=1, keepdims=True) / np.linalg.norm(v, axis=1, keepdims=True)
            else:             # leave biases and gains alone, as Li et al. do
                v *= 0
            out.append(v)
    return out


def loss_at(m, P, D1, D2, a, b):
    for (l, k, p), d1, d2 in zip(P, D1, D2):
        l.params[k][...] = p + a * d1 + b * d2
    return c.xent(m.forward(X, train=False), y)[0]


cache = pathlib.Path(os.environ.get("LM_CACHE", "/nonexistent")) / "ch07_landscape.pkl"
if cache.exists():
    out = pickle.loads(cache.read_bytes())
else:
    out = {}
    for skip in (False, True):
        m = build(skip, np.random.default_rng(0))
        P = [(l, k, p.copy()) for l in m.layers() for k, p in l.params.items()]
        D1, D2 = directions(m, 7), directions(m, 8)
        a = np.linspace(-1, 1, 41)
        Z = np.array([[loss_at(m, P, D1, D2, ai, bj) for ai in a] for bj in a])
        t = np.linspace(-1, 1, 401)
        line = np.array([loss_at(m, P, D1, D2, ti, 0.0) for ti in t])
        out[skip] = (a, Z, t, line)
    if cache.parent.exists():
        cache.write_bytes(pickle.dumps(out))

fig = lm.plt.figure(figsize=(lm.WIDTHS["wide"], lm.WIDTHS["wide"] * 0.34))
gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.35], wspace=0.42)
lo = min(np.log(out[s][1]).min() for s in out)
hi = max(np.log(out[s][1]).max() for s in out)
levels = np.linspace(lo, hi, 22)
for i, (skip, title) in enumerate(((False, "(a) without skips"), (True, "(b) with skips"))):
    ax = fig.add_subplot(gs[i])
    a, Z, _, _ = out[skip]
    ax.contourf(a, a, np.log(Z), levels=levels, cmap=lm.cmap(), extend="both")
    ax.contour(a, a, np.log(Z), levels=levels[::2], colors="white", linewidths=0.35, alpha=0.7)
    ax.plot(0, 0, "+", color=lm.CORAL, ms=7, mew=1.4)
    ax.set_aspect("equal"); ax.set_xticks([-1, 0, 1]); ax.set_yticks([-1, 0, 1])
    ax.tick_params(labelsize=7)
    ax.set_title(title, loc="left", fontsize=8.5)
    ax.axhline(0, color=lm.GOLD, lw=0.8, ls=(0, (3, 2)))
    def rough(Zl):
        return np.mean(np.abs(np.diff(np.log(Zl), 2)))
    print(title, "loss range", Z.min().round(3), Z.max().round(3),
          "mean |2nd difference| of log-loss on the line", rough(out[skip][3]).round(5))
bx = fig.add_subplot(gs[2])
for skip, col, lab in ((False, lm.GRAY, "without skips"), (True, lm.ACCENT, "with skips")):
    _, _, t, line = out[skip]
    bx.plot(t, line, color=col, lw=1.1)
bx.set_xlabel("distance along the dashed line", fontsize=8)
bx.set_ylabel("training loss", fontsize=8)
bx.tick_params(labelsize=7)
bx.set_title("(c) the same slice, finely sampled", loc="left", fontsize=8.5)
bx.set_xlim(-1, 1)
yl = bx.get_ylim()
bx.axhline(np.log(3), color="#BBBBBB", lw=0.6, ls=(0, (2, 2)), zorder=0)
lm.annotate(bx, "without skips: a bumpy\nplateau near $\\ln 3$", xy=(0.05, 1.16), xytext=(-0.98, 3.25), color=lm.GRAY)
bx.text(0.42, 2.25, "with skips:\nbroad, smooth\nslopes", color=lm.ACCENT, fontsize=7.5)
lm.save(fig, __file__, "ch07_landscape")
