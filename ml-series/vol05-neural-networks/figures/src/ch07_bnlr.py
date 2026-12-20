"""Chapter 7: batch normalisation widens the range of usable learning rates.
A ReLU MLP with 20 hidden layers of width 48 (He initialisation) on a
synthetic three-arm spiral problem (600 points), minibatch SGD (batch 64,
no momentum) for 800 steps, with and without batch normalisation after each
hidden linear layer. (a) Final training loss (whole training set, BN in
inference mode) against learning rate; runs that blow up are marked at the
top. (b) Loss curves at eta = 0.3."""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1"); os.environ.setdefault("OMP_NUM_THREADS", "1")
import sys, pathlib, warnings
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np
import lmstyle as lm
import ch07_common as c

warnings.filterwarnings("ignore")
lm.setup(accent="283593")
X, y = c.spirals(600, 3, 0.15, seed=0)
STEPS, EVERY = 800, 20


def run(norm, lr, seed=0):
    rng = np.random.default_rng(seed)
    m = c.mlp(2, 3, 48, 20, rng, norm=norm)
    curve = []
    for t in range(STEPS + 1):
        if t % EVERY == 0:
            curve.append(c.xent(m.forward(X, train=False), y)[0])
            if not np.isfinite(curve[-1]) or curve[-1] > 20:
                return np.array(curve + [np.nan] * (STEPS // EVERY + 1 - len(curve)))
        if t == STEPS:
            break
        idx = rng.choice(len(X), 64, replace=False)
        loss, dZ, _ = c.xent(m.forward(X[idx]), y[idx])
        if not np.isfinite(loss) or loss > 20:
            return np.array(curve + [np.nan] * (STEPS // EVERY + 1 - len(curve)))
        m.backward(dZ)
        c.sgd_step(m, lr)
    return np.array(curve)


lrs = [0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0]
import os, pickle
cache = pathlib.Path(os.environ.get("LM_CACHE", "/nonexistent")) / "ch07_bnlr.pkl"
if cache.exists():
    res = pickle.loads(cache.read_bytes())
else:
    res = {k: {lr: run(k, lr) for lr in lrs} for k in (None, "bn")}
    if cache.parent.exists():
        cache.write_bytes(pickle.dumps(res))
for k in res:
    print(k, [(lr, round(float(res[k][lr][-1]), 4)) for lr in lrs])

fig, (ax, bx) = lm.figure("wide", aspect=0.36, ncols=2,
                          gridspec_kw=dict(width_ratios=[1, 1.25]))
cols = {None: lm.GRAY, "bn": lm.ACCENT}
names = {None: "plain", "bn": "with batch norm"}
TOP = 2.2
for k in (None, "bn"):
    fin = np.array([res[k][lr][-1] for lr in lrs])
    ok = np.isfinite(fin)
    ax.plot(np.array(lrs)[ok], fin[ok], "-o", color=cols[k], ms=4, lw=1.6)
    ax.plot(np.array(lrs)[~ok], [TOP] * (~ok).sum(), "x", color=cols[k], ms=6, mew=1.6)
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_ylim(1.5e-4, 3.2)
ax.axhline(np.log(3), color="#BBBBBB", lw=0.6, ls=(0, (2, 2)), zorder=0)
ax.text(0.0032, 0.68, r"$\ln 3$: guessing", fontsize=7, color=lm.GRAY)
ax.text(0.75, TOP, "blew up", fontsize=7, color=lm.GRAY, ha="right", va="center")
ax.set_xlabel(r"learning rate $\eta$"); ax.set_ylabel("training loss after 800 steps")
ax.set_title("(a) which learning rates work?", loc="left")
ax.text(0.0125, 0.0011, "plain", color=lm.GRAY, fontsize=8, ha="right")
ax.text(0.33, 0.025, "batch\nnorm", color=lm.ACCENT, fontsize=8)

t = np.arange(0, STEPS + 1, EVERY)
for k in (None, "bn"):
    bx.plot(t, res[k][0.3], color=cols[k], lw=1.8)
bx.set_yscale("log"); bx.set_ylim(3e-3, 3)
bx.axhline(np.log(3), color="#BBBBBB", lw=0.6, ls=(0, (2, 2)), zorder=0)
bx.set_xlabel("SGD step"); bx.set_ylabel("training loss")
bx.set_title(r"(b) training at $\eta = 0.3$", loc="left")
bx.text(805, 1.1, r"plain, $\eta=0.3$:" + "\nstuck at guessing", color=lm.GRAY, fontsize=7.5, va="center")
bx.text(805, res["bn"][0.3][-1], r"BN, $\eta=0.3$", color=lm.ACCENT, fontsize=7.5, va="center")
bx.set_xlim(0, 1080)
bx.set_xticks([0, 200, 400, 600, 800])
fig.tight_layout(w_pad=2.0)
lm.save(fig, __file__, "ch07_bnlr")
