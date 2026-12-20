"""Chapter 6, opening figure: one network, three optimisers.
A 6-hidden-layer ReLU MLP (width 64, He init) on the synthetic three-arm
spirals (1,500 points), minibatches of 64, softmax cross-entropy.
(a) full-batch training loss at each optimiser's best learning rate from
    the grid in (b), median of 3 seeds;
(b) steps needed to bring the training loss below 0.1, against the learning
    rate (median of 3 seeds; runs that never get there within 1,500 steps,
    or blow up, are drawn at the top as crosses)."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np
import lmstyle as lm
from ch06_common import train

lm.setup(accent="283593")
S = (2,) + (64,) * 6 + (3,)
SEEDS, MAXSTEPS, TARGET = (0, 1, 2), 1500, 0.1
COL = {"sgd": lm.GRAY, "momentum": lm.CORAL, "adam": lm.ACCENT}
NAME = {"sgd": "SGD", "momentum": "SGD + momentum ($\\beta=0.9$)", "adam": "Adam"}
GRID = {"sgd": np.geomspace(0.01, 1.0, 5),
        "momentum": np.geomspace(0.001, 0.1, 5),
        "adam": np.geomspace(1e-4, 1e-1, 7)}


def steps_to(ks, L):
    i = np.where(L < TARGET)[0]
    return ks[i[0]] if len(i) else np.nan


res = {}
for kind, lrs in GRID.items():
    med = []
    for lr in lrs:
        r = [steps_to(*train(kind, lr, sizes=S, steps=MAXSTEPS, seed=s,
                             record_every=10, stop_below=TARGET)[:2]) for s in SEEDS]
        r = np.array(r, float)
        med.append(np.median(r) if np.sum(np.isfinite(r)) >= 2 else np.nan)
    res[kind] = np.array(med)
    print(kind, np.round(res[kind]))

fig, (a1, a2) = lm.figure("wide", aspect=0.36, ncols=2,
                          gridspec_kw=dict(width_ratios=[1, 1.15], wspace=0.32))
# (a) loss curves at the best learning rate of each method
for kind in GRID:
    best = GRID[kind][np.nanargmin(res[kind])]
    curves = [train(kind, best, sizes=S, steps=MAXSTEPS, seed=s, record_every=10)[:2] for s in SEEDS]
    ks = curves[0][0]
    L = np.median(np.vstack([c[1] for c in curves]), axis=0)
    a1.semilogy(ks, L, color=COL[kind], lw=1.6)
    print("best", kind, best)
a1.set_xlim(0, 800); a1.set_ylim(1e-3, 2)
lm.annotate(a1, f"Adam\n$\\eta={GRID['adam'][np.nanargmin(res['adam'])]:.2g}$", xy=(212, 1.2e-2),
            xytext=(15, 1.9e-3), color=lm.ACCENT)
lm.annotate(a1, f"momentum, $\\eta={GRID['momentum'][np.nanargmin(res['momentum'])]:.2g}$",
            xy=(226, 0.17), xytext=(430, 0.4), color=lm.CORAL)
a1.text(560, 1.6e-3, f"SGD, $\\eta={GRID['sgd'][np.nanargmin(res['sgd'])]:.2g}$", color="#6f747c", fontsize=8.5)
a1.set_xlabel("training step"); a1.set_ylabel("training loss")
a1.set_title("(a) each at its best learning rate", loc="left")

# (b) steps-to-target against learning rate
for kind, lrs in GRID.items():
    y = res[kind]
    ok = np.isfinite(y)
    a2.loglog(lrs[ok], y[ok], "o-", color=COL[kind], ms=3.5, lw=1.5)
    jit = {"sgd": 1.0, "momentum": 0.9, "adam": 1.11}[kind]   # keep coincident crosses visible
    a2.plot(lrs[~ok] * jit, np.full((~ok).sum(), 1500), "x", color=COL[kind], ms=5, mew=1.3, clip_on=False)
a2.set_ylim(80, 1500)
a2.set_yticks([100, 200, 500, 1000]); a2.set_yticklabels(["100", "200", "500", "1000"])
a2.minorticks_off()
a2.set_xlabel("learning rate $\\eta$")
a2.set_ylabel("steps to loss $<0.1$")
a2.set_title("(b) how fast, and how forgiving", loc="left")
a2.text(0.33, 520, "SGD", color=lm.GRAY, fontsize=8)
a2.text(0.0021, 1050, "momentum", color=lm.CORAL, fontsize=8, ha="right")
a2.text(1.1e-4, 330, "Adam", color=lm.ACCENT, fontsize=8)
a2.annotate("", xy=(0.026, 290), xytext=(0.27, 290),
            arrowprops=dict(arrowstyle="-|>", color=lm.CORAL, lw=0.8))
a2.text(0.085, 305, "$\\div 10$", color=lm.CORAL, fontsize=7.5, ha="center", va="bottom")
a2.text(0.012, 88, "$\\times$ (top): diverged or too slow", fontsize=7, color="#555555")
lm.save(fig, __file__, "ch06_race")
