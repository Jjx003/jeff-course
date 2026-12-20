"""Chapter 8: how much do results move when only the random seed changes?
Synthetic digits (font-rendered, not MNIST), MLP 784-256-128-10 (output layer
10x smaller), AdamW peak lr 3e-3, warmup 60 steps + cosine, 8 epochs, B=128.
Config A: no dropout.  Config B: dropout with keep probability 0.9.
Each config is trained with 12 seeds; the seed sets the initial weights, the
minibatch order and the dropout masks.
(a) validation accuracy curves of the 12 seeds of A;
(b) final validation accuracy of every run, with mean +- 2 standard errors."""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1"); os.environ.setdefault("OMP_NUM_THREADS", "1")
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np
import lmstyle as lm
from ch08_common import MLP, standardised_splits, train

lm.setup(accent="283593")
tr, va, te, _ = standardised_splits()
S = [784, 256, 128, 10]
NS = 12
res = {"A": [], "B": []}
curves = []
for s in range(NS):
    for name, pk in [("A", 1.0), ("B", 0.9)]:
        log = train(MLP(S, seed=s, out_scale=0.1, p_keep=pk), tr, va, lr=3e-3, epochs=8, warm=60,
                    seed=s, eval_every=31)
        res[name].append(100 * log["va_acc"][-1])
        if name == "A":
            curves.append((log["ev_step"], 100 * log["va_acc"]))
A, B = np.array(res["A"]), np.array(res["B"])
for n, v in (("A", A), ("B", B)):
    print(f"{n}: " + " ".join(f"{x:.2f}" for x in v))
    print(f"   mean {v.mean():.3f}  std {v.std(ddof=1):.3f}  se {v.std(ddof=1) / np.sqrt(NS):.3f}  range {v.min():.2f}-{v.max():.2f}")
d = B - A
print(f"paired differences B-A: " + " ".join(f"{x:+.2f}" for x in d))
print(f"B wins {np.sum(d > 0)} of {NS}; mean diff {d.mean():.3f}, se of diff {d.std(ddof=1) / np.sqrt(NS):.3f}")

fig, (a1, a2) = lm.figure("wide", aspect=0.36, ncols=2, gridspec_kw=dict(wspace=0.3, width_ratios=[1.25, 1]))
for st, acc in curves:
    a1.plot(st, acc, color=lm.ACCENT, lw=0.8, alpha=0.55)
a1.set_xlabel("step"); a1.set_ylabel("validation accuracy (%)")
a1.set_ylim(80, 96); a1.set_xlim(0, curves[0][0][-1])
a1.set_title("(a) config A, twelve seeds", loc="left")
ins = a1.inset_axes([0.52, 0.12, 0.44, 0.42])
for st, acc in curves:
    ins.plot(st, acc, color=lm.ACCENT, lw=0.8, alpha=0.6)
ins.set_xlim(curves[0][0][-1] * 0.75, curves[0][0][-1]); ins.set_ylim(A.min() - 0.4, A.max() + 0.4)
ins.tick_params(labelsize=6.5)
ins.set_title("last quarter, zoomed", fontsize=7, pad=2)

rng = np.random.default_rng(0)
for i, (n, v, col) in enumerate((("A", A, lm.ACCENT), ("B", B, lm.CORAL))):
    x = i + rng.uniform(-0.12, 0.12, NS)
    a2.plot(x, v, "o", color=col, ms=3.5, alpha=0.8)
    se = v.std(ddof=1) / np.sqrt(NS)
    a2.errorbar(i + (0.32 if i else -0.32), v.mean(), yerr=2 * se, fmt="s", color=col, ms=4, capsize=3, lw=1.2)
for s in range(NS):
    a2.plot([0.0, 1.0], [A[s], B[s]], color=lm.GRAY, lw=0.4, alpha=0.5, zorder=0)
a2.set_xticks([0, 1]); a2.set_xticklabels(["A: no dropout", "B: dropout 0.1"])
a2.set_xlim(-0.7, 1.75)
a2.set_ylabel("final validation accuracy (%)")
a2.set_title("(b) every run, and mean $\\pm$ 2 SE", loc="left")
a2.text(1.4, B.mean(), "mean\n$\\pm2$ SE", fontsize=7, color="#5f646c", va="center", ha="left")
lm.save(fig, __file__, "ch08_seeds")
