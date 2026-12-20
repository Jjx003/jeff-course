"""Chapter 8: check the loss before the first step.
Synthetic digits (font-rendered, not MNIST), MLP 784-256-128-10, He init.
(a) per-example cross-entropy of the untrained network on 8,000 training
    images, with the output layer at the He scale and 10x smaller.
(b) the first 300 steps of training (AdamW, lr 3e-3, 50-step warmup, then
    constant), raw batch loss (faint) and its EMA, for both inits."""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1"); os.environ.setdefault("OMP_NUM_THREADS", "1")
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np
import lmstyle as lm
from ch08_common import MLP, standardised_splits, log_softmax, train, ema

lm.setup(accent="283593")
tr, va, te, _ = standardised_splits()
SIZES = [784, 256, 128, 10]
res = {}
for scale, col in [(1.0, lm.CORAL), (0.1, lm.ACCENT)]:
    net = MLP(SIZES, seed=0, out_scale=scale)
    Z = net.forward(tr[0])
    per = -log_softmax(Z)[np.arange(len(tr[1])), tr[1]]
    print(f"out_scale={scale}: logit std {Z.std():.3f}, mean initial loss {per.mean():.3f}, "
          f"median {np.median(per):.3f}, max {per.max():.2f}")
    log = train(MLP(SIZES, seed=0, out_scale=scale), tr, va, lr=3e-3, epochs=5, warm=50,
                schedule="const", max_steps=300, eval_every=1000)
    res[scale] = (per, log, col)
    L = ema(log["loss"], 0.95)
    print(f"   EMA loss at steps 50/100/300: {L[49]:.3f} {L[99]:.3f} {L[-1]:.3f}")

fig, (a1, a2) = lm.figure("wide", aspect=0.34, ncols=2, gridspec_kw=dict(wspace=0.28))
bins = np.linspace(0, 12, 61)
for scale in (1.0, 0.1):
    per, log, col = res[scale]
    a1.hist(per, bins=bins, color=col, alpha=0.55 if scale == 1.0 else 0.8, lw=0)
a1.axvline(np.log(10), color=lm.INK, lw=0.8, ls="--")
a1.text(np.log(10) + 0.9, 0.97, "$\\ln 10 = 2.30$", transform=a1.get_xaxis_transform(), fontsize=8, va="top")
a1.set_xlabel("loss of one example before any training")
a1.set_ylabel("number of examples")
a1.set_xlim(0, 12)
a1.set_title("(a) the loss at step zero", loc="left")
m1 = res[1.0][0].mean()
lm.annotate(a1, "output layer at He scale:\nmean loss %.2f" % m1, xy=(6.5, 120), xytext=(6.2, 900), color=lm.CORAL)
lm.annotate(a1, "output layer 10$\\times$ smaller:\nmean loss %.2f" % res[0.1][0].mean(), xy=(2.45, 2500), xytext=(4.2, 2600), color=lm.ACCENT)

for scale in (1.0, 0.1):
    per, log, col = res[scale]
    a2.plot(log["step"], log["loss"], color=col, lw=0.5, alpha=0.35)
    a2.plot(log["step"], ema(log["loss"], 0.95), color=col, lw=1.7)
a2.axhline(np.log(10), color=lm.INK, lw=0.8, ls="--")
a2.set_xlim(0, 300); a2.set_ylim(0, 5)
a2.set_xlabel("training step")
a2.set_ylabel("training loss")
a2.set_title("(b) the first 300 steps", loc="left")
a2.text(18, 4.55, "He scale: the “hockey stick”", color=lm.CORAL, fontsize=8)
a2.text(150, 1.25, "10$\\times$ smaller", color=lm.ACCENT, fontsize=8)
lm.save(fig, __file__, "ch08_initloss")
