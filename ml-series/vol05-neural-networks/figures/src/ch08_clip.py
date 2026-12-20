"""Chapter 8: gradient-norm spikes, and clipping as a seatbelt.
Synthetic digits (font-rendered, not MNIST), MLP 784-256-128-10 (output layer
10x smaller), plain SGD, constant lr 0.1, minibatches of 128.
A simulated data bug: 8 of the 8,000 training images skip preprocessing
(the division by 255 was skipped for them before standardising).
Runs: clean data; corrupted, no clipping; corrupted, clip global norm at 5.
(a) training loss (EMA of minibatch loss; raw values faint), (b) global
gradient norm before clipping."""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1"); os.environ.setdefault("OMP_NUM_THREADS", "1")
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np
import lmstyle as lm
from ch08_common import MLP, standardised_splits, train, ema

lm.setup(accent="283593")
tr, va, te, (mu, sd) = standardised_splits()
S = [784, 256, 128, 10]
rng = np.random.default_rng(11)
X = tr[0].copy()
bad = rng.choice(len(X), 8, replace=False)
X[bad] = (255.0 * (X[bad] * sd + mu) - mu) / sd   # skipped the /255 step, then standardised
corrupt = (X, tr[1])
CLIP = 5.0
kw = dict(opt="sgd", lr=0.1, epochs=8, warm=0, schedule="const", eval_every=62)
runs = {
    "clean": (train(MLP(S, out_scale=0.1), tr, va, **kw), lm.GRAY),
    "no clip": (train(MLP(S, out_scale=0.1), corrupt, va, **kw), lm.CORAL),
    "clip": (train(MLP(S, out_scale=0.1), corrupt, va, clip=CLIP, **kw), lm.ACCENT),
}
for k, (log, _) in runs.items():
    g = log["gnorm"]
    print(f"{k:8s} median gnorm {np.nanmedian(g):.2f}  max {np.nanmax(g):.3g}  "
          f"frac>clip {(g > CLIP).mean():.3f}  final val acc {log['va_acc'][-1]:.3f}  val loss {log['va_loss'][-1]:.3f}")

fig, (a1, a2) = lm.figure("wide", aspect=0.36, ncols=2, gridspec_kw=dict(wspace=0.28))
for k in ["clean", "no clip", "clip"]:
    log, col = runs[k]
    a1.plot(log["step"], np.minimum(log["loss"], 9), color=col, lw=0.4, alpha=0.35)
    a1.plot(log["step"], ema(np.minimum(log["loss"], 9), 0.95), color=col, lw=1.6)
a1.set_ylim(0, 4); a1.set_xlim(0, runs["clean"][0]["step"][-1])
a1.axhline(np.log(10), color=lm.GRAY, lw=0.6, ls=":")
a1.set_xlabel("step"); a1.set_ylabel("training loss")
a1.set_title("(a) loss", loc="left")
n = runs["no clip"][0]
a1.text(150, 3.55, "corrupted data, no clipping", color=lm.CORAL, fontsize=7.5, ha="left", va="bottom",
        bbox=dict(fc="white", ec="none", pad=0.6, alpha=0.85))
a1.text(n["step"][-1] * 0.98, 0.95, "corrupted data, clipped at norm %g" % CLIP, color=lm.ACCENT, fontsize=7.5, ha="right", va="bottom")
a1.text(n["step"][-1] * 0.98, 0.68, "clean data (gray) for comparison", color="#5f646c", fontsize=7.5, ha="right", va="bottom")

for k in ["no clip", "clip"]:
    log, col = runs[k]
    a2.plot(log["step"], log["gnorm"], color=col, lw=0.6, alpha=0.9 if k == "clip" else 0.8)
a2.axhline(CLIP, color=lm.ACCENT, lw=0.8, ls="--")
a2.set_yscale("log")
a2.set_xlim(0, runs["clean"][0]["step"][-1])
a2.set_xlabel("step"); a2.set_ylabel("gradient norm $\\|\\mathbf{g}\\|$ (before clipping)")
a2.set_title("(b) global gradient norm", loc="left")
a2.text(n["step"][-1] * 0.98, CLIP * 1.25, "clipping threshold", color=lm.ACCENT, fontsize=7.5, ha="right", va="bottom")
lm.save(fig, __file__, "ch08_clip")
