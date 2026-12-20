"""Chapter 4: where gradient values live, compared with the fp16 range.

Trains the Chapter 4 toy model (ch04_toylib: character-level MLP LM, width
256, Adam, batch 128) for 600 steps in fp32, then takes one more batch and
collects the magnitude of every entry of the gradient: with respect to all
weights, and with respect to the hidden pre-activations and logits (the
"activation gradients" that backprop passes between layers).
  ch04_gradhist  (a) histogram on a log2 axis with fp16's limits;
                 (b) the same after loss scaling by S = 2^16.
Entries below 2^-25 (half the smallest fp16 subnormal) round to zero;
entries between 2^-25 and 2^-14 survive only as imprecise subnormals.
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np
import matplotlib.pyplot as plt
import lmstyle as lm
import ch04_toylib as toy

lm.setup(accent="4A235A")
A = lm.ACCENT
res = toy.train(256, 2e-3, 600, warmup=50, seed=0)
P = res["P"]
X, Y = toy.batch(np.random.default_rng(7), 128)
loss, G, aux = toy.loss_grad(P, X, Y)
vals = np.concatenate([np.abs(g).ravel() for g in G.values()] +
                      [np.abs(aux[k]).ravel() for k in ("da1", "da2", "dz")])
vals = vals[vals > 0]                      # exact zeros (dead ReLUs) are not rounding
lg = np.log2(vals)
SUB, NORM, MAX = -25, -14, np.log2(65504)   # SUB: flush-to-zero threshold
S = 16
for SS in (8, 12, 16, 18):
    print("S=2^%d" % SS, np.mean(lg + SS < SUB), lg.max() + SS)
print("n", len(vals), "frac below 2^-25", np.mean(lg < SUB), "below 2^-14", np.mean(lg < NORM),
      "max log2", lg.max(), "after scaling below", np.mean(lg + S < SUB), "max", lg.max() + S)

bins = np.arange(-44, 20, 0.5)
fig, axes = plt.subplots(2, 1, figsize=(lm.WIDTHS["text"], 2.45), sharex=True,
                         gridspec_kw=dict(hspace=0.45))
for ax, shift, title in [(axes[0], 0, "(a) unscaled gradients"),
                         (axes[1], S, r"(b) after multiplying the loss by $S=2^{16}$")]:
    hcount, edges = np.histogram(lg + shift, bins=bins)
    frac = hcount / hcount.sum()
    ctr = 0.5 * (edges[1:] + edges[:-1])
    col = np.where(ctr < SUB, lm.CORAL, np.where(ctr < NORM, lm.GOLD, A))
    ax.bar(ctr, frac, width=0.5, color=col, edgecolor="none")
    ax.axvspan(-44, SUB, color=lm.CORAL, alpha=0.08, lw=0)
    ax.axvspan(MAX, 20, color=lm.CORAL, alpha=0.08, lw=0)
    ax.axvspan(SUB, NORM, color=lm.GOLD, alpha=0.08, lw=0)
    ax.set_ylim(0, frac.max() * 1.35)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_title(title, fontsize=8.5, loc="left")
    below = np.mean(lg + shift < SUB)
    ax.text(-43.3, frac.max() * 1.05, f"flushed to zero:\n{100 * below:.1f}% of entries",
            color=lm.CORAL, fontsize=7.5, va="top")
ymax = axes[0].get_ylim()[1]
axes[0].text(SUB + 0.3, ymax * 0.93, "subnormal\n(lossy)", color=lm.WARN, fontsize=7, va="top")
axes[0].text(MAX - 0.4, ymax * 0.93, "overflow", color=lm.CORAL, fontsize=7, va="top", ha="right")
axes[1].set_xticks(np.arange(-40, 20, 8))
axes[1].set_xticklabels([f"$2^{{{k}}}$" for k in np.arange(-40, 20, 8)])
axes[1].set_xlabel("gradient magnitude", labelpad=1)
axes[1].set_xlim(-44, 20)
lm.save(fig, __file__, "ch04_gradhist")
