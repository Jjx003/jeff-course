"""Chapter 8, Section 3: magnitude pruning of a small MLP on synthetic digits.

Network 196-300-100-10 (the shape of the classic LeNet-300-100), trained
with Adam on 8,000 synthetic digit images (see ch08_common), tested on 2,000.
Layer-wise magnitude pruning: in each hidden layer keep the fraction f of
weights with the largest |w|; the small output layer is pruned at half
the rate (keep 1 - (1 - f)/2), as Frankle & Carbin did.
  (a) histogram of the trained first-layer weights, with the cut that keeps
      10% of them.
  (b) test accuracy against the fraction of weights kept, for one-shot
      pruning with no retraining, one-shot pruning followed by 5 epochs of
      fine-tuning, and iterative pruning (remove 30% of what is left, fine-
      tune 3 epochs, repeat).
"""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np
import matplotlib.pyplot as plt
import ch08_common as c
import lmstyle as lm

lm.setup(accent="424949")
X, y = c.make_digits(8000, seed=1)
Xt, yt = c.make_digits(2000, seed=2)
Y = c.one_hot(y, 10)
SIZES = [196, 300, 100, 10]
net = c.MLP(SIZES, seed=0).fit(X, Y, epochs=12, batch=128, lr=2e-3)
trained = net.get()
dense_acc = net.accuracy(Xt, yt)
print("dense accuracy", dense_acc)


def frac_kept(masks):
    return sum(m.sum() for m in masks) / sum(m.size for m in masks)


def pruned(f, finetune=0):
    p = c.MLP(SIZES)
    p.set(trained)
    p.masks = c.magnitude_masks(p, None, per_layer=[f, f, 1 - (1 - f) / 2])
    p.apply_masks()
    if finetune:
        p.fit(X, Y, epochs=finetune, batch=128, lr=5e-4, seed=1)
    return frac_kept(p.masks), p.accuracy(Xt, yt)


fs = np.geomspace(1, 0.008, 14)
one0 = [pruned(f, 0) for f in fs]
one5 = [pruned(f, 5) for f in fs]
it = [(1.0, dense_acc)]
p = c.MLP(SIZES)
p.set(trained)
for r in range(14):
    p.masks = c.magnitude_masks(p, None, per_layer=[0.7, 0.7, 0.85])
    p.apply_masks()
    p.fit(X, Y, epochs=3, batch=128, lr=5e-4, seed=r)
    it.append((frac_kept(p.masks), p.accuracy(Xt, yt)))
for name, res in [("one-shot", one0), ("one-shot+ft", one5), ("iterative", it)]:
    print(name, [(round(a, 4), round(b, 3)) for a, b in res])

fig, (a1, a2) = plt.subplots(1, 2, figsize=(lm.WIDTHS["wide"], 2.45),
                             gridspec_kw=dict(width_ratios=[1, 1.25], wspace=0.3))
w = trained[0][0].ravel()
thr = np.sort(np.abs(w))[::-1][int(0.1 * w.size) - 1]
bins = np.linspace(-0.45, 0.45, 91)
cnt, edges = np.histogram(w, bins=bins)
mid = 0.5 * (edges[1:] + edges[:-1])
cols = [lm.ACCENT if abs(m) >= thr else "#C9CDD2" for m in mid]
a1.bar(mid, cnt, width=edges[1] - edges[0], color=cols, lw=0)
a1.axvline(thr, color=lm.CORAL, lw=1, ls="--"); a1.axvline(-thr, color=lm.CORAL, lw=1, ls="--")
a1.set_yticks([])
a1.spines["left"].set_visible(False)
a1.set_xlabel("weight value (first layer)")
a1.set_title("(a) keep the largest 10%", fontsize=9)
a1.text(0, cnt.max() * 0.5, "90% set\nto zero", ha="center", fontsize=7.5, color="#333333",
        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85))
a1.annotate(f"$|w| = {thr:.2f}$", xy=(thr, cnt.max() * 0.25), xytext=(thr + 0.06, cnt.max() * 0.62),
            fontsize=7.5, color=lm.CORAL,
            arrowprops=dict(arrowstyle="-|>", color=lm.CORAL, lw=0.7))

def plot(res, color, label, xytext, ha="left"):
    a, b = zip(*res)
    a2.plot(a, b, "o-", color=color, ms=3, lw=1.5)
    a2.text(*xytext, label, fontsize=7.5, color=color, ha=ha)

plot(one0, lm.GRAY, "one-shot,\nno retraining", (0.36, 0.10))
plot(one5, lm.CORAL, "one-shot +\nfine-tune", (0.0105, 0.18))
plot(it, lm.ACCENT, "iterative prune\n+ fine-tune", (0.0095, 0.80))
a2.axhline(dense_acc, color="#999999", lw=0.7, ls=":")
a2.set_xscale("log")
a2.invert_xaxis()
a2.set_xticks([1, 0.3, 0.1, 0.03, 0.01])
a2.set_xticklabels(["100%", "30%", "10%", "3%", "1%"])
a2.set_ylim(0, 1.05)
a2.set_yticks([0, 0.25, 0.5, 0.75, 1])
a2.set_xlabel("fraction of weights kept")
a2.set_ylabel("test accuracy")
a2.set_title("(b) how far can we cut?", fontsize=9)
lm.save(fig, __file__, "ch08_prune")
