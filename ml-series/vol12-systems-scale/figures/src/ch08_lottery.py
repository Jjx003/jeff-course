"""Chapter 8, Section 4: the lottery ticket experiment on synthetic digits.

Iterative magnitude pruning with rewinding (Frankle & Carbin 2019), on the
196-300-100-10 MLP of ch08_prune.py, 6,000 training / 2,000 test images.
Each round: train 10 epochs (Adam, lr 2e-3), remove 30% of the surviving
weights in each hidden layer and 15% in the output layer (smallest |w|),
then rewind the survivors to their ORIGINAL initial values.  Control: the
same mask with freshly drawn random initial values.  Two seeds.
  (a) test accuracy after training vs fraction of weights kept.
  (b) the input-layer mask of the ticket at about 4% of weights: for each
      pixel, how many of its 300 outgoing connections survive.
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
X, y = c.make_digits(6000, seed=1)
Xt, yt = c.make_digits(2000, seed=2)
Y = c.one_hot(y, 10)
SIZES = [196, 300, 100, 10]
EP, B, LR = 10, 128, 2e-3
ROUNDS = 11


def frac_kept(masks):
    return sum(m.sum() for m in masks) / sum(m.size for m in masks)


results = []
mask_show = None
for seed in (0, 1):
    net = c.MLP(SIZES, seed=seed)
    theta0 = net.get()
    net.fit(X, Y, epochs=EP, batch=B, lr=LR, seed=seed)
    fr, tick, rand = [1.0], [net.accuracy(Xt, yt)], [net.accuracy(Xt, yt)]
    for r in range(ROUNDS):
        net.masks = c.magnitude_masks(net, None, per_layer=[0.7, 0.7, 0.85])
        masks = net.masks
        net.set(theta0)                       # rewind survivors to init
        net.fit(X, Y, epochs=EP, batch=B, lr=LR, seed=seed)
        ctrl = c.MLP(SIZES, seed=1000 + 17 * seed + r)
        ctrl.masks = [m.copy() for m in masks]
        ctrl.apply_masks()
        ctrl.fit(X, Y, epochs=EP, batch=B, lr=LR, seed=seed)
        fr.append(frac_kept(masks)); tick.append(net.accuracy(Xt, yt))
        rand.append(ctrl.accuracy(Xt, yt))
        print(f"seed {seed} round {r + 1}: kept {fr[-1]:.4f} ticket {tick[-1]:.3f} "
              f"random {rand[-1]:.3f}")
        if seed == 0 and mask_show is None and fr[-1] < 0.045:
            mask_show = masks[0].sum(axis=1).reshape(c.S, c.S)
            mask_frac = fr[-1]
    results.append((fr, tick, rand))

fr = np.array(results[0][0])
T = np.array([r[1] for r in results]); R = np.array([r[2] for r in results])

fig, (a1, a2) = plt.subplots(1, 2, figsize=(lm.WIDTHS["wide"], 2.45),
                             gridspec_kw=dict(width_ratios=[1.6, 1], wspace=0.25))
for M, col, lab, yy in [(T, lm.ACCENT, "winning ticket:\nrewound to its\noriginal init", 0.975),
                        (R, lm.CORAL, "same mask,\nrandom re-init", 0.80)]:
    a1.fill_between(fr, M.min(0), M.max(0), color=col, alpha=0.18, lw=0)
    a1.plot(fr, M.mean(0), "o-", color=col, ms=3, lw=1.5)
a1.text(0.0205, 0.882, "winning ticket\n(rewound to its\noriginal init)", color=lm.ACCENT,
        fontsize=7.5, ha="right", va="top")
a1.text(0.33, 0.845, "same mask,\nrandom re-init", color=lm.CORAL, fontsize=7.5, va="top")
a1.axhline(T[:, 0].mean(), color="#999999", lw=0.7, ls=":")
a1.set_xscale("log"); a1.invert_xaxis()
a1.set_xticks([1, 0.3, 0.1, 0.03])
a1.set_xticklabels(["100%", "30%", "10%", "3%"])
a1.set_xlim(1.15, 0.018)
a1.text(0.95, 0.958, "dense", fontsize=7, color="#888888", va="bottom")
a1.set_ylim(0.75, 1.0)
a1.set_xlabel("fraction of weights kept")
a1.set_ylabel("test accuracy after training")
a1.set_title("(a) same architecture, same mask, different start", fontsize=9)

im = a2.imshow(mask_show, cmap=lm.cmap(), interpolation="nearest")
a2.set_xticks([]); a2.set_yticks([])
a2.set_title(f"(b) surviving input weights ({mask_frac:.0%})", fontsize=9)
cb = fig.colorbar(im, ax=a2, fraction=0.046, pad=0.03)
cb.ax.tick_params(labelsize=7)
cb.set_label("connections kept\n(of 300)", fontsize=7.5)
cb.outline.set_visible(False)
lm.save(fig, __file__, "ch08_lottery")
