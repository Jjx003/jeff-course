"""Chapter 1: why the step function blocks gradient-based learning.
(a) step vs logistic sigmoid and their derivatives.
(b) on a small synthetic 2-D dataset (seeded, overlapping blobs), the number
of training mistakes as a function of the weight-vector angle is a flat
staircase, while the average logistic (cross-entropy) loss is smooth."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib.pyplot as plt
import lmstyle as lm

lm.setup(accent="283593")
fig = plt.figure(figsize=(lm.WIDTHS["text"], 2.5))
gs = fig.add_gridspec(2, 2, width_ratios=[1, 1.15], hspace=0.18, wspace=0.42)
a1 = fig.add_subplot(gs[:, 0]); a2 = fig.add_subplot(gs[0, 1]); b2 = fig.add_subplot(gs[1, 1], sharex=a2)

a = np.linspace(-6, 6, 1201)
sig = 1 / (1 + np.exp(-a))
a1.plot(a[a < 0], np.zeros((a < 0).sum()), color=lm.GRAY, lw=1.6)
a1.plot(a[a >= 0], np.ones((a >= 0).sum()), color=lm.GRAY, lw=1.6)
a1.scatter([0], [0], s=14, facecolor="white", edgecolor=lm.GRAY, zorder=5)
a1.scatter([0], [1], s=14, color=lm.GRAY, zorder=5)
a1.plot(a, sig, color=lm.ACCENT)
a1.plot(a, sig * (1 - sig), color=lm.ACCENT, ls=(0, (3, 1.5)), lw=1.3)
a1.text(-6.2, 0.80, "step: slope 0\nalmost\neverywhere", color=lm.GRAY, fontsize=7.5, va="center")
a1.text(1.9, 0.72, r"$\sigma(a)$", color=lm.ACCENT, fontsize=8.5, va="top")
a1.text(1.9, 0.20, r"$\mathrm{d}\sigma/\mathrm{d}a$", color=lm.ACCENT, fontsize=8.5, va="bottom")
a1.set_xlabel("$a$"); a1.set_yticks([0, 0.5, 1])
a1.set_ylim(-0.08, 1.12)
a1.set_title("(a) step vs sigmoid", loc="left", fontsize=9)

rng = np.random.default_rng(5)
n = 20
X = np.vstack([rng.normal([1.0, 0.6], 0.9, (n, 2)), rng.normal([-0.8, -0.6], 0.9, (n, 2))])
y = np.r_[np.ones(n), np.zeros(n)]
th = np.linspace(-np.pi, np.pi, 4001)
W = 1.5 * np.c_[np.cos(th), np.sin(th)]
A = W @ X.T                                   # (angles, N)
err = np.sum((A >= 0) != (y > 0), axis=1)
P = 1 / (1 + np.exp(-A))
ce = -np.mean(y * np.log(P) + (1 - y) * np.log(1 - P), axis=1)
deg = np.degrees(th)
a2.plot(deg, err, color=lm.GRAY, lw=1.3, drawstyle="steps-mid")
a2.set_ylabel("mistakes", fontsize=8)
a2.tick_params(labelbottom=False)
a2.set_title("(b) mistakes vs smooth loss", loc="left", fontsize=9)
b2.plot(deg, ce, color=lm.ACCENT)
b2.set_ylabel("cross-\nentropy", fontsize=8)
b2.set_xlabel(r"direction of $\mathbf{w}$ (degrees)")
b2.set_xticks([-180, -90, 0, 90, 180])
lm.annotate(a2, "flat treads: zero slope", xy=(115, err[np.searchsorted(deg, 115)]),
            xytext=(-75, 37), color=lm.GRAY, va="center")
a2.set_ylim(0, 45)
print("min err", err.min(), "at", deg[err.argmin()], "min ce at", deg[ce.argmin()])
lm.save(fig, __file__, "ch01_flat")
