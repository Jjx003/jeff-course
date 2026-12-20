"""Chapter 6: same gradients, two update rules.
Train the 6-hidden-layer spiral MLP with Adam (eta = 1e-3, minibatch 64).
Over steps 301-400, record for every parameter the RMS of its minibatch
gradient and the RMS of Adam's actual update. Plain SGD with eta_sgd = 0.1
fed the same gradients would move each parameter by eta_sgd * gradient.
Parameters whose gradient is exactly zero throughout (inputs to dead ReLU
units) are left out of both histograms."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np
import lmstyle as lm
from ch06_common import spirals, init_mlp, loss_and_grads, Optimizer

lm.setup(accent="283593")
S = [2] + [64] * 6 + [3]
X, y = spirals()
P = init_mlp(S, seed=0)
ETA, ETA_SGD = 1e-3, 0.1
opt = Optimizer(P, "adam", ETA)
rng = np.random.default_rng(0)
g2 = u2 = 0.0; n = 0
for k in range(400):
    idx = rng.choice(len(y), 64, replace=False)
    _, G = loss_and_grads(P, X[idx], y[idx])
    st = opt.step(P, G)
    if k >= 300:
        g2 = g2 + np.concatenate([g.ravel() for g in G]) ** 2
        u2 = u2 + np.concatenate([s.ravel() for s in st]) ** 2
        n += 1
g = np.sqrt(g2 / n); u = np.sqrt(u2 / n)
keep = g > 0
sgd, adam = ETA_SGD * g[keep], u[keep]
print("kept", keep.sum(), "of", keep.size)
for nm, a in [("sgd", sgd), ("adam", adam)]:
    q = np.percentile(a, [1, 50, 99])
    print(nm, q, "decades 1-99:", np.log10(q[2] / q[0]))

fig, ax = lm.figure("text", aspect=0.56)
bins = np.geomspace(1e-9, 1e-1, 81)
ax.hist(sgd, bins=bins, color=lm.GRAY, alpha=0.55, lw=0)
ax.hist(adam, bins=bins, color=lm.ACCENT, alpha=0.8, lw=0)
ax.set_xscale("log")
ax.plot([ETA, ETA], [0, ax.get_ylim()[1]], color=lm.ACCENT, lw=0.8, ls=(0, (3, 2)))
ax.text(ETA * 1.25, ax.get_ylim()[1] * 0.95, "$\\eta_{\\mathrm{Adam}} = 10^{-3}$",
        color=lm.ACCENT, fontsize=8, va="top")
ax.set_xlabel("typical size of one parameter's step (RMS over 100 steps)")
ax.set_ylabel("number of parameters")
ax.set_yticks([])
ax.spines["left"].set_visible(False)
top = ax.get_ylim()[1]
ax.set_ylim(-0.36 * top, top)
ax.axhline(0, color="#777777", lw=0.6)
for a, col, yy, nm in [(sgd, "#6f747c", -0.07 * top, "SGD"), (adam, lm.ACCENT, -0.21 * top, "Adam")]:
    lo, hi = np.percentile(a, [1, 99])
    ax.annotate("", xy=(lo, yy), xytext=(hi, yy),
                arrowprops=dict(arrowstyle="|-|", color=col, lw=0.8, mutation_scale=2.5))
    ax.text(np.sqrt(lo * hi), yy - 0.025 * top, f"middle 98% of {nm}: {np.log10(hi / lo):.1f} decades",
            color=col, fontsize=7.5, va="top", ha="center")
ax.text(2.2e-6, top * 0.62, "Adam", color=lm.ACCENT, fontsize=9, ha="center")
ax.text(4e-8, top * 0.3, "SGD, $\\eta = 0.1$,\nsame gradients",
        color="#5f646c", fontsize=8, ha="center")
ax.spines["bottom"].set_visible(False)
ax.minorticks_off()
ax.tick_params(axis="x", length=0, pad=2)
lm.save(fig, __file__, "ch06_steps")
