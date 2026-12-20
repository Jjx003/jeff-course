"""Chapter 6: L2 regularisation inside Adam is not weight decay.
Three weights start at 1. The loss does not depend on them at all: their
minibatch gradients are pure noise, N(0, sigma^2), with sigma = 0.01, 1, 10.
A regulariser should pull all three towards zero at the same rate.
(a) Adam + L2 (lambda = 0.1 added to the gradient), eta = 1e-3.
(b) AdamW (decoupled decay, lambda = 0.1, decay factor 1 - eta*lambda).
Thin lines: 3 seeds; dashed: exp(-eta*lambda*k)."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import lmstyle as lm

lm.setup(accent="283593")
b1, b2, eps, eta, lam, K = 0.9, 0.999, 1e-8, 1e-3, 0.1, 40000
sig = np.array([0.01, 1.0, 10.0])
COLS = [lm.GOLD, lm.CORAL, lm.ACCENT]


def run(kind, seed):
    rng = np.random.default_rng(seed)
    th = np.ones(3); m = np.zeros(3); v = np.zeros(3); out = [th.copy()]
    for k in range(1, K + 1):
        g = sig * rng.standard_normal(3)
        if kind == "l2":
            g = g + lam * th
        m = b1 * m + (1 - b1) * g; v = b2 * v + (1 - b2) * g * g
        d = eta * (m / (1 - b1 ** k)) / (np.sqrt(v / (1 - b2 ** k)) + eps)
        if kind == "w":
            d = d + eta * lam * th
        th = th - d
        if k % 100 == 0:
            out.append(th.copy())
    return np.array(out)


ks = np.arange(0, K + 1, 100)
fig, axes = lm.figure("wide", aspect=0.34, ncols=2, sharey=True,
                      gridspec_kw=dict(wspace=0.08))
for ax, kind, title in [(axes[0], "l2", "(a) Adam with L2 term in the gradient"),
                        (axes[1], "w", "(b) AdamW: decoupled weight decay")]:
    runs = [run(kind, s) for s in range(3)]
    for i in range(3):
        for r in runs:
            ax.plot(ks / 1000, r[:, i], color=COLS[i], lw=0.7, alpha=0.55)
        print(kind, sig[i], "mean at 10k, 40k:", np.mean([r[100, i] for r in runs]).round(3),
              np.mean([r[-1, i] for r in runs]).round(3))
    ax.plot(ks / 1000, np.exp(-eta * lam * ks), color=lm.INK, lw=0.9, ls=(0, (4, 3)))
    ax.axhline(0, color="#999999", lw=0.5)
    ax.set_xlim(0, 40); ax.set_ylim(-0.25, 1.08)
    ax.set_xlabel("step (thousands)")
    ax.set_title(title, loc="left")
axes[0].set_ylabel("weight value")
a = axes[0]
lm.annotate(a, "$\\sigma=0.01$: crushed in about\n1,000 steps, then hovers near 0", xy=(0.9, 0.12),
            xytext=(4.5, -0.19), color="#a8781a")
a.text(13.5, 0.36, "$\\sigma=1$", color=lm.CORAL, fontsize=8)
lm.annotate(a, "$\\sigma=10$: barely decays", xy=(30, 0.66), xytext=(22, 0.42), color=lm.ACCENT)
lm.annotate(a, "$e^{-\\eta\\lambda k}$", xy=(26, np.exp(-2.6)), xytext=(31, 0.22), color=lm.INK)
b = axes[1]
b.text(12, 0.66, "all three weights decay alike,\nwhatever their gradient noise", fontsize=7.5, color=lm.INK)
lm.annotate(b, "$e^{-\\eta\\lambda k}$", xy=(26, np.exp(-2.6)), xytext=(31, 0.3), color=lm.INK)
lm.save(fig, __file__, "ch06_decay")
