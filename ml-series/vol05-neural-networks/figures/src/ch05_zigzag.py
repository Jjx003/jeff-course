"""Chapter 5: why zero-centred inputs to a unit help.
A single linear unit y_hat = w1 x1 + w2 x2 trained by per-example gradient
descent on squared error, targets from w* = (1, -1).
(a) inputs all positive (like sigmoid outputs, in (0, 1)): every update is a
multiple of x, so it points into the first or third quadrant -> zig-zag.
(b) inputs centred on zero: updates can point anywhere -> direct path.
Contours: the average loss over the input distribution."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib.pyplot as plt
import lmstyle as lm

lm.setup(accent="283593")
rng = np.random.default_rng(3)
wstar = np.array([1.0, -1.0])
N, steps, eta = 2000, 30, 0.9
Xpos = rng.uniform(0.25, 1.0, size=(N, 2))           # like sigmoid outputs
Xcen = Xpos - Xpos.mean(0)                            # the same inputs, centred
Xcen *= np.sqrt((Xpos ** 2).mean(0) / (Xcen ** 2).mean(0))  # same mean square
fig, axes = plt.subplots(1, 2, figsize=(lm.WIDTHS["text"], 2.25))
g = np.linspace(-0.6, 1.6, 200)
G1, G2 = np.meshgrid(g, np.linspace(-1.6, 0.6, 200))
for ax, X, lab in zip(axes, [Xpos, Xcen], ["(a) all inputs positive", "(b) inputs centred"]):
    C = X.T @ X / N                                   # E[x x^T]
    D1, D2 = G1 - wstar[0], G2 - wstar[1]
    Lgrid = 0.5 * (C[0, 0] * D1 ** 2 + 2 * C[0, 1] * D1 * D2 + C[1, 1] * D2 ** 2)
    ax.contour(G1, G2, Lgrid, levels=np.geomspace(0.002, 1.2, 9), colors="#C9CCD3", linewidths=0.6)
    w = np.zeros(2); path = [w.copy()]
    idx = rng.choice(N, steps, replace=False)
    for i in idx:
        x = X[i]; y = wstar @ x
        w = w - eta * (w @ x - y) * x
        path.append(w.copy())
    path = np.array(path)
    ax.plot(path[:, 0], path[:, 1], color=lm.CORAL, lw=1.1, marker="o", ms=2.2, zorder=3)
    ax.plot(*wstar, marker="*", color=lm.ACCENT, ms=9, zorder=4)
    ax.plot(0, 0, marker="o", color=lm.INK, ms=3.5, zorder=4)
    ax.set_xlim(-0.6, 1.6); ax.set_ylim(-1.6, 0.6); ax.set_aspect("equal")
    ax.set_xticks([0, 1]); ax.set_yticks([-1, 0])
    ax.set_xlabel(r"$w_1$", labelpad=1)
    ax.set_title(lab, fontsize=8.5, loc="left")
    ax.text(wstar[0] + 0.12, wstar[1] - 0.22, r"$\mathbf{w}^\star$", color=lm.ACCENT, fontsize=8.5,
            bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.85), zorder=5)
    ax.text(-0.05, 0.08, "start", fontsize=7.5, ha="right", color=lm.INK)
axes[0].set_ylabel(r"$w_2$", labelpad=1)
# quadrant hint in (a): allowed update directions
ax = axes[0]
for sgn in (1, -1):
    ax.annotate("", xy=(1.35 + sgn * 0.13, 0.4 + sgn * 0.13), xytext=(1.35, 0.4),
                arrowprops=dict(arrowstyle="-|>", color=lm.GRAY, lw=0.8))
ax.text(1.58, 0.1, "every update\nis along $\\pm(+,+)$", fontsize=7, color=lm.GRAY, va="center", ha="right",
        bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.9), zorder=5)
lm.save(fig, __file__, "ch05_zigzag")
