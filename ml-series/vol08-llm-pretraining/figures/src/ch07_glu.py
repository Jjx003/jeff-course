"""Chapter 7: gated feed-forward units.

(a) ReLU, GELU (x * Phi(x)) and SiLU/Swish (x * sigmoid(x)).
(b) one ReLU hidden unit, ReLU(w.x), over a 2-D input: a single fold.
(c) one SwiGLU hidden unit, SiLU(w.x) * (v.x): one direction decides how much
    of another passes, giving a curved, saddle-like response.
w = (1, 0.5), v = (-0.6, 1); plain evaluation of the formulas.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib.pyplot as plt
from scipy.special import erf
import lmstyle as lm

lm.setup(accent="4A235A")
A = lm.ACCENT
sig = lambda z: 1 / (1 + np.exp(-z))
relu = lambda z: np.maximum(z, 0)
gelu = lambda z: z * 0.5 * (1 + erf(z / np.sqrt(2)))
silu = lambda z: z * sig(z)
print("SiLU min", min(silu(np.linspace(-5, 0, 100001))), "GELU min", min(gelu(np.linspace(-5, 0, 100001))))

fig = plt.figure(figsize=(lm.WIDTHS["wide"], 2.25))
gs = fig.add_gridspec(1, 3, width_ratios=[1.15, 1, 1], wspace=0.35)
ax = fig.add_subplot(gs[0])
z = np.linspace(-4, 3, 400)
ax.axhline(0, color="#CCCCCC", lw=0.6); ax.axvline(0, color="#CCCCCC", lw=0.6)
ax.plot(z, relu(z), color=lm.GRAY, lw=1.6)
ax.plot(z, gelu(z), color=lm.BLUE, lw=1.4)
ax.plot(z, silu(z), color=A, lw=1.8)
ax.text(2.0, 2.45, "ReLU", color=lm.GRAY, fontsize=7.5, ha="right")
ax.text(2.55, 1.6, "GELU", color=lm.BLUE, fontsize=7.5)
ax.text(1.3, -0.4, "SiLU", color=A, fontsize=7.5)
lm.annotate(ax, "small negative dip", (-1.28, silu(-1.28)), (-3.9, 1.1), color=A)
ax.set_xlim(-4, 3); ax.set_ylim(-0.6, 3)
ax.set_xlabel("pre-activation $a$", labelpad=1)
ax.set_title("(a) three activations", fontsize=8.5, loc="left")

x1, x2 = np.meshgrid(np.linspace(-3, 3, 301), np.linspace(-3, 3, 301))
w = np.array([1.0, 0.5]); v = np.array([-0.6, 1.0])
a = w[0] * x1 + w[1] * x2; b = v[0] * x1 + v[1] * x2
panels = [(relu(a), "(b) one ReLU unit"), (silu(a) * b, "(c) one SwiGLU unit")]
lim = 4.0
for k, (Z, title) in enumerate(panels):
    ax = fig.add_subplot(gs[k + 1])
    im = ax.contourf(x1, x2, np.clip(Z, -lim, lim), levels=np.linspace(-lim, lim, 17), cmap=lm.cmap("diverging"))
    ax.contour(x1, x2, Z, levels=np.linspace(-lim, lim, 17), colors="white", linewidths=0.35)
    ax.set_aspect("equal")
    ax.set_xticks([-3, 0, 3]); ax.set_yticks([-3, 0, 3])
    ax.set_xlabel("$x_1$", labelpad=0); ax.set_ylabel("$x_2$", labelpad=0)
    ax.set_title(title, fontsize=8.5, loc="left")
    # draw the directions
    ax.annotate("", xy=1.6 * w / np.linalg.norm(w), xytext=(0, 0),
                arrowprops=dict(arrowstyle="-|>", color=lm.INK, lw=1.0))
    ax.text(*(2.15 * w / np.linalg.norm(w)), "$\\mathbf{w}$", fontsize=8, ha="center", va="center")
    if k == 1:
        ax.annotate("", xy=1.6 * v / np.linalg.norm(v), xytext=(0, 0),
                    arrowprops=dict(arrowstyle="-|>", color=lm.INK, lw=1.0))
        ax.text(*(2.15 * v / np.linalg.norm(v)), "$\\mathbf{v}$", fontsize=8, ha="center", va="center")
cax = fig.add_axes([0.915, 0.2, 0.01, 0.62])
cb = fig.colorbar(im, cax=cax, ticks=[-4, 0, 4]); cb.outline.set_visible(False)
cb.ax.tick_params(labelsize=7)
lm.save(fig, __file__, "ch07_glu")
