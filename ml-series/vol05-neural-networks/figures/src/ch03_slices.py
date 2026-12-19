"""Chapter 3: what a gradient component means, on the worked 2-2-1 example.
 - ch03_slices: (a) the loss as a function of one first-layer weight W1_12,
   others frozen, with the tangent whose slope backprop computed (-4);
   (b) the same for the output weight W2_1 (slope -0.5);
   (c) the loss after a step of size eta along the negative gradient,
   against the first-order prediction L - eta*||g||^2.
All curves are computed exactly from the network (ReLU hidden, linear output,
squared error)."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import lmstyle as lm
import matplotlib.pyplot as plt

lm.setup(accent="283593")

x = np.array([1.0, 2.0]); y = 1.5
W1 = np.array([[1.0, -0.5], [0.5, 0.5]]); b1 = np.array([0.5, -0.5])
W2 = np.array([2.0, -1.0]); b2 = 0.5


def loss(W1, b1, W2, b2):
    h = np.maximum(W1 @ x + b1, 0)
    return 0.5 * (W2 @ h + b2 - y) ** 2


def grads():
    a1 = W1 @ x + b1; h = np.maximum(a1, 0); yh = W2 @ h + b2
    d2 = yh - y
    d1 = W2 * d2 * (a1 > 0)
    return np.outer(d1, x), d1, d2 * h, d2


gW1, gb1, gW2, gb2 = grads()
L0 = loss(W1, b1, W2, b2)
gnorm2 = (gW1**2).sum() + (gb1**2).sum() + (gW2**2).sum() + gb2**2

fig, axs = plt.subplots(1, 3, figsize=(lm.WIDTHS["wide"], 2.25))
fig.subplots_adjust(wspace=0.42)


def slice_panel(ax, vals, Ls, w0, slope, name, title, xl):
    ax.plot(vals, Ls, color=lm.ACCENT, lw=1.9, zorder=3)
    t = np.linspace(w0 - 0.22, w0 + 0.22, 2)
    ax.plot(t, L0 + slope * (t - w0), color=lm.CORAL, lw=1.4, zorder=4)
    ax.scatter([w0], [L0], s=26, color=lm.CORAL, zorder=5, edgecolor="white", lw=0.8)
    ax.set_title(title, loc="left", fontsize=9)
    ax.set_xlabel(xl)
    ax.set_ylim(-0.08, 2.35)
    ax.set_yticks([0, 0.5, 1, 1.5, 2])


# (a) W1_12 (row 1, column 2) -- python index [0,1]
vals = np.linspace(-1.05, 0.2, 500); Ls = []
for v in vals:
    W = W1.copy(); W[0, 1] = v; Ls.append(loss(W, b1, W2, b2))
slice_panel(axs[0], vals, Ls, W1[0, 1], gW1[0, 1], "W", "(a) vary $W^{(1)}_{12}$",
            r"$W^{(1)}_{12}$")
axs[0].set_ylabel(r"loss $\mathcal{L}$")
lm.annotate(axs[0], "slope $-4$", xy=(-0.56, L0 + 0.25), xytext=(-0.3, 1.35), color=lm.CORAL)
axs[0].axvline(-0.75, color=lm.GRAY, lw=0.6, ls=":", zorder=1)
axs[0].text(-0.73, 2.22, "unit 1 off\nto the left", fontsize=7.5, color=lm.GRAY, ha="left", va="top")

# (b) W2_1
vals = np.linspace(0.6, 4.2, 400); Ls = []
for v in vals:
    W = W2.copy(); W[0] = v; Ls.append(loss(W1, b1, W, b2))
slice_panel(axs[1], vals, Ls, W2[0], gW2[0], "W", "(b) vary $W^{(2)}_{1}$", r"$W^{(2)}_{1}$")
axs[1].set_xlim(0.6, 4.2)
lm.annotate(axs[1], "slope $-0.5$", xy=(2.15, L0 - 0.08), xytext=(2.6, 1.1), color=lm.CORAL)
lm.annotate(axs[1], "minimum at 4", xy=(4.0, 0.02), xytext=(2.9, 0.55), color=lm.GRAY)

# (c) step along negative gradient
etas = np.linspace(0, 0.11, 400)
Ls = [loss(W1 - e * gW1, b1 - e * gb1, W2 - e * gW2, b2 - e * gb2) for e in etas]
ax = axs[2]
ax.plot(etas, Ls, color=lm.ACCENT, lw=1.9, zorder=3)
e = np.linspace(0, 0.0165, 2)
ax.plot(e, L0 - gnorm2 * e, color=lm.CORAL, lw=1.4, zorder=4)
for et, lab, off in [(0.02, r"$\eta=0.02$", (0.07, 0.2)), (0.1, r"$\eta=0.1$", (0.045, 1.95))]:
    Le = loss(W1 - et * gW1, b1 - et * gb1, W2 - et * gW2, b2 - et * gb2)
    ax.scatter([et], [Le], s=24, color=lm.ACCENT, zorder=5, edgecolor="white", lw=0.8)
    ax.annotate(lab + f"\n$\\mathcal{{L}}={Le:.3f}$", xy=(et, Le), xytext=off, fontsize=7.5,
                arrowprops=dict(arrowstyle="-|>", color=lm.INK, lw=0.7, shrinkB=3))
lm.annotate(ax, "first-order\nprediction", xy=(0.006, 0.31), xytext=(0.03, 1.05), color=lm.CORAL)
ax.set_ylim(-0.08, 2.7)
ax.set_xlabel(r"step size $\eta$")
ax.set_title("(c) step downhill", loc="left", fontsize=9)
lm.save(fig, __file__, "ch03_slices")
print("L0", L0, "gnorm2", gnorm2)
