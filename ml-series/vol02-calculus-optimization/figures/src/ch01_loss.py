"""Chapter 1: a one-knob model y = w x fitted to three points. The loss
L(w) is a parabola; its tangent at w = 1 predicts how the loss changes for
small knob turns (good) and big ones (overly optimistic)."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import lmstyle as lm
import matplotlib.pyplot as plt

lm.setup(accent="6C3483")
x = np.array([1.0, 2.0, 3.0]); y = np.array([2.0, 3.0, 7.0])
L = lambda w: np.mean((np.multiply.outer(np.atleast_1d(w), x) - y) ** 2, axis=-1)
dL = lambda w: 2 * np.mean(x * (w * x - y))
w0, wstar = 1.0, 29 / 14

fig = plt.figure(figsize=(lm.WIDTHS["wide"], 2.65))
# (a) data + two fits
ax = fig.add_axes([0.06, 0.15, 0.30, 0.72])
xs = np.linspace(0, 3.4, 10)
ax.plot(xs, w0 * xs, color=lm.GRAY, lw=1.3)
ax.plot(xs, wstar * xs, color=lm.ACCENT, lw=1.6)
for xi, yi in zip(x, y):
    ax.plot([xi, xi], [w0 * xi, yi], color=lm.GRAY, lw=0.7, ls=(0, (2, 2)))
ax.scatter(x, y, s=26, color=lm.INK, zorder=5)
ax.text(3.42, w0 * 3.4, r"$w=1$", color=lm.GRAY, fontsize=8, va="center")
ax.text(3.42, wstar * 3.4, r"$w\approx 2.07$", color=lm.ACCENT, fontsize=8, va="center")
ax.set_xlim(0, 3.4); ax.set_ylim(0, 8)
ax.set_xticks([0, 1, 2, 3]); ax.set_yticks([0, 2, 4, 6, 8])
ax.set_xlabel(r"$x$", labelpad=1); ax.set_ylabel(r"$y$", labelpad=2)
fig.text(0.06, 0.97, r"(a) data and the model $\hat y = w x$", fontsize=8.5, va="top")

# (b) loss curve with tangent
ax = fig.add_axes([0.53, 0.15, 0.46, 0.72])
ws = np.linspace(0.4, 3.3, 300)
ax.plot(ws, L(ws), color=lm.INK, lw=1.7, zorder=4)
L0, m = L(w0)[0], dL(w0)
wl = np.linspace(0.55, 2.15, 2)
ax.plot(wl, L0 + m * (wl - w0), color=lm.CORAL, lw=1.3, ls=(0, (4, 2)), zorder=3)
ax.scatter([w0], [L0], s=28, color=lm.CORAL, zorder=6, edgecolor="white", lw=0.6)
for dw, c in [(0.3, lm.GREEN), (0.8, lm.BLUE)]:
    w1 = w0 + dw
    pred, act = L0 + m * dw, L(w1)[0]
    ax.plot([w1, w1], [pred, act], color=c, lw=2.2, solid_capstyle="butt", zorder=5)
    ax.scatter([w1], [act], s=18, color=c, zorder=6)
    ax.scatter([w1], [pred], s=18, facecolor="white", edgecolor=c, lw=1.1, zorder=6)
ax.text(0.45, -2.2, "turn by 0.3:\npredicted $-3.00$\nactual $-2.58$", color=lm.GREEN, fontsize=7.6, va="center")
ax.text(2.25, -2.6, "turn by 0.8:\npredicted $-8.00$\nactual $-5.01$", color=lm.BLUE, fontsize=7.6, va="center")
ax.scatter([wstar], [L(wstar)[0]], s=16, color=lm.ACCENT, zorder=6)
ax.text(wstar + 0.05, L(wstar)[0] + 0.55, "minimum", color=lm.ACCENT, fontsize=7.8, ha="center", va="bottom")
ax.text(w0 + 0.05, L0 + 0.45, r"$\mathcal{L}(1)=6$, slope $-10$", color=lm.CORAL, fontsize=7.8)
ax.text(2.85, 7.2, r"$\mathcal{L}(w)$", fontsize=9)
ax.axhline(0, color="#CCCCCC", lw=0.6, zorder=0)
ax.set_xlim(0.4, 3.3); ax.set_ylim(-5, 10)
ax.set_xticks([0.5, 1, 1.3, 1.8, 2.5, 3]); ax.set_xticklabels(["0.5", "1", "1.3", "1.8", "2.5", "3"])
ax.set_yticks([-4, 0, 4, 8])
ax.set_xlabel(r"knob setting $w$", labelpad=1); ax.set_ylabel("loss", labelpad=2)
fig.text(0.49, 0.97, r"(b) the tangent at $w=1$ as a predictor of the loss", fontsize=8.5, va="top")
lm.save(fig, __file__, "ch01_loss_knob")
