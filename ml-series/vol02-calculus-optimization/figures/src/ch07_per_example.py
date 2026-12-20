"""Each example pulls the parameters towards its own set of perfect lines; the average is the gradient."""
import numpy as np
import matplotlib.pyplot as plt
from ch07_common import (lm, XS, YS, THETA_STAR, L_STAR, PT_COLORS, grad_n, grad_lf,
                         terrain, star, start, arrow, frame, lf_grid, ptitle, C_GD)

ETA = 0.15
ETA2 = ETA
TH = np.array([2.4, 0.2])
fig = plt.figure(figsize=(lm.WIDTHS["wide"], 2.55))

# (a) data plane
ax = fig.add_axes([0.0, 0.16, 0.27, 0.72])
xx = np.linspace(-0.3, 3.3, 10)
ax.plot(xx, TH[0]*xx + TH[1], color=lm.GRAY, lw=1.2)
ax.plot(xx, THETA_STAR[0]*xx + THETA_STAR[1], color=lm.ACCENT, lw=0.8, ls=(0, (4, 2)), alpha=0.7)
for n in range(4):
    yh = TH[0]*XS[n] + TH[1]
    ax.plot([XS[n], XS[n]], [YS[n], yh], color=PT_COLORS[n], lw=1.4)
    ax.plot(XS[n], YS[n], "o", color=PT_COLORS[n], ms=5.5, mec="white", mew=0.8, zorder=5)
    ax.text(XS[n]-0.13, YS[n] + 0.1, f"$n={n+1}$", color=PT_COLORS[n], fontsize=7.5, ha="right")
ax.text(1.75, 7.3, "current\nline", color=lm.GRAY, fontsize=7.5, ha="right", va="top")
ax.text(3.35, 5.1, "best\nline", color=lm.ACCENT, fontsize=7.5, ha="right", va="top")
ax.set_xlim(-0.3, 3.4); ax.set_ylim(-0.3, 8.2)
ax.set_xlabel("$x$", labelpad=1); ax.set_ylabel("$y$", labelpad=1)
ax.set_xticks([0, 1, 2, 3]); ax.set_yticks([0, 2, 4, 6, 8])
ptitle(fig, 0.0, 0.99, "(a) four examples, four residuals")

# (b) parameter plane
wl, bl = (-0.4, 3.0), (-0.9, 2.9)
ax = fig.add_axes([0.33, 0.16, 0.31, 0.72])
W, B, Z = lf_grid(wl, bl)
levels = L_STAR + np.array([0.1, 0.3, 0.7, 1.4, 2.5, 4, 6, 9, 13])
terrain(ax, W, B, Z, levels, fill_levels=np.linspace(0, 16, 50), alpha=0.55)
ww = np.linspace(*wl, 10)
for n in range(4):
    ax.plot(ww, YS[n] - XS[n]*ww, color=PT_COLORS[n], lw=1.2, alpha=0.95, zorder=2)
# line labels, each placed where its line has room (white backing keeps them legible)
labels = [(2.95, 1.08, "right"), (0.22, 2.55, "right"), (2.38, -0.62, "left"), (1.22, 2.55, "left")]
for n, (lx, ly, ha) in enumerate(labels):
    ax.text(lx, ly, f"$\\ell_{n+1}=0$", color=PT_COLORS[n], fontsize=7.5, ha=ha, va="center", zorder=4,
            bbox=dict(fc="white", ec="none", alpha=0.8, pad=0.5))
for n in range(4):
    arrow(ax, TH, TH - ETA*grad_n(TH, n), PT_COLORS[n], lw=1.6, hw=0.22, hl=0.4, z=6)
arrow(ax, TH, TH - ETA*grad_lf(TH), C_GD, lw=2.0, hw=0.28, hl=0.45, z=7)
ax.plot([TH[0]], [TH[1]], "o", ms=3.0, color=lm.INK, zorder=9); star(ax, THETA_STAR)
ax.text(TH[0] - ETA*grad_lf(TH)[0] - 0.05, TH[1] - ETA*grad_lf(TH)[1] - 0.28, "average", color=C_GD, fontsize=7.5, ha="center", bbox=dict(fc="white", ec="none", alpha=0.75, pad=0.8), zorder=10)
ax.set_xlim(*wl); ax.set_ylim(*bl); ax.set_aspect("equal")
ax.set_xlabel("slope $w$", labelpad=1); ax.set_ylabel("intercept $b$", labelpad=1)
ax.set_xticks([0, 1, 2, 3]); ax.set_yticks([0, 1, 2])
frame(ax)
# zoom box
z = 0.3
ax.add_patch(plt.Rectangle(THETA_STAR - z, 2*z, 2*z, fill=False, ec=lm.INK, lw=0.6, ls=(0, (2, 1.5)), zorder=9))
ptitle(fig, 0.33, 0.99, "(b) per-example steps $-\\eta\\nabla\\ell_n$")

# (c) zoom at the optimum
ax = fig.add_axes([0.70, 0.16, 0.29, 0.72])
wl2, bl2 = (THETA_STAR[0]-z, THETA_STAR[0]+z), (THETA_STAR[1]-z, THETA_STAR[1]+z)
W, B, Z = lf_grid(wl2, bl2, n=200)
terrain(ax, W, B, Z, L_STAR + np.array([0.002, 0.01, 0.025, 0.05, 0.08, 0.12]),
        fill_levels=np.linspace(0.04, 0.25, 40), alpha=0.55)
ww = np.linspace(*wl2, 10)
for n in range(4):
    ax.plot(ww, YS[n] - XS[n]*ww, color=PT_COLORS[n], lw=1.2, alpha=0.95, zorder=2)
for n in range(4):
    arrow(ax, THETA_STAR, THETA_STAR - ETA2*grad_n(THETA_STAR, n), PT_COLORS[n], lw=1.6, hw=0.22, hl=0.4, z=6)
star(ax, THETA_STAR, s=80)
ax.text(THETA_STAR[0]+0.02, THETA_STAR[1]-0.24, "average $=\\mathbf{0}$", color=C_GD, fontsize=7.5, bbox=dict(fc="white", ec="none", alpha=0.7, pad=1))
ax.set_xlim(*wl2); ax.set_ylim(*bl2); ax.set_aspect("equal")
ax.set_xlabel("slope $w$", labelpad=1)
ax.set_xticks([1.4, 1.6, 1.8]); ax.set_yticks([0.9, 1.1, 1.3])
frame(ax, lm.INK)
ptitle(fig, 0.70, 0.99, "(c) zoom: at the best line")
lm.save(fig, __file__, "ch07_per_example")
for n in range(4): print(n, grad_n(TH, n), grad_n(THETA_STAR, n))
print(grad_lf(TH))
