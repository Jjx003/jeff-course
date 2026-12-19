"""Chapter 5, Section 1: the first gradient-descent steps, and how far to trust the tangent."""
import numpy as np
import matplotlib.pyplot as plt
from ch05_common import (lm, C_GD, grad_lf, loss_lf, gd, terrain, star, start, arrow,
                         frame, lf_grid, L_STAR, THETA_STAR, H_LF)

fig = plt.figure(figsize=(lm.WIDTHS["text"], 2.25))
# (a) the first steps with eta = 0.1
ax = fig.add_axes([0.0, 0.16, 0.40, 0.72])
W, B, Z = lf_grid((-0.3, 2.3), (-0.3, 2.3))
terrain(ax, W, B, Z, L_STAR + np.array([0.1, 0.4, 1, 2, 4, 7, 11, 16]),
        fill_levels=np.linspace(0, 25, 50))
P = gd(grad_lf, [0, 0], 0.05, 15)
for k in range(len(P) - 1):
    arrow(ax, P[k], P[k + 1], C_GD, lw=1.0, hw=0.18, hl=0.32)
ax.plot(P[:, 0], P[:, 1], "o", ms=2.2, color=C_GD, mew=0, zorder=7)
start(ax, P[0]); star(ax, THETA_STAR)
ax.text(0.1, -0.2, "line A", fontsize=7.5, color=lm.INK)
ax.set_xlim(-0.3, 2.3); ax.set_ylim(-0.3, 2.3); ax.set_aspect("equal")
ax.set_xticks([0, 1, 2]); ax.set_yticks([0, 1, 2])
ax.set_xlabel("slope $w$", labelpad=1); ax.set_ylabel("intercept $b$", labelpad=1)
frame(ax)
fig.text(0.0, 0.99, r"(a) fifteen steps, $\eta = 0.05$", fontsize=8.5, va="top")
# (b) the loss along the first step direction
ax = fig.add_axes([0.55, 0.16, 0.44, 0.72])
g = grad_lf(np.zeros(2)); gg = g @ g; gHg = g @ H_LF @ g
t = np.linspace(0, 0.3, 300)
true = loss_lf(-t*g[0], -t*g[1])
tang = 15.5 - gg*t
tbest = gg/gHg; tzero = 2*tbest
ax.axvspan(0, tzero, color=lm.GREEN, alpha=0.08, lw=0)
ax.plot(t, tang, color=lm.GRAY, lw=1.1, ls=(0, (4, 2)))
ax.plot(t, true, color=C_GD, lw=1.8)
ax.axhline(15.5, color="#BBBBBB", lw=0.5, zorder=0)
ax.plot([tbest], [loss_lf(-tbest*g[0], -tbest*g[1])], "o", ms=3.5, color=C_GD)
ax.set_xlim(0, 0.3); ax.set_ylim(-5, 40)
ax.set_xlabel(r"step length $t$ along $-\nabla\mathcal{L}$", labelpad=1)
ax.set_ylabel(r"loss after the step", labelpad=1)
lm.annotate(ax, "tangent's\nprediction", xy=(0.03, 15.5 - gg*0.03), xytext=(0.075, 22), color=lm.GRAY)
ax.text(0.262, 33, "actual\nloss", color=C_GD, fontsize=8, ha="center")
ax.text(tzero/2, 36.5, "steps that help", color=lm.GREEN, fontsize=7.5, ha="center")
ax.text(tbest, 3.2, "best", fontsize=7.5, ha="center", color=C_GD)
fig.text(0.50, 0.99, "(b) trust the tangent only so far", fontsize=8.5, va="top")
print("tbest", tbest, "tzero", tzero)
lm.save(fig, __file__, "ch05_first_steps")
