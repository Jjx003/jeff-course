"""Chapter 5, Section 4: backtracking (Armijo) line search and exact line search."""
import numpy as np
import matplotlib.pyplot as plt
from ch05_common import (lm, C_GD, grad_lf, loss_lf, terrain, star, start, frame,
                         lf_grid, L_STAR, THETA_STAR, H_LF)

fig = plt.figure(figsize=(lm.WIDTHS["text"], 2.3))
# (a) Armijo backtracking along the first gradient step from line A
ax = fig.add_axes([0.08, 0.17, 0.40, 0.70])
g = grad_lf(np.zeros(2)); gg = g @ g; gHg = g @ H_LF @ g
c = 0.3
t = np.linspace(0, 0.32, 400)
phi = loss_lf(-t*g[0], -t*g[1])
tacc = 2*(1 - c)*gg/gHg
ax.axvspan(0, tacc, color=lm.GREEN, alpha=0.08, lw=0)
ax.plot(t, 15.5 - gg*t, color=lm.GRAY, lw=1.0, ls=(0, (4, 2)))
ax.plot(t, 15.5 - c*gg*t, color=lm.GREEN, lw=1.1)
ax.plot(t, phi, color=C_GD, lw=1.8)
trials = [0.3, 0.15]
for k, tt in enumerate(trials):
    v = loss_lf(-tt*g[0], -tt*g[1])
    ok = v <= 15.5 - c*gg*tt
    ax.plot([tt], [v], "o" if ok else "X", ms=5 if ok else 6, color=lm.GREEN if ok else C_GD,
            mec="white", mew=0.6, zorder=6)
    if ok:
        ax.text(tt + 0.002, -4.0, f"try $t={tt:g}$:\naccept", fontsize=7.2, color=lm.INK,
                ha="left", va="top")
    else:
        ax.text(tt - 0.012, v + 1.0, f"try $t={tt:g}$: reject", fontsize=7.2, color=lm.INK, ha="right")
ax.set_xlim(0, 0.32); ax.set_ylim(-12, 42)
ax.set_xlabel(r"step length $t$", labelpad=1)
ax.set_ylabel("loss after the step", labelpad=1)
ax.text(0.31, 6.0, "sufficient-\ndecrease line", color=lm.GREEN, fontsize=7.2, ha="right")
lm.annotate(ax, "tangent", xy=(0.025, 15.5 - gg*0.025), xytext=(0.05, 25), color=lm.GRAY)
print("t accept limit", tacc, "loss at 0.15", loss_lf(-0.15*g[0], -0.15*g[1]), "armijo rhs", 15.5 - c*gg*0.15)
fig.text(0.0, 0.99, "(a) backtracking: halve until it's good enough", fontsize=8.5, va="top")

# (b) exact line search path, right angles
ax = fig.add_axes([0.60, 0.17, 0.39, 0.70])
W, B, Z = lf_grid((0.4, 2.2), (0.7, 3.3))
levels = L_STAR + np.array([0.02, 0.08, 0.2, 0.4, 0.7, 1.1, 1.6])
terrain(ax, W, B, Z, levels, fill_levels=np.linspace(0, 25, 60))
lam, V = np.linalg.eigh(H_LF); V = V*np.sign(V[0, :])
th = THETA_STAR + 1.2*(-V[:, 0]/lam[0] + V[:, 1]/lam[1])   # a worst-case start (equal gradient components)
P = [th.copy()]
for _ in range(25):
    gr = grad_lf(th); tt = (gr @ gr)/(gr @ H_LF @ gr); th = th - tt*gr; P.append(th.copy())
P = np.array(P)
ax.plot(P[:, 0], P[:, 1], "-", color=C_GD, lw=1.0, zorder=5)
ax.plot(P[:, 0], P[:, 1], "o", color=C_GD, ms=2.4, mec="white", mew=0.4, zorder=6)
# right-angle marks at the first few corners
for k in range(1, 4):
    a = P[k - 1] - P[k]; b = P[k + 1] - P[k]
    a = 0.05*a/np.linalg.norm(a); b = 0.05*b/np.linalg.norm(b)
    q = np.array([P[k] + a, P[k] + a + b, P[k] + b])
    ax.plot(q[:, 0], q[:, 1], color=lm.INK, lw=0.6, zorder=7)
start(ax, P[0]); star(ax, THETA_STAR)
ax.set_xlim(0.5, 2.1); ax.set_ylim(0.85, 3.15); ax.set_aspect("equal")
ax.set_xticks([1, 2]); ax.set_yticks([1, 2, 3])
ax.set_xlabel("slope $w$", labelpad=1); ax.set_ylabel("intercept $b$", labelpad=1)
frame(ax)
fig.text(0.55, 0.99, "(b) exact line search: right angles", fontsize=8.5, va="top")
gaps = loss_lf(P[:, 0], P[:, 1]) - L_STAR
print("ratios", gaps[1:6]/gaps[:5], "kantorovich", ((14.1292-1)/(15.1292))**2)
lm.save(fig, __file__, "ch05_linesearch")
