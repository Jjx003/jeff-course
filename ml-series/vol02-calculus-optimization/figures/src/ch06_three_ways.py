"""Three practical ways to respect a constraint, on the chapter's running example."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from ch06_common import lm, A, XSTAR, MUSTAR, FEAS, arrow, label, white_halo

f = lambda x: np.sum((x - A) ** 2)
grad = lambda x: 2 * (x - A)
x0 = np.array([-0.25, -0.85])

# (a) reparameterise: x = tanh(|z|) z/|z|, plain gradient descent on z
def phi(z):
    r = np.linalg.norm(z); return np.tanh(r) * z / r
def fz(z): return f(phi(z))
def gz(z, h=1e-6):
    return np.array([(fz(z + h * e) - fz(z - h * e)) / (2 * h) for e in np.eye(2)])
r0 = np.arctanh(np.linalg.norm(x0)); z = r0 * x0 / np.linalg.norm(x0)
pa = [phi(z)]
for _ in range(40):
    z = z - 0.12 * gz(z); pa.append(phi(z))
pa = np.array(pa)
print("reparam final", pa[-1], "dist to x*", np.linalg.norm(pa[-1] - XSTAR), "|x|", np.linalg.norm(pa[-1]))

# (b) projected gradient descent
proj = lambda x: x / max(1.0, np.linalg.norm(x))
# start on the far side of the circle so the slide along the edge is visible
x0b = np.array([-0.35, 1.0]); x0b = x0b / np.linalg.norm(x0b)
pb = [x0b]; gsteps = []
x = x0b.copy()
for _ in range(14):
    y_ = x - 0.1 * grad(x); gsteps.append((x, y_)); x = proj(y_); pb.append(x)
pb = np.array(pb)
print("pgd final", pb[-1], "dist", np.linalg.norm(pb[-1] - XSTAR))

fig, axes = plt.subplots(1, 3, figsize=(lm.WIDTHS["wide"], 2.4))
g = np.linspace(-1.4, 2.4, 300)
GX, GY = np.meshgrid(g, g)
F = (GX - A[0]) ** 2 + (GY - A[1]) ** 2
for ax in axes:
    ax.add_patch(Circle((0, 0), 1, facecolor=FEAS, edgecolor=lm.GREEN, lw=1.2, zorder=1))
    ax.contour(GX, GY, F, levels=[0.3, 1.0, 1.53, 2.5, 3.8, 5.4, 7.3], colors=[lm.ACCENT],
               linewidths=0.5, alpha=0.4, zorder=2)
    ax.plot(*A, marker="*", color=lm.INK, ms=7, zorder=6)
    ax.plot(*XSTAR, "o", color=lm.GOLD, mec="white", ms=6.5, zorder=7)
    ax.set_xlim(-1.25, 2.3); ax.set_ylim(-1.38, 1.3); ax.set_aspect("equal"); ax.axis("off")

ax = axes[0]
ax.plot(pa[:, 0], pa[:, 1], "-o", color=lm.CORAL, ms=2.2, lw=1.0, zorder=5)
white_halo(label(ax, (0.5, -1.25), r"$\mathbf{x}=\tanh(\|\mathbf{z}\|)\,\mathbf{z}/\|\mathbf{z}\|$", size=7.3))
ax.set_title("(a) reparameterise", fontsize=8.5, loc="left")
ax = axes[1]
for (s, e) in gsteps[:6]:
    ax.plot(*np.c_[s, e], color=lm.GRAY, lw=0.9, ls="--", zorder=4)
    ax.plot(*e, "o", color=lm.GRAY, ms=2.0, zorder=4)
    if np.linalg.norm(e) > 1:
        ax.plot(*np.c_[e, proj(e)], color=lm.PURPLE, lw=1.1, ls=":", zorder=4)
ax.plot(pb[:, 0], pb[:, 1], "-o", color=lm.CORAL, ms=2.4, lw=1.0, zorder=5)
white_halo(label(ax, (0.55, -1.25), "step, then snap back", size=7.3))
ax.set_title("(b) project", fontsize=8.5, loc="left")
ax = axes[2]
rho = np.linspace(0, 12, 400)
path = A[None, :] / (1 + rho[:, None])
ax.plot(path[:, 0], path[:, 1], color=lm.CORAL, lw=1.2, zorder=5)
for r_, txt, dx, dy in [(0.0, r"$\rho=0$", 0.0, 0.25), (0.5, r"$\rho=0.5$", 0.12, -0.25),
                        (MUSTAR, r"$\rho=\mu^*$", -0.05, 0.3), (3.0, r"$\rho=3$", -0.3, -0.22)]:
    p = A / (1 + r_)
    ax.plot(*p, "o", color=lm.CORAL, ms=3, zorder=6)
    white_halo(label(ax, p + np.array([dx, dy]), txt, size=7))
white_halo(label(ax, (0.55, -1.25), r"minimise $f+\rho\,\|\mathbf{x}\|^2$", size=7.3))
ax.set_title("(c) penalise", fontsize=8.5, loc="left")
lm.save(fig, __file__, "ch06_three_ways")
