"""Chapter 2: least squares as projection, for a three-point dataset.
(a) data space: three points (0,1), (1,0), (2,3) and their least-squares line.
(b) observation space R^3: y, the plane spanned by the columns of X, the
    projection y_hat and the residual r, which meets the plane at a right angle."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import lmstyle as lm
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from mpl_toolkits.mplot3d import proj3d
from matplotlib.patches import FancyArrowPatch

lm.setup(accent="A93226")

xs = np.array([0., 1., 2.])
y = np.array([1., 0., 3.])
X = np.c_[np.ones(3), xs]
w = np.linalg.solve(X.T @ X, X.T @ y)       # (1/3, 1)
yhat = X @ w
r = y - yhat
print("w", w, "yhat", yhat, "r", r, "X^T r", X.T @ r)


class Arrow3D(FancyArrowPatch):
    def __init__(self, a, b, **kw):
        super().__init__((0, 0), (0, 0), **kw)
        self._a, self._b = a, b

    def do_3d_projection(self, renderer=None):
        xs3, ys3, zs3 = zip(self._a, self._b)
        xs2, ys2, zs2 = proj3d.proj_transform(xs3, ys3, zs3, self.axes.M)
        self.set_positions((xs2[0], ys2[0]), (xs2[1], ys2[1]))
        return np.min(zs2)


def arrow(ax, a, b, color, lw=1.8, ms=11):
    ax.add_artist(Arrow3D(a, b, arrowstyle="-|>", mutation_scale=ms, lw=lw, color=color,
                          shrinkA=0, shrinkB=0))


fig = plt.figure(figsize=(lm.WIDTHS["wide"], 2.95))
# ---------- (a) data space
ax = fig.add_axes([0.06, 0.16, 0.33, 0.74])
xx = np.linspace(-0.4, 2.4, 10)
ax.plot(xx, w[0] + w[1] * xx, color=lm.ACCENT, lw=1.8)
for xi, yi, yh, c in zip(xs, y, yhat, [lm.BLUE] * 3):
    ax.plot([xi, xi], [yh, yi], color=lm.INK, lw=0.9)
ax.scatter(xs, y, s=30, color=lm.BLUE, zorder=5, edgecolor="white", lw=0.6)
ax.scatter(xs, yhat, s=16, facecolor="white", edgecolor=lm.ACCENT, zorder=5, lw=1)
for i, (xi, yi) in enumerate(zip(xs, y)):
    ax.text(xi - 0.1, yi + (0.14 if yi >= yhat[i] else -0.3), f"$y_{i+1}={yi:.0f}$", fontsize=8, ha="center")
ax.text(1.45, 1.25, r"$\hat y = \frac{1}{3} + x$", color=lm.ACCENT, fontsize=9)
ax.set_xlim(-0.4, 2.4); ax.set_ylim(-0.5, 3.6)
ax.set_xticks([0, 1, 2]); ax.set_yticks([0, 1, 2, 3])
ax.set_xlabel("$x$"); ax.set_ylabel("$y$")
ax.set_title("(a) data space: 3 points, 1 line", loc="left", fontsize=9)

# ---------- (b) observation space
ax3 = fig.add_axes([0.40, -0.02, 0.62, 1.04], projection="3d")
ax3.set_proj_type("ortho")
c1, c2 = X[:, 0], X[:, 1]
# a patch of the plane span{c1, c2}: s*c1 + t*c2
S = np.array([[-0.15, -0.15], [1.05, -0.15], [1.05, 1.3], [-0.15, 1.3]])
P = np.array([s * c1 + t * c2 for s, t in S])
plane = Poly3DCollection([P], facecolor=lm.ACCENT, alpha=0.10, edgecolor=lm.ACCENT, lw=0.6)
ax3.add_collection3d(plane)
# grid lines on the plane
for s in np.linspace(-0.15, 1.05, 5):
    Q = np.array([s * c1 + t * c2 for t in (-0.15, 1.3)])
    ax3.plot(*Q.T, color=lm.ACCENT, lw=0.3, alpha=0.35)
for t in np.linspace(-0.15, 1.3, 5):
    Q = np.array([s * c1 + t * c2 for s in (-0.15, 1.05)])
    ax3.plot(*Q.T, color=lm.ACCENT, lw=0.3, alpha=0.35)
O = np.zeros(3)
arrow(ax3, O, c1, lm.GRAY, lw=1.3, ms=9)
arrow(ax3, O, c2, lm.GRAY, lw=1.3, ms=9)
arrow(ax3, O, yhat, lm.ACCENT, lw=1.9)
arrow(ax3, O, y, lm.BLUE, lw=1.9)
arrow(ax3, yhat, y, lm.GOLD, lw=1.6, ms=9)
# right-angle marker at yhat
u = -yhat / np.linalg.norm(yhat) * 0.22
v = r / np.linalg.norm(r) * 0.22
sq = np.array([yhat + u, yhat + u + v, yhat + v])
ax3.plot(*sq.T, color=lm.INK, lw=0.8)
ax3.text(*(c1 + np.array([0.08, -0.05, -0.32])), r"$\mathbf{1}$", fontsize=9, color="#555")
ax3.text(*(c2 + np.array([0.0, -0.10, 0.02])), r"$\mathbf{x}$", fontsize=9.5, color="#555", ha="right")
ax3.text(*(y + np.array([0.0, 0.0, 0.12])), r"$\mathbf{y}=(1,0,3)$", fontsize=9, color=lm.BLUE, ha="center")
ax3.text(*(yhat + np.array([0.15, 0.25, -0.55])), r"$\hat{\mathbf{y}}=\mathbf{X}\mathbf{w}$", fontsize=9, color=lm.ACCENT)
mid = (y + yhat) / 2
ax3.text(*(mid + np.array([0.1, 0.0, 0.12])), r"$\mathbf{r}$", fontsize=9.5, color="#9A6E0E")
ax3.text(*(P[1] + np.array([0.0, -0.15, -0.65])), "column space of $\\mathbf{X}$", fontsize=8,
         color=lm.ACCENT)
ax3.set_xlim(0, 2.2); ax3.set_ylim(-0.4, 2.6); ax3.set_zlim(0, 3.2)
ax3.set_box_aspect((2.2, 3.0, 3.2))
ax3.set_xlabel("$y_1$", labelpad=-7); ax3.set_ylabel("$y_2$", labelpad=-10); ax3.set_zlabel("$y_3$", labelpad=-10)
ax3.set_xticks([0, 1, 2]); ax3.set_yticks([0, 1, 2]); ax3.set_zticks([0, 1, 2, 3])
ax3.tick_params(labelsize=6.5, pad=-3)
for a in (ax3.xaxis, ax3.yaxis, ax3.zaxis):
    a.pane.set_facecolor((1, 1, 1, 0)); a.pane.set_edgecolor("#dddddd")
    a._axinfo["grid"]["color"] = (0.9, 0.9, 0.9, 1)
    a._axinfo["grid"]["linewidth"] = 0.4
ax3.view_init(elev=26, azim=-12)
for a in (ax3.xaxis, ax3.yaxis, ax3.zaxis):
    a.set_rotate_label(False)
fig.text(0.43, 0.93, "(b) observation space $\\mathbb{R}^3$: 1 point, 1 plane", fontsize=9)
lm.save(fig, __file__, "ch02_projection")
