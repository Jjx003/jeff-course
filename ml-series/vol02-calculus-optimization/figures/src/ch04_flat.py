"""Chapter 4 opener: three flat spots that the gradient cannot tell apart."""
import numpy as np
import matplotlib.pyplot as plt
from ch04_common import lm, TERRAIN, bare3d

R0 = 1.25

def sector(t0, t1, n=24):
    r = np.linspace(0, R0, 30); t = np.linspace(t0, t1, n)
    R, T = np.meshgrid(r, t)
    return R*np.cos(T), R*np.sin(T)

def surf(ax, X, Y, Z, z):
    ax.plot_surface(X, Y, Z, cmap=TERRAIN, rstride=1, cstride=1, lw=0.1,
                    edgecolor=(1, 1, 1, 0.3), vmin=-2.4, vmax=2.0, zorder=z)

def plane(ax, z):
    s = np.linspace(-0.8, 0.8, 2)
    PX, PY = np.meshgrid(s, s)
    ax.plot_surface(PX, PY, 0*PX, color=lm.GOLD, alpha=0.55, lw=0, zorder=z, shade=False)
    ax.plot([-0.8, 0.8, 0.8, -0.8, -0.8], [-0.8, -0.8, 0.8, 0.8, -0.8],
            [0]*5, color=lm.WARN, lw=0.6, alpha=0.9, zorder=z + 0.1)

def main():
    fig = plt.figure(figsize=(lm.WIDTHS["wide"], 2.2))
    w = 1/3
    titles = ["(a) bottom of a bowl", "(b) top of a dome", "(c) mountain pass (saddle)"]
    formulas = ["$f=x^2+y^2$", "$f=-x^2-y^2$", "$f=x^2-y^2$"]
    for i in range(3):
        ax = fig.add_axes([i*w - 0.03, 0.10, w + 0.06, 0.86], projection="3d")
        ax.computed_zorder = False
        if i == 0:
            plane(ax, 1)
            X, Y = sector(0, 2*np.pi, 90); surf(ax, X, Y, X**2 + Y**2, 2)
        elif i == 1:
            X, Y = sector(0, 2*np.pi, 90); surf(ax, X, Y, -(X**2 + Y**2), 1)
            plane(ax, 2)
        else:
            # pieces below the plane first, then the plane, then the pieces above
            for t0 in (np.pi/4, 5*np.pi/4):
                X, Y = sector(t0, t0 + np.pi/2); surf(ax, X, Y, X**2 - Y**2, 1)
            plane(ax, 2)
            for t0 in (-np.pi/4, 3*np.pi/4):
                X, Y = sector(t0, t0 + np.pi/2); surf(ax, X, Y, X**2 - Y**2, 3)
        ax.scatter([0], [0], [0.02], s=14, color=lm.CORAL, depthshade=False, zorder=10)
        bare3d(ax)
        ax.set_xlim(-R0, R0); ax.set_ylim(-R0, R0); ax.set_zlim(-1.7, 1.7)
        ax.view_init(elev=20, azim=-58)
        ax.set_box_aspect((1, 1, 0.85), zoom=1.25)
        fig.text(i*w + 0.02, 0.98, titles[i], fontsize=8.5, va="top")
        fig.text(i*w + w/2, 0.04, formulas[i] + r",$\quad\nabla f(0,0)=\mathbf{0}$",
                 fontsize=8, ha="center", color=lm.INK)
    lm.save(fig, __file__, "ch04_flat_spots")

if __name__ == "__main__":
    main()
