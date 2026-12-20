"""Chapter 5: lifting data into more dimensions.
  ch05_lift          (a) two rings that no line separates; (b) the same points
                     lifted to (x1, x2, x1^2 + x2^2), where a flat plane
                     separates them; (c) the plane seen back in the original
                     plane is a circle.
  ch05_rbf_features  the first few features of the (one-dimensional) RBF
                     kernel's infinite feature map,
                     phi_k(x) = exp(-x^2/2) x^k / sqrt(k!),
                     and a check that their dot product rebuilds the kernel.
Data are synthetic (seeded)."""
import sys, pathlib, math
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib.pyplot as plt
import lmstyle as lm

lm.setup(accent="A93226")
NEG, POS = lm.BLUE, lm.CORAL


def rings(rng, n_in=45, n_out=70):
    t = rng.uniform(0, 2 * np.pi, n_in); r = rng.normal(0.5, 0.12, n_in)
    A = np.c_[r * np.cos(t), r * np.sin(t)]
    t = rng.uniform(0, 2 * np.pi, n_out); r = rng.normal(1.35, 0.13, n_out)
    B = np.c_[r * np.cos(t), r * np.sin(t)]
    return A, B


def fig_lift():
    rng = np.random.default_rng(2)
    A, B = rings(rng)   # A: class +1 (inner), B: class -1 (outer)
    cut = 0.85          # plane z = cut, i.e. the circle r = sqrt(cut)
    fig = plt.figure(figsize=(lm.WIDTHS["wide"], 2.35))
    ax1 = fig.add_axes([0.0, 0.08, 0.27, 0.8])
    ax2 = fig.add_axes([0.28, -0.04, 0.42, 1.08], projection="3d")
    ax3 = fig.add_axes([0.73, 0.08, 0.27, 0.8])
    lim = 1.95
    for ax in (ax1, ax3):
        ax.scatter(B[:, 0], B[:, 1], s=10, color=NEG, edgecolor="white", lw=0.4, zorder=3)
        ax.scatter(A[:, 0], A[:, 1], s=10, color=POS, edgecolor="white", lw=0.4, zorder=3)
        ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_aspect("equal")
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_xlabel("$x_1$", labelpad=2); ax.set_ylabel("$x_2$", labelpad=2)
    # (a) a few failed lines
    xs = np.linspace(-lim, lim, 2)
    for ang, off in ((0.3, 0.2), (1.2, -0.35), (2.3, 0.55)):
        n = np.array([np.cos(ang), np.sin(ang)])
        ax1.plot(xs, (off - n[0] * xs) / n[1], color=lm.GRAY, lw=0.9, ls="--", zorder=1)
    ax1.set_title("(a) no line will do", fontsize=8.5, loc="left")
    # (c) the circle
    th = np.linspace(0, 2 * np.pi, 300)
    rr = np.sqrt(cut)
    ax3.fill(rr * np.cos(th), rr * np.sin(th), color=POS, alpha=0.10, lw=0, zorder=0)
    ax3.plot(rr * np.cos(th), rr * np.sin(th), color=lm.INK, lw=1.5, zorder=2)
    ax3.set_title("(c) the plane, seen from above", fontsize=8.5, loc="left")
    lm.annotate(ax3, "$x_1^2 + x_2^2 = %.2f$" % cut, (rr * np.cos(-0.6), rr * np.sin(-0.6)),
                (0.15, -1.85), color=lm.INK)
    # (b) 3D lift
    ax = ax2
    ax.set_proj_type("ortho")
    ax.view_init(elev=18, azim=-58)
    g = np.linspace(-1.8, 1.8, 2)
    P1, P2 = np.meshgrid(g, g)
    ax.plot_surface(P1, P2, cut + 0 * P1, color=lm.GOLD, alpha=0.22, lw=0, shade=False)
    edge = np.array([[-1.8, -1.8], [1.8, -1.8], [1.8, 1.8], [-1.8, 1.8], [-1.8, -1.8]])
    ax.plot(edge[:, 0], edge[:, 1], cut, color=lm.WARN, lw=0.7)
    zA = (A ** 2).sum(1); zB = (B ** 2).sum(1)
    ax.scatter(B[:, 0], B[:, 1], zB, s=7, color=NEG, depthshade=False)
    ax.scatter(A[:, 0], A[:, 1], zA, s=7, color=POS, depthshade=False)
    # the bowl z = x1^2 + x2^2, drawn faintly as rings
    for r in (0.5, 1.0, 1.35, 1.7):
        ax.plot(r * np.cos(th), r * np.sin(th), r * r + 0 * th, color="#BBBBBB", lw=0.5)
    ax.set_xlim(-1.8, 1.8); ax.set_ylim(-1.8, 1.8); ax.set_zlim(0, 3.0)
    ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([0, 1, 2, 3])
    ax.tick_params(axis="z", labelsize=6.5, pad=0)
    ax.set_xlabel("$x_1$", labelpad=-12); ax.set_ylabel("$x_2$", labelpad=-12)
    for a in (ax.xaxis, ax.yaxis, ax.zaxis):
        a.pane.set_facecolor((1, 1, 1, 0)); a.pane.set_edgecolor("#DDDDDD")
        a._axinfo["grid"]["color"] = (0.9, 0.9, 0.9, 1)
    ax.set_box_aspect((1, 1, 0.8))
    fig.text(0.31, 0.9, "(b) lift: add $x_1^2 + x_2^2$ as a third coordinate",
             fontsize=8.5, ha="left")
    fig.text(0.29, 0.56, "a flat plane\nseparates them", fontsize=7.5, color=lm.WARN, ha="left")
    lm.save(fig, __file__, "ch05_lift")


def fig_rbf_features():
    x = np.linspace(-3.2, 3.2, 400)
    fig, ax = lm.figure("margin", aspect=1.0)
    cols = [lm.ACCENT, lm.CORAL, lm.GOLD, lm.GREEN, lm.BLUE, lm.PURPLE]
    for k, c in enumerate(cols):
        ax.plot(x, np.exp(-x ** 2 / 2) * x ** k / math.sqrt(math.factorial(k)), color=c, lw=1.1)
        print(k)
    ax.text(0.0, 1.06, "$k{=}0$", color=cols[0], fontsize=7, ha="center")
    ax.text(1.05, 0.70, "$1$", color=cols[1], fontsize=7)
    ax.text(1.75, 0.55, "$2$", color=cols[2], fontsize=7)
    ax.text(2.45, 0.53, "$5$", color=cols[5], fontsize=7)
    ax.set_xlim(-3.2, 3.2); ax.set_ylim(-0.75, 1.18)
    ax.set_xticks([-3, 0, 3]); ax.set_yticks([0, 1])
    ax.tick_params(labelsize=6.5)
    ax.set_xlabel("$x$", fontsize=8, labelpad=1)
    # numerical check of the series
    xa, za = 0.7, -1.1
    s = sum(np.exp(-xa ** 2 / 2) * xa ** k / math.sqrt(math.factorial(k)) *
            np.exp(-za ** 2 / 2) * za ** k / math.sqrt(math.factorial(k)) for k in range(30))
    print("series:", s, " kernel:", np.exp(-(xa - za) ** 2 / 2))
    lm.save(fig, __file__, "ch05_rbf_features")


if __name__ == "__main__":
    fig_lift()
    fig_rbf_features()
