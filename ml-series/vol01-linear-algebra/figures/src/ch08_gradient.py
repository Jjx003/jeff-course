"""Chapter 8: the gradient of a quadratic form, a preview of Volume 2.

Produces
  ch08_gradient.pdf  contours of f(x) = x^T A x for the non-symmetric
                     A = [[2, 1.5], [-0.5, 1]], with (a) the true gradient
                     (A + A^T) x drawn as arrows, and (b) the tempting but
                     wrong 2 A x. Arrows are scaled down for legibility.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import lmstyle as lm
import matplotlib.pyplot as plt

lm.setup(accent="1A5276")
A = np.array([[2.0, 1.5], [-0.5, 1.0]])


def f(x1, x2):
    return A[0, 0] * x1**2 + (A[0, 1] + A[1, 0]) * x1 * x2 + A[1, 1] * x2**2


def main():
    g = np.linspace(-1.8, 1.8, 301)
    X1, X2 = np.meshgrid(g, g)
    F = f(X1, X2)
    # sample points on two contour levels
    pts = []
    S = A + A.T
    for lev, n in [(0.35, 8), (1.4, 12)]:
        # x^T S/2 x = lev  ->  parametrise via eigen-decomposition
        w, V = np.linalg.eigh(S / 2)
        t = np.linspace(0, 2 * np.pi, n, endpoint=False) + 0.2
        circ = np.stack([np.cos(t), np.sin(t)])
        P = V @ (np.sqrt(lev / w)[:, None] * circ)
        pts.append(P.T)
    P = np.vstack(pts)
    assert np.allclose(f(P[:, 0], P[:, 1]), np.repeat([0.35, 1.4], [8, 12]))
    # finite-difference check of the gradient formula
    h = 1e-6
    for p in P[:3]:
        num = np.array([(f(*(p + h * e)) - f(*(p - h * e))) / (2 * h)
                        for e in np.eye(2)])
        assert np.allclose(num, S @ p, atol=1e-6)

    fig, axes = plt.subplots(1, 2, figsize=(lm.WIDTHS["text"], 2.45),
                             gridspec_kw=dict(wspace=0.08))
    titles = [r"(a) $(\mathbf{A}+\mathbf{A}^{\mathsf{T}})\,\mathbf{x}$: correct",
              r"(b) $2\mathbf{A}\mathbf{x}$: wrong"]
    fields = [S, 2 * A]
    colors = [lm.GREEN, lm.CORAL]
    for ax, M, title, col in zip(axes, fields, titles, colors):
        ax.contourf(X1, X2, F, levels=[0, 0.5, 1.0, 2.0, 3.0, 4.5, 6.5, 9, 12],
                    cmap=lm.cmap("accent"), alpha=0.55)
        ax.contour(X1, X2, F, levels=[0.35, 1.4], colors=[lm.ACCENT], linewidths=1.0)
        G = P @ M.T
        ax.quiver(P[:, 0], P[:, 1], G[:, 0], G[:, 1], color=col, angles="xy",
                  scale_units="xy", scale=8.5, width=0.012, headwidth=3.6,
                  headlength=4.2, zorder=4)
        ax.scatter(P[:, 0], P[:, 1], s=6, color=lm.INK, zorder=5)
        ax.set_aspect("equal")
        ax.set_xlim(-1.75, 1.75); ax.set_ylim(-1.75, 1.75)
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_title(title, fontsize=8.5)
    lm.save(fig, __file__, "ch08_gradient")


if __name__ == "__main__":
    main()
