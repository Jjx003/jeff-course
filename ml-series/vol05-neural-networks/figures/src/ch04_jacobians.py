"""Chapter 4: what the Jacobians of everyday tensor operations look like,
and why reverse mode never builds them.
 - ch04_jacobians: exact Jacobians (computed entry by entry from the
   formulas, then checked against finite differences) of
   (a) elementwise tanh on a vector of 8 entries,
   (b) the matrix product Y = XW with respect to W (X is 4x3, W is 3x3;
       rows of the Jacobian index Y entries row by row, columns index W),
   (c) softmax on a vector of 6 entries,
   (d) adding a bias b (3 entries) to every row of a 4x3 matrix.
   Zero entries are white. Below each, the vector-Jacobian product that an
   autodiff engine computes instead."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import lmstyle as lm
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

lm.setup(accent="283593")
rng = np.random.default_rng(4)


def numjac(f, x, h=1e-6):
    y0 = f(x); J = np.zeros((y0.size, x.size))
    for i in range(x.size):
        e = np.zeros(x.size); e[i] = h
        J[:, i] = (f((x.ravel() + e).reshape(x.shape)) - f((x.ravel() - e).reshape(x.shape))).ravel() / (2 * h)
    return J


# (a) tanh
a = rng.normal(0, 1, 8)
Ja = np.diag(1 - np.tanh(a) ** 2)
# (b) Y = X W, wrt W
X = rng.normal(0, 1, (4, 3)); W = rng.normal(0, 1, (3, 3))
Jb = np.zeros((12, 9))
for n in range(4):
    for j in range(3):
        for i in range(3):
            Jb[n * 3 + j, i * 3 + j] = X[n, i]
# (c) softmax
z = rng.normal(0, 1, 6); s = np.exp(z) / np.exp(z).sum()
Jc = np.diag(s) - np.outer(s, s)
# (d) bias broadcast
Jd = np.tile(np.eye(3), (4, 1))
# check all four against finite differences
for J, f, x in [(Ja, np.tanh, a), (Jb, lambda w: X @ w, W),
                (Jc, lambda z: np.exp(z) / np.exp(z).sum(), z),
                (Jd, lambda b: np.zeros((4, 3)) + b, np.zeros(3))]:
    assert np.allclose(J, numjac(f, x), atol=1e-8)
print("all Jacobians match finite differences")

panels = [(Ja, "(a) elementwise tanh", r"$\bar{\mathbf{a}} = \bar{\mathbf{h}} \odot (1-\mathbf{h}^2)$"),
          (Jb, r"(b) $\mathbf{Y}=\mathbf{X}\mathbf{W}$, w.r.t. $\mathbf{W}$", r"$\bar{\mathbf{W}} = \mathbf{X}^{\mathsf{T}}\bar{\mathbf{Y}}$"),
          (Jc, "(c) softmax", r"$\bar{\mathbf{z}} = \mathbf{s}\odot(\bar{\mathbf{s}} - \bar{\mathbf{s}}^{\mathsf{T}}\mathbf{s})$"),
          (Jd, "(d) add a bias to each row", r"$\bar{b}_j = \sum_n \bar{Y}_{nj}$")]
cmap = lm.cmap("diverging")
FH = 2.75
fig = plt.figure(figsize=(lm.WIDTHS["wide"], FH))
cell = 0.023                       # width of one cell, as a fraction of the figure width
x0 = 0.005
gaps = [0.10, 0.075, 0.115]
top = 0.86
for k, (J, title, vjp) in enumerate(panels):
    r, c = J.shape
    hfrac = r * cell * (lm.WIDTHS["wide"] / FH)
    ax = fig.add_axes([x0, top - hfrac, c * cell, hfrac])
    vmax = np.abs(J).max()
    M = np.ma.masked_where(np.abs(J) < 1e-12, J)
    ax.imshow(M, cmap=cmap, norm=TwoSlopeNorm(0, -vmax, vmax), aspect="equal")
    ax.set_xticks(np.arange(-0.5, c, 1), minor=True); ax.set_yticks(np.arange(-0.5, r, 1), minor=True)
    ax.grid(which="minor", color="#E2E2E2", lw=0.4)
    ax.tick_params(which="both", length=0); ax.set_xticks([]); ax.set_yticks([])
    for sp_ in ax.spines.values():
        sp_.set_color("#BBBBBB"); sp_.set_linewidth(0.6); sp_.set_visible(True)
    fig.text(x0, top + 0.035, title, fontsize=8, ha="left", va="bottom")
    nz = int(np.sum(np.abs(J) > 1e-12))
    fig.text(x0 + c * cell / 2, top - hfrac - 0.03, f"{r}×{c} = {r*c} entries, {nz} nonzero",
             fontsize=7, ha="center", va="top", color=lm.GRAY)
    fig.text(x0 + c * cell / 2, top - hfrac - 0.14, "VJP: " + vjp, fontsize=8, ha="center", va="top", color=lm.ACCENT)
    if k < 3:
        x0 += c * cell + gaps[k]
lm.save(fig, __file__, "ch04_jacobians")
