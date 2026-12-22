"""Ch 4: gradient descent on a one-dimensional quadratic L = S x^2 / 2.

x_{t+1} = (1 - eta S) x_t, so the iterates shrink iff |1 - eta S| < 1, i.e.
eta S < 2. Four panels at eta S = 0.4, 1.0, 1.8, 2.1 (exact arithmetic).
Figure: ch04_quadratic.pdf.
"""
import sys, pathlib
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import lmstyle as lm

lm.setup(accent="9A6B12")
S = 1.0
cases = [(0.4, "creeps down one side"), (1.0, "lands on the bottom"),
         (1.8, "zig-zags, but shrinks"), (2.1, "zig-zags and grows")]
fig, axes = lm.figure("wide", aspect=0.30, ncols=4, sharey=True)
xs = np.linspace(-1.6, 1.6, 300)
for ax, (es, label) in zip(axes, cases):
    ax.plot(xs, 0.5 * S * xs ** 2, color=lm.GRAY, lw=1.0)
    x = 1.0
    pts = [x]
    for _ in range(8 if es != 1.0 else 1):
        x = (1 - es) * x
        pts.append(x)
    pts = np.array(pts)
    pts = pts[np.abs(pts) < 1.6]
    col = lm.CORAL if es > 2 else lm.ACCENT
    ax.plot(pts, 0.5 * S * pts ** 2, "-o", color=col, ms=3.2, lw=0.9, alpha=0.9)
    ax.plot(pts[0], 0.5 * pts[0] ** 2, "o", color=lm.INK, ms=4)
    ax.set_title(rf"$\eta S = {es}$", fontsize=9)
    ax.text(0, 1.38, label, ha="center", fontsize=7.5, color=col)
    ax.set_xticks([-1, 0, 1]); ax.set_ylim(-0.05, 1.45)
    ax.set_xlabel("$x$")
axes[0].set_ylabel(r"$\mathcal{L}(x)=\frac{1}{2}Sx^2$")
lm.save(fig, __file__, "ch04_quadratic")
