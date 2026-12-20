"""Chapter 1: (a) 2^x, e^x, 3^x near x = 0 with their tangent slopes
ln 2, 1, ln 3; (b) e^x and ln x as mirror images across y = x, with the
slope triangle at (1, e) flipping into the one at (e, 1)."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import lmstyle as lm
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon

lm.setup(accent="6C3483")
fig = plt.figure(figsize=(lm.WIDTHS["wide"], 2.85))

# (a)
ax = fig.add_axes([0.06, 0.13, 0.38, 0.75])
xs = np.linspace(-1.6, 1.25, 300)
for b, c, lab in [(2, lm.BLUE, r"$2^x$"), (np.e, lm.ACCENT, r"$e^x$"), (3, lm.CORAL, r"$3^x$")]:
    ax.plot(xs, b ** xs, color=c, lw=1.7 if b == np.e else 1.3, zorder=4)
    k = np.log(b)
    xl = np.array([-1.6, 1.25])
    ax.plot(xl, 1 + k * xl, color=c, lw=0.9, ls=(0, (3, 2)), alpha=0.9, zorder=3)
ax.text(1.27, 2 ** 1.25, r"$2^x$", color=lm.BLUE, fontsize=8.5, va="center")
ax.text(1.27, np.e ** 1.25 + 0.05, r"$e^x$", color=lm.ACCENT, fontsize=8.5, va="center")
ax.text(1.27, 3 ** 1.25 + 0.1, r"$3^x$", color=lm.CORAL, fontsize=8.5, va="center")
ax.text(-1.55, 3.65, "slopes of the dashed tangents at 0:", fontsize=7.6)
ax.text(-1.55, 3.30, r"$2^x$: 0.693", color=lm.BLUE, fontsize=7.6)
ax.text(-1.55, 2.98, r"$e^x$: exactly 1", color=lm.ACCENT, fontsize=7.6)
ax.text(-1.55, 2.66, r"$3^x$: 1.099", color=lm.CORAL, fontsize=7.6)
ax.scatter([0], [1], s=20, color=lm.INK, zorder=6)
ax.set_xlim(-1.6, 1.45); ax.set_ylim(-0.3, 4.0)
ax.set_xticks([-1, 0, 1]); ax.set_yticks([0, 1, 2, 3, 4])
ax.set_xlabel(r"$x$", labelpad=1)
fig.text(0.06, 0.97, r"(a) only one base has slope 1 at $x=0$", fontsize=8.5, va="top")

# (b)
ax = fig.add_axes([0.58, 0.13, 0.41, 0.75])
lo, hi = -0.6, 3.6
xs = np.linspace(lo, 1.3, 300)
ax.plot(xs, np.exp(xs), color=lm.ACCENT, lw=1.7, zorder=4)
xs2 = np.linspace(0.06, hi, 300)
ax.plot(xs2, np.log(xs2), color=lm.GREEN, lw=1.7, zorder=4)
ax.plot([lo, hi], [lo, hi], color=lm.GRAY, lw=0.8, ls=(0, (2, 2)), zorder=1)
ax.text(3.0, 3.25, r"$y=x$", color=lm.GRAY, fontsize=8, rotation=45, ha="center")
e = np.e
# tangent at (1,e) slope e ; at (e,1) slope 1/e
t1 = np.array([0.35, 1.3]); ax.plot(t1, e + e * (t1 - 1), color=lm.ACCENT, lw=0.9, ls=(0, (3, 2)))
t2 = np.array([e + e * (0.35 - 1), e + e * (1.3 - 1)])
ax.plot(t2, 1 + (t2 - e) / e, color=lm.GREEN, lw=0.9, ls=(0, (3, 2)))
# slope triangles: run 0.5 rise 0.5e ; mirrored run 0.5e rise 0.5
d = 0.5
ax.add_patch(Polygon([[1 - d, e - d * e], [1, e - d * e], [1, e]], closed=True,
                     fc=lm.ACCENT, alpha=0.15, ec=lm.ACCENT, lw=0.8))
ax.add_patch(Polygon([[e - d * e, 1 - d], [e - d * e, 1], [e, 1]], closed=True,
                     fc=lm.GREEN, alpha=0.15, ec=lm.GREEN, lw=0.8))
ax.text(1.04, e - d * e / 2, r"rise $0.5e$", fontsize=7.4, color=lm.ACCENT, va="center")
ax.text(0.75, e - d * e - 0.08, r"run $0.5$", fontsize=7.4, color=lm.ACCENT, ha="center", va="top")
ax.text(e - d * e / 2, 1.08, r"run $0.5e$", fontsize=7.4, color=lm.GREEN, ha="center", va="bottom")
ax.text(e - d * e - 0.05, 1 - d / 2, r"rise $0.5$", fontsize=7.4, color=lm.GREEN, ha="right", va="center")
ax.scatter([1, e], [e, 1], s=20, color=[lm.ACCENT, lm.GREEN], zorder=6)
ax.text(0.92, e + 0.12, r"$(1,e)$, slope $e$", fontsize=7.8, color=lm.ACCENT, ha="right")
ax.text(e + 0.08, 0.72, r"$(e,1)$" "\n" r"slope $1/e$", fontsize=7.8, color=lm.GREEN, va="top")
ax.text(1.32, 3.75, r"$e^x$", color=lm.ACCENT, fontsize=8.5, va="center")
ax.text(3.62, np.log(3.6), r"$\ln x$", color=lm.GREEN, fontsize=8.5, va="center")
ax.set_xlim(lo, 3.9); ax.set_ylim(lo, 3.9); ax.set_aspect("equal")
ax.set_xticks([0, 1, 2, 3]); ax.set_yticks([0, 1, 2, 3])
ax.axhline(0, color="#DDDDDD", lw=0.6, zorder=0); ax.axvline(0, color="#DDDDDD", lw=0.6, zorder=0)
fig.text(0.53, 0.97, "(b) mirror the graph, and rise and run swap", fontsize=8.5, va="top")
lm.save(fig, __file__, "ch01_exp_log")
