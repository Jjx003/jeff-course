"""Chapter 1: probability as area for a continuous sample space.
 (a) 600 uniformly random darts on the unit square; the fraction landing in a disc
     matches the disc's area.
 (b) shrinking targets around one point: area pi r^2 -> 0, so a single point has
     probability zero.
Seeded RNG; the printed fraction is quoted in the caption."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import lmstyle as lm
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle

lm.setup(accent="1E8449")

rng = np.random.default_rng(7)
N = 600
c, r = np.array([0.58, 0.45]), 0.30
pts = rng.uniform(0, 1, (N, 2))
inside = ((pts - c) ** 2).sum(1) <= r ** 2
area = np.pi * r ** 2
print(f"darts inside: {inside.sum()}/{N} = {inside.mean():.3f}; disc area = {area:.3f}")

fig, axs = plt.subplots(1, 2, figsize=(lm.WIDTHS["text"], 2.35),
                        gridspec_kw=dict(wspace=0.08, width_ratios=[1, 1.62]))
ax = axs[0]
ax.add_patch(Rectangle((0, 0), 1, 1, fc="#FAFBFC", ec="#999999", lw=0.7))
ax.add_patch(Circle(c, r, fc=lm.ACCENT, alpha=0.13, ec=lm.ACCENT, lw=1.0))
ax.scatter(*pts[~inside].T, s=3.2, color=lm.GRAY, lw=0, alpha=0.8)
ax.scatter(*pts[inside].T, s=3.2, color=lm.ACCENT, lw=0)
ax.set_xlim(-0.02, 1.02); ax.set_ylim(-0.24, 1.02); ax.set_aspect("equal"); ax.axis("off")
ax.text(0.5, -0.06, f"{inside.sum()} of {N} darts inside: {inside.mean():.3f}",
        ha="center", va="top", fontsize=7.6, color=lm.ACCENT)
ax.text(0.5, -0.15, rf"area of disc: $\pi(0.3)^2 \approx {area:.3f}$",
        ha="center", va="top", fontsize=7.6, color=lm.INK)
ax.set_title("(a) probability = area", fontsize=8.5, loc="left", pad=3)

ax = axs[1]
x0 = np.array([0.5, 0.5])
ax.add_patch(Rectangle((0, 0), 1, 1, fc="#FAFBFC", ec="#999999", lw=0.7))
radii = [0.4, 0.2, 0.1, 0.05]
shades = [0.10, 0.18, 0.30, 0.55]
for rr, a in zip(radii, shades):
    ax.add_patch(Circle(x0, rr, fc=lm.CORAL, alpha=a, ec=lm.CORAL, lw=0.6))
for rr, ang in zip(radii[:3], [62, 40, 15]):
    t = np.deg2rad(ang)
    px, py = x0 + rr * np.array([np.cos(t), np.sin(t)])
    ax.plot([px], [py], marker="o", ms=1.5, color=lm.INK)
    lab = rf"$r={rr:g}$: {np.pi * rr ** 2:.3f}"
    ax.annotate(lab, xy=(px, py), xytext=(1.04, 0.92 - 0.18 * radii.index(rr)),
                fontsize=7.2, color=lm.INK, va="center",
                arrowprops=dict(arrowstyle="-", color="#888888", lw=0.5))
ax.annotate(rf"$r=0.05$: {np.pi * 0.05 ** 2:.4f}", xy=(0.5, 0.5),
            xytext=(1.04, 0.38), fontsize=7.2, color=lm.INK, va="center",
            arrowprops=dict(arrowstyle="-", color="#888888", lw=0.5))
ax.text(1.04, 0.18, r"$r\to 0$: $\pi r^2 \to 0$", fontsize=7.4, color=lm.CORAL, va="center")
ax.plot(*x0, "o", ms=2.2, color=lm.INK)
ax.set_xlim(-0.02, 1.75); ax.set_ylim(-0.24, 1.02); ax.set_aspect("equal"); ax.axis("off")
ax.set_title("(b) one point has zero area", fontsize=8.5, loc="left", pad=3)
for rr in radii:
    print(f"r={rr}: area {np.pi * rr ** 2:.4f}")
lm.save(fig, __file__, "ch01_darts")
