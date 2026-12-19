"""Chapter 1 (hook): Moser's circle problem. Put n points on a circle, join
every pair with a chord, and count the regions: 1, 2, 4, 8, 16 ... then 31.
Points are placed irregularly so that no three chords meet at one point
(checked below), which is what makes the count 1 + C(n,2) + C(n,4)."""
import sys, pathlib, itertools
from math import comb
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
import lmstyle as lm
from scipy import ndimage
from matplotlib.colors import to_rgb

lm.setup(accent="A93226")

# hand-chosen, deliberately irregular angles (degrees) for n = 1..6
ANGLES = {
    1: [90],
    2: [90, 250],
    3: [90, 215, 335],
    4: [80, 170, 255, 345],
    5: [90, 160, 230, 300, 15],
    6: [5, 51, 117, 156, 221, 274],
}


def seg_intersect(p1, p2, p3, p4):
    """Intersection of open segments p1p2 and p3p4, or None."""
    d = (p2[0]-p1[0])*(p4[1]-p3[1]) - (p2[1]-p1[1])*(p4[0]-p3[0])
    if abs(d) < 1e-12:
        return None
    t = ((p3[0]-p1[0])*(p4[1]-p3[1]) - (p3[1]-p1[1])*(p4[0]-p3[0])) / d
    u = ((p3[0]-p1[0])*(p2[1]-p1[1]) - (p3[1]-p1[1])*(p2[0]-p1[0])) / d
    if 1e-9 < t < 1-1e-9 and 1e-9 < u < 1-1e-9:
        return p1 + t*(p2-p1)
    return None


def regions(P):
    """Count regions with Euler's formula V - E + F = 2 (planar graph)."""
    n = len(P)
    chords = list(itertools.combinations(range(n), 2))
    inter = []
    on_chord = {c: [] for c in chords}
    for a, b in itertools.combinations(chords, 2):
        if len(set(a) | set(b)) < 4:
            continue
        q = seg_intersect(P[a[0]], P[a[1]], P[b[0]], P[b[1]])
        if q is not None:
            inter.append(q); on_chord[a].append(q); on_chord[b].append(q)
    inter = np.array(inter) if inter else np.zeros((0, 2))
    # general position: all intersection points distinct
    if len(inter) > 1:
        dmin = min(np.linalg.norm(p - q) for p, q in itertools.combinations(inter, 2))
        assert dmin > 1e-3, "three chords meet at a point"
    V = n + len(inter)
    E = sum(len(v) + 1 for v in on_chord.values()) + n  # chord pieces + arcs
    if n == 1:
        return 1
    F = 2 - V + E           # includes the outer face
    return F - 1


def raster_regions(P, res=700, eps=0.006):
    """Label the regions by flood-filling a fine raster (an independent check)."""
    g = np.linspace(-1, 1, res); X, Y = np.meshgrid(g, g)
    inside = X**2 + Y**2 < (1 - eps)**2
    wall = np.zeros_like(inside)
    for i, j in itertools.combinations(range(len(P)), 2):
        a, b = P[i], P[j]; d = b - a
        t = np.clip(((X - a[0])*d[0] + (Y - a[1])*d[1]) / (d @ d), 0, 1)
        dist = np.hypot(X - a[0] - t*d[0], Y - a[1] - t*d[1])
        wall |= dist < eps
    lab, k = ndimage.label(inside & ~wall)
    sizes = np.bincount(lab.ravel())
    keep = np.where(sizes > 3)[0]; keep = keep[keep > 0]   # drop 1-pixel slivers at chord ends
    out = np.zeros_like(lab)
    for new, old in enumerate(keep, start=1):
        out[lab == old] = new
    return out, len(keep)


TINTS = [lm.BLUE, lm.GOLD, lm.GREEN, lm.PURPLE, lm.CORAL]

fig, axs = plt.subplots(1, 6, figsize=(lm.WIDTHS["wide"], 1.55))
for ax, n in zip(axs, range(1, 7)):
    th = np.deg2rad(ANGLES[n]); P = np.c_[np.cos(th), np.sin(th)]
    r = regions(P)
    assert r == 1 + comb(n, 2) + comb(n, 4), (n, r)
    face = lm.ACCENT if n == 6 else lm.BLUE
    lab, k = raster_regions(P)
    assert k == r, (n, k, r)
    rgba = np.ones(lab.shape + (4,)); rgba[..., 3] = 0
    colour = {}
    for lbl in range(1, k + 1):          # greedy colouring: neighbours differ
        grown = ndimage.binary_dilation(lab == lbl, iterations=6)
        nbrs = set(np.unique(lab[grown])) - {0, lbl}
        used = {colour[m] for m in nbrs if m in colour}
        free = [c for c in range(len(TINTS)) if c not in used]
        counts = [list(colour.values()).count(c) for c in free]
        colour[lbl] = free[int(np.argmin(counts))]      # least-used allowed tint
    for lbl in range(1, k + 1):
        c = np.array(to_rgb(TINTS[colour[lbl]]))
        rgba[lab == lbl, :3] = 1 - 0.28 * (1 - c); rgba[lab == lbl, 3] = 1
    ax.imshow(rgba, extent=(-1, 1, -1, 1), origin="lower", interpolation="nearest")
    ax.add_patch(Circle((0, 0), 1, fill=False, ec=lm.INK, lw=0.8))
    for i, j in itertools.combinations(range(n), 2):
        ax.plot(*P[[i, j]].T, color=face, lw=0.7)
    ax.scatter(*P.T, s=12, color=lm.INK, zorder=5)
    ax.set_xlim(-1.15, 1.15); ax.set_ylim(-1.15, 1.15)
    ax.set_aspect("equal"); ax.axis("off")
    ax.text(0, -1.45, f"{r}", ha="center", va="top", fontsize=13,
            color=lm.ACCENT if n == 6 else lm.INK, fontweight="bold")
    ax.text(0, 1.3, f"{n} point{'s' if n > 1 else ''}", ha="center", va="bottom",
            fontsize=8, color="#555555")
    print(n, "points ->", r, "regions")
axs[0].text(-1.25, -1.62, "regions:", ha="right", va="top", fontsize=8, color="#555555")
fig.subplots_adjust(wspace=0.15)
lm.save(fig, __file__, "ch01_circles")
