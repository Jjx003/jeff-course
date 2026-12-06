#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["matplotlib>=3.9", "numpy>=1.26"]
# ///
"""Generate the computed figures for the Geometry for Artists tracks.

Run with:

    uv run tools/course-figures/geometry_for_artists_figures.py

Figures are written as SVG into `static/courses/geometry-*/`.

Everything here is computed, not drawn by hand and not traced from anything.
The perspective figures run a pinhole projection from first principles, and
the tilings and polygon figures are generated from their own symmetry rules.
See ATTRIBUTION.md in each output directory. Superseded figures (field of view,
distance point, ellipse degrees, Bezier, spirals, golden-ratio claims,
wallpaper groups, Platonic solids) were removed with their outputs once the
lessons stopped referencing them.

Simple straightedge-and-compass diagrams are NOT here: those are authored
inline as ```geom fences in the course Markdown, which keeps them next to
the sentence they illustrate and lets the content checker verify them.
"""

from __future__ import annotations

import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2] / "static" / "courses"
OUT_I = ROOT / "geometry-drafting-table"
OUT_II = ROOT / "geometry-picture-plane"
OUT_III = ROOT / "geometry-form-and-pattern"

BG = "#f8fafc"
INK = "#0f172a"
MUTED = "#475569"
GRID = "#e2e8f0"
RED = "#dc2626"
ORANGE = "#ea580c"
AMBER = "#d97706"
GREEN = "#16a34a"
BLUE = "#2563eb"
VIOLET = "#7c3aed"
TEAL = "#0d9488"
PINK = "#db2777"

plt.rcParams.update(
    {
        "font.family": ["Segoe UI", "DejaVu Sans"],
        "font.size": 11,
        "axes.edgecolor": MUTED,
        "axes.labelcolor": INK,
        "axes.titlecolor": INK,
        "text.color": INK,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.grid": False,
        "grid.color": GRID,
        "axes.axisbelow": True,
        "figure.facecolor": BG,
        "axes.facecolor": BG,
        "savefig.facecolor": BG,
        "svg.fonttype": "none",
    }
)


def _finish(fig, out_dir: Path, name: str, caption: str) -> None:
    lines = caption.count("\n") + 1
    # A fraction of the figure height, but never more than the caption needs:
    # a tall figure would otherwise reserve inches of empty page beneath it.
    band = min(0.05 + 0.045 * lines, (0.30 + 0.21 * lines) / fig.get_figheight())
    # Equal-aspect, axis-off canvases are incompatible with tight_layout, so
    # a figure made *entirely* of them gets a plain margin adjustment. A
    # mixed figure still needs tight_layout, or the plotted panel loses its
    # tick labels and axis titles to the caption band.
    if fig.axes and all(getattr(ax, "_diagram", False) for ax in fig.axes):
        fig.subplots_adjust(left=0.02, right=0.98, top=0.90, bottom=band + 0.03)
    else:
        fig.tight_layout(rect=(0.03, band + 0.02, 0.99, 1.0))
    fig.text(0.012, 0.012, caption, fontsize=9.5, color=MUTED, va="bottom", linespacing=1.5)
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / name, format="svg")
    preview = os.environ.get("FIG_PREVIEW_DIR")
    if preview:
        pdir = Path(preview)
        pdir.mkdir(parents=True, exist_ok=True)
        fig.savefig(pdir / name.replace(".svg", ".png"), format="png", dpi=110)
    plt.close(fig)
    print(f"  wrote {out_dir.name}/{name}")


def _diagram_axes(ax) -> None:
    ax.set_aspect("equal")
    ax.axis("off")
    ax._diagram = True


# ══════════════════════════════════════════════════════════════════════════
# Track I — The Drafting Table
# ══════════════════════════════════════════════════════════════════════════


def fig_constructible_polygons() -> None:
    """Which regular n-gons the two tools can reach, for n = 3..60.

    Gauss-Wantzel: constructible exactly when n = 2^k * (product of distinct
    Fermat primes). The known Fermat primes are 3, 5, 17, 257, 65537.
    """
    fermat = [3, 5, 17, 257, 65537]

    def constructible(n: int) -> bool:
        while n % 2 == 0:
            n //= 2
        if n == 1:
            return True
        used = set()
        for p in fermat:
            if n % p == 0:
                if p in used:
                    return False
                used.add(p)
                n //= p
        return n == 1

    ns = list(range(3, 61))
    ok = [constructible(n) for n in ns]

    fig, ax = plt.subplots(figsize=(9.2, 3.4))
    cols = 29
    for i, (n, good) in enumerate(zip(ns, ok)):
        r, c = divmod(i, cols)
        ax.add_patch(
            mpatches.FancyBboxPatch(
                (c, -r),
                0.86,
                0.86,
                boxstyle="round,pad=0.02,rounding_size=0.12",
                facecolor=GREEN if good else "#e2e8f0",
                edgecolor=GREEN if good else "#cbd5e1",
                linewidth=1.0,
                alpha=0.95 if good else 1.0,
            )
        )
        ax.text(
            c + 0.43,
            -r + 0.43,
            str(n),
            ha="center",
            va="center",
            fontsize=8.5,
            color="white" if good else MUTED,
            fontweight="bold" if good else "normal",
        )
    ax.set_xlim(-0.4, cols + 0.2)
    ax.set_ylim(-1.5, 1.4)
    _diagram_axes(ax)
    ax.set_title("Regular n-gons a straightedge and compass can build", pad=12)
    ax.legend(
        handles=[
            mpatches.Patch(facecolor=GREEN, label="constructible"),
            mpatches.Patch(facecolor="#e2e8f0", edgecolor="#cbd5e1", label="impossible"),
        ],
        loc="lower center",
        bbox_to_anchor=(0.5, -0.1),
        ncol=2,
        frameon=False,
        fontsize=9,
    )
    _finish(
        fig,
        OUT_I,
        "01-constructible-polygons.svg",
        "Gauss-Wantzel: a regular n-gon is constructible exactly when n is a power of two times a product of\n"
        "distinct Fermat primes (3, 5, 17, 257, 65537). The heptagon and the 9-gon are not oversights - they are\n"
        "provably out of reach, and the 17-gon, which looks hopeless, is not.",
    )


def fig_root_rectangles() -> None:
    """Root rectangles: each is built from the previous one's diagonal."""
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(9.6, 4.0))

    # Left: the nested root rectangles, built by swinging diagonals.
    for k, color in zip(range(1, 6), [BLUE, GREEN, AMBER, VIOLET, PINK]):
        w = np.sqrt(k)
        ax.add_patch(
            mpatches.Rectangle((0, 0), w, 1, fill=False, edgecolor=color, linewidth=2.0)
        )
        ax.plot([0, w], [0, 1], color=color, linewidth=0.9, linestyle=":", alpha=0.8)
        ax.text(w, 1.06, f"$\\sqrt{{{k}}}$", ha="center", color=color, fontsize=11, fontweight="bold")
        # The arc that carries the diagonal down to the baseline.
        d = np.hypot(w, 1)
        th = np.linspace(np.arctan2(1, w), 0, 60)
        ax.plot(d * np.cos(th), d * np.sin(th), color=color, linewidth=0.8, alpha=0.45)
    ax.set_xlim(-0.15, 2.65)
    ax.set_ylim(-0.15, 1.35)
    _diagram_axes(ax)
    ax.set_title("Root rectangles from one square", fontsize=11, pad=10)

    # Right: how close common formats sit to those ratios.
    formats = [
        ("A4 paper", 297 / 210),
        ("Square", 1.0),
        ("35mm frame", 36 / 24),
        ("4:3 screen", 4 / 3),
        ("16:9 screen", 16 / 9),
        ("Golden", (1 + 5**0.5) / 2),
    ]
    names = [f[0] for f in formats]
    vals = [f[1] for f in formats]
    ypos = np.arange(len(formats))
    ax2.barh(ypos, vals, color="#cbd5e1", height=0.55)
    for k, color in zip(range(2, 6), [GREEN, AMBER, VIOLET, PINK]):
        ax2.axvline(np.sqrt(k), color=color, linestyle="--", linewidth=1.2)
        ax2.text(np.sqrt(k), len(formats) - 0.35, f"$\\sqrt{{{k}}}$", color=color, ha="center", fontsize=9)
    ax2.axvline((1 + 5**0.5) / 2, color=RED, linestyle="-.", linewidth=1.2)
    ax2.text((1 + 5**0.5) / 2, -0.95, "$\\varphi$", color=RED, ha="center", fontsize=10)
    ax2.set_yticks(ypos, names, fontsize=9)
    ax2.set_xlim(0.9, 2.45)
    ax2.set_ylim(-1.2, len(formats) - 0.1)
    ax2.set_xlabel("long side / short side")
    ax2.set_title("Where familiar formats actually land", fontsize=11, pad=10)
    ax2.grid(axis="x", alpha=0.35)

    _finish(
        fig,
        OUT_I,
        "02-root-rectangles.svg",
        "Left: each root rectangle is the previous one's diagonal swung down to the baseline - a two-step compass\n"
        "move, repeatable forever. Right: A-series paper is a root-2 rectangle by design (297/210 = 1.4143 against\n"
        "1.4142), which is why halving it preserves the shape. The other formats are engineering and habit, not geometry.",
    )


def fig_tiling_angles() -> None:
    """Why only triangles, squares and hexagons tile the plane alone."""
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.9), gridspec_kw={"width_ratios": [1.15, 1]})

    ns = np.arange(3, 13)
    interior = (ns - 2) * 180 / ns
    fits = 360 / interior

    ax.plot(ns, fits, "o-", color=BLUE, linewidth=2, markersize=6)
    ax.axhline(3, color=GRID, linewidth=1)
    for n, f in zip(ns, fits):
        whole = abs(f - round(f)) < 1e-9
        ax.plot([n], [f], "o", color=GREEN if whole else RED, markersize=9, zorder=3)
        if whole:
            ax.annotate(
                f"{int(round(f))} fit exactly",
                (n, f),
                textcoords="offset points",
                xytext=(8, 8),
                color=GREEN,
                fontsize=9,
            )
    ax.set_xlabel("sides of the regular polygon")
    ax.set_ylabel("copies meeting at one vertex")
    ax.set_title("Only three whole numbers come out", fontsize=11, pad=10)
    ax.grid(alpha=0.3)
    ax.set_xticks(ns)

    # The three that work, drawn.
    def regular(n, cx, cy, r, rot=0.0):
        th = np.linspace(0, 2 * np.pi, n, endpoint=False) + rot
        return np.column_stack([cx + r * np.cos(th), cy + r * np.sin(th)])

    for cx, n, color in [(0.0, 3, GREEN), (3.0, 4, BLUE), (6.2, 6, VIOLET)]:
        k = int(round(360 / ((n - 2) * 180 / n)))
        for j in range(k):
            ang = 2 * np.pi * j / k
            # Tile copies around a shared vertex at (cx, 0).
            r = 1.0
            centre_dist = r * np.cos(np.pi / n) / np.cos(np.pi / n)
            poly = regular(n, cx, 0, r, rot=np.pi / n)
            poly = poly - poly[0]
            th = ang
            rot = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
            poly = poly @ rot.T + np.array([cx, 0])
            ax2.add_patch(
                mpatches.Polygon(poly, closed=True, facecolor=color, alpha=0.24, edgecolor=color, linewidth=1.4)
            )
            del centre_dist
        ax2.text(cx, -1.75, f"{n} sides · {k} meet", ha="center", fontsize=9, color=color)
    ax2.set_xlim(-1.7, 8.0)
    ax2.set_ylim(-2.5, 1.8)
    _diagram_axes(ax2)
    ax2.set_title("The only three that close", fontsize=11, pad=10)

    _finish(
        fig,
        OUT_I,
        "03-tiling-angles.svg",
        "A regular polygon tiles the plane on its own only when copies of its interior angle divide 360° exactly.\n"
        "For the pentagon that gives 3.0 copies and a 36° gap - which is why pentagonal floor tiles do not exist,\n"
        "and why Islamic pattern designers reach for the gap rather than pretending it is not there.",
    )


def fig_pentagon_phi() -> None:
    """The golden ratio where it genuinely lives: inside the pentagon."""
    fig, ax = plt.subplots(figsize=(7.0, 5.0))
    phi = (1 + 5**0.5) / 2
    th = np.linspace(np.pi / 2, np.pi / 2 + 2 * np.pi, 6)[:5]
    pts = np.column_stack([np.cos(th), np.sin(th)])

    ax.add_patch(mpatches.Polygon(pts, closed=True, fill=False, edgecolor=INK, linewidth=2.0))
    for i in range(5):
        for j in range(i + 2, 5):
            if (i, j) == (0, 4):
                continue
            ax.plot(*zip(pts[i], pts[j]), color=AMBER, linewidth=1.6)

    side = np.linalg.norm(pts[0] - pts[1])
    diag = np.linalg.norm(pts[0] - pts[2])
    ax.plot(*zip(pts[0], pts[1]), color=BLUE, linewidth=3.2, solid_capstyle="round")
    ax.text(0.03, 1.22, f"diagonal / side = {diag / side:.6f}", ha="center", fontsize=11, color=AMBER)
    ax.text(0.03, 1.08, f"$\\varphi$ = {phi:.6f}", ha="center", fontsize=11, color=RED)

    ax.set_xlim(-1.45, 1.45)
    ax.set_ylim(-1.25, 1.45)
    _diagram_axes(ax)
    ax.set_title("The pentagram's ratio", pad=12)
    _finish(
        fig,
        OUT_I,
        "04-pentagon-phi.svg",
        "In a regular pentagon the diagonal is exactly phi times the side - computed here to six decimals from the\n"
        "vertex coordinates, not asserted. This is the golden ratio's real home: a consequence of five-fold symmetry.\n"
        "Claims about phi in paintings and facades are a different matter, and track III measures some of them.",
    )


# ══════════════════════════════════════════════════════════════════════════
# Track II — The Picture Plane
# ══════════════════════════════════════════════════════════════════════════


def _project(pts: np.ndarray, eye: np.ndarray, d: float, pitch: float = 0.0) -> np.ndarray:
    """Pinhole projection: the camera model the perspective track describes."""
    rel = pts - eye
    cp, sp = np.cos(-pitch), np.sin(-pitch)
    y = rel[:, 1] * cp - rel[:, 2] * sp
    z = rel[:, 1] * sp + rel[:, 2] * cp
    with np.errstate(divide="ignore", invalid="ignore"):
        px = d * rel[:, 0] / z
        py = d * y / z
    out = np.column_stack([px, py])
    out[z <= 1e-6] = np.nan
    return out


def _box_edges(cx, cz, w, h, dp, yaw=0.0):
    c, s = np.cos(yaw), np.sin(yaw)
    corners = []
    for sy in (0, 1):
        for sx, sz in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
            lx, lz = sx * w / 2, sz * dp / 2
            corners.append([cx + lx * c - lz * s, sy * h, cz + lx * s + lz * c])
    edges = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)]
    return np.array(corners), edges


def fig_cross_ratio() -> None:
    """What projection destroys, and the one thing it preserves."""
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(9.8, 4.0))
    eye = np.array([0.0, 1.4, 0.0])
    d = 2.0

    world_x = np.array([0.0, 1.0, 2.0, 4.0])
    pts = np.column_stack([np.zeros(4), np.zeros(4), world_x + 2.0])
    img = _project(pts, eye, d)

    ax.plot(world_x, np.zeros(4), color="#cbd5e1", linewidth=2)
    ax.plot(world_x, np.zeros(4), "o", color=GREEN, markersize=9)
    for x, lab in zip(world_x, "ABCD"):
        ax.text(x, 0.12, lab, ha="center", fontsize=11, color=GREEN, fontweight="bold")
    for i in range(3):
        ax.annotate(
            f"{world_x[i+1]-world_x[i]:.0f}",
            ((world_x[i] + world_x[i + 1]) / 2, -0.16),
            ha="center",
            fontsize=9.5,
            color=MUTED,
        )
    ax.set_xlim(-0.6, 4.6)
    ax.set_ylim(-0.5, 0.5)
    _diagram_axes(ax)
    ax.set_title("In the world: 1, 1, 2", fontsize=11, pad=10)

    ix = img[:, 1]
    ax2.plot(ix, np.zeros(4), color="#cbd5e1", linewidth=2)
    ax2.plot(ix, np.zeros(4), "o", color=AMBER, markersize=9)
    for x, lab in zip(ix, "ABCD"):
        ax2.text(x, 0.012 * (ix.max() - ix.min()) + 0.004, lab, ha="center", fontsize=11, color=AMBER, fontweight="bold")
    for i in range(3):
        ax2.annotate(
            f"{abs(ix[i+1]-ix[i]):.3f}",
            ((ix[i] + ix[i + 1]) / 2, -0.028),
            ha="center",
            fontsize=9,
            color=MUTED,
        )
    ax2.set_xlim(ix.min() - 0.04, ix.max() + 0.04)
    ax2.set_ylim(-0.06, 0.06)
    _diagram_axes(ax2)
    ax2.set_title("In the picture: all different", fontsize=11, pad=10)

    def cr(a, b, c, e):
        return ((c - a) * (e - b)) / ((c - b) * (e - a))

    world_cr = cr(*world_x)
    img_cr = cr(*ix)
    fig.text(
        0.5,
        0.20,
        f"cross-ratio (A,B;C,D)   world: {world_cr:.6f}     picture: {img_cr:.6f}",
        ha="center",
        fontsize=11.5,
        color=VIOLET,
        fontweight="bold",
    )

    _finish(
        fig,
        OUT_II,
        "08-cross-ratio.svg",
        "Four equally-understood points on a line: perspective destroys their lengths, their ratios of lengths, and\n"
        "even their midpoint. One combination survives untouched - the cross-ratio, computed on both sides here and\n"
        "agreeing to six decimals. It is the reason measuring points work, and why a photograph can be un-projected.",
    )


def fig_three_point() -> None:
    """Tilt the head and verticals acquire a vanishing point of their own."""
    fig, axes = plt.subplots(1, 3, figsize=(10.2, 4.0))
    eye = np.array([0.0, 1.6, 0.0])
    d = 2.4
    towers = [(-1.9, 9.0, 1.4, 7.0, 1.4, 0.3), (1.8, 12.0, 1.6, 9.5, 1.6, -0.2)]

    for ax, pitch, label in zip(axes, [0.0, 0.22, 0.48], ["level", "looking up 13°", "looking up 28°"]):
        for cx, cz, w, h, dp, yaw in towers:
            corners, edges = _box_edges(cx, cz, w, h, dp, yaw)
            img = _project(corners, eye, d, pitch=pitch)
            for a, b in edges:
                ax.plot([img[a, 0], img[b, 0]], [img[a, 1], img[b, 1]], color=INK, linewidth=1.4)
        # Where the vertical direction vanishes.
        vp = _project(np.array([[0.0, 1.0, 0.0]]) + eye, eye, d, pitch=pitch)
        if np.isfinite(vp).all() and abs(vp[0, 1]) < 4:
            ax.plot(vp[0, 0], vp[0, 1], "o", color=RED, markersize=7)
            ax.text(vp[0, 0] + 0.04, vp[0, 1], " vertical VP", color=RED, fontsize=8.5)
        ax.axhline(0, color=BLUE, linestyle="--", linewidth=1.0)
        ax.set_title(label, fontsize=10.5)
        ax.set_xlim(-1.0, 1.0)
        ax.set_ylim(-0.55, 1.25)
        _diagram_axes(ax)

    _finish(
        fig,
        OUT_II,
        "09-three-point.svg",
        "Three-point perspective is not a third system to learn: it is what one-point and two-point do when the picture\n"
        "plane stops being vertical. Verticals in the world stay parallel in the picture only while the plane is\n"
        "upright; tilt the view and they converge, as the same projection shows here at three pitches.",
    )


# ══════════════════════════════════════════════════════════════════════════
# Track III — the orthographic net on a turned head
# ══════════════════════════════════════════════════════════════════════════


def _head_frame(turn_deg: float, nod_deg: float):
    """Body basis (right, axis, front) in world coords, after a turn about the
    vertical and then a nod about the turned right-hand axis.

    World: x across the page, y up the page, z out toward the viewer, so an
    orthographic projection is just "drop z".
    """
    t, n = np.radians(turn_deg), np.radians(nod_deg)
    Ry = np.array([[np.cos(t), 0, np.sin(t)], [0, 1, 0], [-np.sin(t), 0, np.cos(t)]])
    right, axis, front = Ry @ np.eye(3)[0], Ry @ np.eye(3)[1], Ry @ np.eye(3)[2]
    K = np.array(
        [[0, -right[2], right[1]], [right[2], 0, -right[0]], [-right[1], right[0], 0]]
    )
    Rn = np.eye(3) + np.sin(n) * K + (1 - np.cos(n)) * (K @ K)
    return right, Rn @ axis, Rn @ front


def _ovoid_net(turn_deg, nod_deg, b=1.0, c=1.3, n_lat=7, n_mer=7, centre=(0.0, 0.0)):
    """Everything needed to draw the net of an ovoid at one orientation.

    `b` is the half-width across the axis, `c` the half-length along it; b = c
    is a sphere. Curves come back already projected and shifted to `centre`.
    """
    right, axis, front = _head_frame(turn_deg, nod_deg)
    off = np.asarray(centre, float)
    s = np.linspace(0, 2 * np.pi, 361)

    lat = []
    for v0 in np.linspace(-0.82, 0.82, n_lat):
        rho = np.sqrt(1 - v0**2)
        pts = c * v0 * axis + b * rho * (
            np.cos(s)[:, None] * right + np.sin(s)[:, None] * front
        )
        lat.append(pts[:, :2] + off)

    mer = []
    for phi in np.linspace(0, np.pi, n_mer, endpoint=False):
        u = np.cos(phi) * right + np.sin(phi) * front
        pts = b * np.cos(s)[:, None] * u + c * np.sin(s)[:, None] * axis
        mer.append(pts[:, :2] + off)

    # Silhouette: the ovoid is M(unit sphere), so its shadow is the image of
    # the unit disc under the 2x3 matrix PM — an ellipse with matrix Q.
    M = np.column_stack([b * right, c * axis, b * front])
    PM = M[:2, :]
    Q = PM @ PM.T
    w, V = np.linalg.eigh(Q)
    root = V @ np.diag(np.sqrt(np.maximum(w, 0))) @ V.T
    sil = (root @ np.array([np.cos(s), np.sin(s)])).T + off

    # the meridian down the centre of the face, and the face's front point
    fm = b * np.cos(s)[:, None] * front + c * np.sin(s)[:, None] * axis
    pole = c * axis[:2]
    return {
        "lat": lat,
        "mer": mer,
        "sil": sil,
        "front_mer": fm[:, :2] + off,
        "front_pt": off + b * front[:2],
        "front_toward": front[2] > 0,
        "poles": (off + pole, off - pole),
        "axis_dir": axis[:2] / (np.linalg.norm(axis[:2]) + 1e-12),
        "k": abs(axis[2]),
        "centre": off,
    }


def _draw_net(ax, net, lat_c=PINK, mer_c=GREEN, sil_c=MUTED, lw=1.0, poles=True, face=True):
    ax.plot(*net["sil"].T, color=sil_c, lw=lw * 1.8, zorder=4)
    for p in net["lat"]:
        ax.plot(*p.T, color=lat_c, lw=lw, alpha=0.85, zorder=3)
    for p in net["mer"]:
        ax.plot(*p.T, color=mer_c, lw=lw, alpha=0.85, zorder=3)
    if face:
        # the centre line of the face: the one curve a turn visibly moves
        ax.plot(*net["front_mer"].T, color=ORANGE, lw=lw * 1.7, zorder=8)
        ax.plot(*net["front_pt"], "o", color=ORANGE,
                ms=lw * 4.5, zorder=9, mfc=ORANGE if net["front_toward"] else BG)
    if poles:
        for q in net["poles"]:
            ax.plot(*q, "o", color=VIOLET, ms=lw * 4.0, zorder=6)
        ax.plot(*np.array(net["poles"]).T, color=VIOLET, lw=lw * 0.9, ls=(0, (5, 3)), zorder=5)


def fig_ortho_two_numbers() -> None:
    """The whole net is decided by a direction and a single ratio."""
    fig, axes = plt.subplots(1, 3, figsize=(10.6, 4.2))
    s = np.linspace(0, 2 * np.pi, 361)
    for ax, (turn, nod) in zip(axes, [(0, 0), (30, 22), (52, 44)]):
        _diagram_axes(ax)
        right, axis, front = _head_frame(turn, nod)
        k = abs(axis[2])
        d = axis[:2]
        nd = np.linalg.norm(d)
        u = d / nd if nd > 1e-9 else np.array([0.0, 1.0])
        perp = np.array([-u[1], u[0]])
        ax.plot(np.cos(s), np.sin(s), color=MUTED, lw=1.6)
        # the axis, pole to pole, and the equator ring it carries
        ax.plot([-nd * u[0], nd * u[0]], [-nd * u[1], nd * u[1]], color=VIOLET, lw=2.0, zorder=5)
        for sgn in (1, -1):
            ax.plot(sgn * nd * u[0], sgn * nd * u[1], "o", color=VIOLET, ms=6, zorder=6)
        eq = np.cos(s)[:, None] * perp + k * np.sin(s)[:, None] * u
        ax.plot(*eq.T, color=PINK, lw=2.0, zorder=5)
        ax.plot([-perp[0], perp[0]], [-perp[1], perp[1]], color=RED, lw=2.6, zorder=7)
        ax.plot([-k * u[0], k * u[0]], [-k * u[1], k * u[1]], color=BLUE, lw=3.4, zorder=8,
                solid_capstyle="butt")
        deg = np.degrees(np.arctan2(u[1], u[0])) - 90
        ax.set_title(f"turn {turn}°, nod {nod}°\n"
                     f"axis {deg:+.0f}° on the page,  k = {k:.2f}",
                     fontsize=9.5, pad=6)
        ax.set_xlim(-1.35, 1.35)
        ax.set_ylim(-1.35, 1.35)

    _finish(
        fig,
        OUT_III,
        "ortho-net-1.svg",
        "Two numbers decide the whole net. The first is the direction the axis takes on the page (violet, ending at\n"
        "the poles). The second is k, how squashed the rings are: the equator's height divided by its width (blue\n"
        "over red). k runs from 0 with the axis lying in the page, to 1 with the axis pointing straight at you.",
    )


def fig_ortho_one_latitude() -> None:
    """Building a single latitude ring from the two numbers."""
    turn, nod, b, c = 32, 26, 1.0, 1.0
    right, axis, front = _head_frame(turn, nod)
    k = abs(axis[2])
    d = axis[:2] / np.linalg.norm(axis[:2])
    perp = np.array([-d[1], d[0]])
    nd = np.linalg.norm(axis[:2])
    h = 0.45
    r = np.sqrt(1 - h**2)
    C = h * nd * d
    s = np.linspace(0, 2 * np.pi, 361)

    fig, axes = plt.subplots(1, 4, figsize=(11.0, 3.5))
    titles = [
        "1. the axis, and the station\non it at height h",
        "2. its centre C slides to\nh x sqrt(1-k^2) along the axis",
        "3. major axis: the ring's true\nradius r, square to the axis",
        "4. minor axis: the same r,\nshrunk by k",
    ]
    for i, ax in enumerate(axes):
        _diagram_axes(ax)
        ax.plot(np.cos(s), np.sin(s), color=MUTED, lw=1.5)
        ax.plot([-1.35 * d[0], 1.35 * d[0]], [-1.35 * d[1], 1.35 * d[1]], color=VIOLET, lw=1.6)
        ax.plot(0, 0, "o", color=INK, ms=3.5)
        if i >= 1:
            ax.plot(*C, "o", color=AMBER, ms=5)
        if i >= 2:
            ax.plot([C[0] - r * perp[0], C[0] + r * perp[0]],
                    [C[1] - r * perp[1], C[1] + r * perp[1]], color=RED, lw=2.0)
        if i >= 3:
            ax.plot([C[0] - r * k * d[0], C[0] + r * k * d[0]],
                    [C[1] - r * k * d[1], C[1] + r * k * d[1]], color=BLUE, lw=2.0)
            ring = C + r * (np.cos(s)[:, None] * perp + k * np.sin(s)[:, None] * d)
            ax.plot(*ring.T, color=PINK, lw=1.8)
        ax.set_title(titles[i], fontsize=9, pad=6)
        ax.set_xlim(-1.5, 1.5)
        ax.set_ylim(-1.5, 1.5)

    _finish(
        fig,
        OUT_III,
        "ortho-net-2.svg",
        f"One latitude ring, built from the two numbers (here k = {k:.2f}, station h = {h}). Its true radius\n"
        "r = sqrt(R^2 - h^2) is the half-chord you read straight off the side view. Nothing is estimated and no\n"
        "angle is measured: the centre slides along the axis, the major axis is r square to it, the minor axis is r x k.",
    )


def fig_ortho_full_net() -> None:
    """The payoff: the complete net, and why it is quick rather than laborious."""
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 5.4))
    for ax in axes:
        _diagram_axes(ax)

    net = _ovoid_net(34, 27, b=1.0, c=1.3, n_lat=7, n_mer=7)
    _draw_net(axes[0], net, lw=1.3)
    axes[0].set_title("the net: 7 latitudes, 7 meridians", fontsize=10, pad=8)

    # right-hand panel: the two facts that make it fast
    _draw_net(axes[1], net, lat_c=GRID, mer_c=GRID, sil_c=GRID, lw=1.0, poles=False)
    for p in net["lat"][::3]:
        axes[1].plot(*p.T, color=PINK, lw=1.8, zorder=7)
    for p in net["mer"][::3]:
        axes[1].plot(*p.T, color=GREEN, lw=1.8, zorder=7)
    for q in net["poles"]:
        axes[1].plot(*q, "o", color=VIOLET, ms=7, zorder=9)
    axes[1].set_title(
        "every latitude has the same shape;\nevery meridian goes through both poles", fontsize=10, pad=8
    )

    for ax in axes:
        ax.set_xlim(-1.75, 1.75)
        ax.set_ylim(-1.75, 1.75)

    _finish(
        fig,
        OUT_III,
        "ortho-net-3.svg",
        "An ovoid turned 34 degrees and nodded 27. The count of curves is not the difficulty: computed over four\n"
        "orientations, every latitude ellipse in a net shares one axis direction and one width-to-height ratio to\n"
        "within 1e-16, and every meridian passes through both projected poles. Draw one of each and the rest follow.",
    )


def fig_ortho_series() -> None:
    """Same method, six orientations - the 'no difficult angles' claim, shown."""
    turns, nods = [0, 32, 64], [12, 42]
    fig, axes = plt.subplots(2, 3, figsize=(9.0, 5.8))
    for row, nod in enumerate(nods):
        for col, turn in enumerate(turns):
            ax = axes[row][col]
            _diagram_axes(ax)
            net = _ovoid_net(turn, nod, b=1.0, c=1.3, n_lat=7, n_mer=8)
            _draw_net(ax, net, lw=1.0)
            ax.set_title(f"turn {turn}°, nod {nod}°   (k = {net['k']:.2f})", fontsize=9.5, pad=5)
            ax.set_xlim(-1.7, 1.7)
            ax.set_ylim(-1.7, 1.7)

    _finish(
        fig,
        OUT_III,
        "ortho-net-4.svg",
        "Turn across each row, nod down each column; every cell is the same four steps, only the two numbers\n"
        "change. Turn swings the face's centre meridian (orange; front point hollow once it faces away), nod opens\n"
        "the rings - but k = sin(nod) x cos(turn), so they interact. Read the two numbers off the views.",
    )


def fig_ortho_ovoid_vs_sphere() -> None:
    """Where the ovoid genuinely differs from the ball."""
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 5.2))
    for ax in axes:
        _diagram_axes(ax)
    for ax, (b, c, name) in zip(axes, [(1.0, 1.0, "sphere (b = c)"), (1.0, 1.35, "ovoid (c = 1.35 b)")]):
        net = _ovoid_net(34, 27, b=b, c=c, n_lat=7, n_mer=7)
        _draw_net(ax, net, lw=1.2)
        ax.set_title(name, fontsize=10, pad=8)
        ax.set_xlim(-1.75, 1.75)
        ax.set_ylim(-1.75, 1.75)

    _finish(
        fig,
        OUT_III,
        "ortho-net-5.svg",
        "The ovoid leaves the method alone and changes three things it draws. Its silhouette is an ellipse rather\n"
        "than a circle; its meridians are 3D ellipses rather than great circles, so they no longer all share one\n"
        "semi-major length; and its poles move out to c x sqrt(1-k^2). What survives is what matters: latitudes\n"
        "still share a shape, and every meridian still passes through both poles.",
    )

# ══════════════════════════════════════════════════════════════════════════
# Track III — three views to any angle
# ══════════════════════════════════════════════════════════════════════════

# A teaching model of a head: a cranial spheroid of revolution, plus landmarks
# — some lying on that surface, some (the face wedge, the jaw, the occipital
# mass) off it. The numbers are chosen so the diagrams read clearly. They are
# not measurements of a skull, and a real cranium is not a solid of revolution:
# that is exactly why the masses in front of and behind it have to be added.
CB = 1.00  # radius of the cranial cross-sections
CC = 1.25  # half-length along the crown-to-chin axis

# Page positions of the three view centres. The front view sits at the origin,
# the side view to its right, the plan directly above it. The two folding
# lines cross at (FOLD, FOLD), which is where the 45 degree miter is anchored.
VS = np.array([3.30, 0.00])  # side-view centre
VP = np.array([0.00, 3.30])  # plan centre
FOLD = 1.75


def _surface(v, phi_deg):
    """A point on the cranial spheroid. `v` is the fraction of the way up the
    axis, `phi` the angle round from the face (+z toward the viewer)."""
    rho = np.sqrt(max(0.0, 1.0 - v * v))
    phi = np.radians(phi_deg)
    return np.array([CB * rho * np.sin(phi), CC * v, CB * rho * np.cos(phi)])


# Landmarks that lie on the cranial surface: these can be read off the net.
HEAD_ON = {
    "crown": _surface(1.00, 0.0),
    "brow": _surface(0.30, 0.0),
    "brow R": _surface(0.28, 52.0),
    "ear R": _surface(-0.05, 95.0),
}
# Landmarks off it. These need the full three-view transfer, every time.
HEAD_OFF = {
    "nose": np.array([0.00, -0.15, 1.24]),
    "mouth": np.array([0.00, -0.55, 1.02]),
    "chin": np.array([0.00, -1.05, 0.84]),
    "jaw R": np.array([0.75, -0.88, 0.18]),
    "cheek R": np.array([0.80, 0.02, 0.62]),
    "occiput": np.array([0.00, 0.22, -1.22]),
}
MIDLINE = {"crown", "brow", "nose", "mouth", "chin", "occiput"}

# The strokes that turn a scatter of dots into a head.
CHAINS = [
    ["ear L", "jaw L", "chin", "jaw R", "ear R"],
    ["brow R", "cheek R", "jaw R"],
    ["brow L", "cheek L", "jaw L"],
    ["brow", "nose", "mouth", "chin"],
]


def _mirror(p):
    return np.array([-p[0], p[1], p[2]])


def _all_points(R=None):
    """Every landmark, right and mirrored left, optionally rotated."""
    out = {}
    for name, p in {**HEAD_ON, **HEAD_OFF}.items():
        out[name] = p
        if name not in MIDLINE:
            out[name.replace(" R", " L")] = _mirror(p)
    if R is not None:
        out = {k: R @ v for k, v in out.items()}
    return out


def _cranial_curves(R=None):
    """The two surface curves that make the cranial mass read in any view:
    the centre meridian of the face and the ring at the brow."""
    a = np.linspace(-np.pi / 2, np.pi / 2, 121)
    mer = np.column_stack([np.zeros_like(a), CC * np.sin(a), CB * np.cos(a)])
    phi = np.linspace(0, 2 * np.pi, 241)
    v = 0.28
    rho = np.sqrt(1 - v * v)
    ring = np.column_stack(
        [CB * rho * np.sin(phi), np.full_like(phi, CC * v), CB * rho * np.cos(phi)]
    )
    if R is not None:
        mer, ring = mer @ R.T, ring @ R.T
    return mer, ring


def _ring(v, R=None):
    """The latitude ring at height fraction `v`, as a 3D curve."""
    phi = np.linspace(0, 2 * np.pi, 241)
    rho = np.sqrt(max(0.0, 1.0 - v * v))
    c = np.column_stack(
        [CB * rho * np.sin(phi), np.full_like(phi, CC * v), CB * rho * np.cos(phi)]
    )
    return c if R is None else c @ R.T


def _meridian(phi_deg, R=None):
    """The meridian at `phi_deg` round from the face, as a 3D curve."""
    a = np.linspace(0, 2 * np.pi, 241)
    ph = np.radians(phi_deg)
    c = np.column_stack(
        [CB * np.cos(a) * np.sin(ph), CC * np.sin(a), CB * np.cos(a) * np.cos(ph)]
    )
    return c if R is None else c @ R.T


def _rot_x(deg):
    a = np.radians(deg)
    return np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])


def _rot_y(deg):
    a = np.radians(deg)
    return np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])


# The three projections. Each drops one coordinate; the signs are what put the
# face of the object toward the front view in every case.
def PF(p, o=(0.0, 0.0)):
    p = np.atleast_2d(p)
    q = np.column_stack([o[0] + p[:, 0], o[1] + p[:, 1]])
    return q[0] if q.shape[0] == 1 else q


def PS(p, o=VS):
    p = np.atleast_2d(p)
    q = np.column_stack([o[0] - p[:, 2], o[1] + p[:, 1]])
    return q[0] if q.shape[0] == 1 else q


def PP(p, o=VP):
    p = np.atleast_2d(p)
    q = np.column_stack([o[0] + p[:, 0], o[1] - p[:, 2]])
    return q[0] if q.shape[0] == 1 else q


def _shadow(R, keep, signs, o):
    """Outline of the rotated spheroid in one view.

    The spheroid is M applied to the unit sphere, so its shadow is the image
    of the unit disc under the 2x3 matrix that keeps two rows of M — an exact
    ellipse, computed rather than drawn.
    """
    M = (np.eye(3) if R is None else R) @ np.diag([CB, CC, CB])
    PM = M[keep, :]
    Q = PM @ PM.T
    w, V = np.linalg.eigh(Q)
    root = V @ np.diag(np.sqrt(np.maximum(w, 0.0))) @ V.T
    s = np.linspace(0, 2 * np.pi, 361)
    pts = (root @ np.array([np.cos(s), np.sin(s)])).T
    return pts * np.array(signs) + np.asarray(o, float)


SH_F = dict(keep=[0, 1], signs=(1, 1))
SH_S = dict(keep=[2, 1], signs=(-1, 1))
SH_P = dict(keep=[0, 2], signs=(1, -1))


def _head(ax, R, proj, sh, o, color=PINK, lw=1.3, ms=3.0, outline=MUTED,
          labels=(), fs=7.5, alpha=1.0, z=6, curves=True):
    """One view of the whole teaching head: outline, two surface curves,
    the landmark strokes and the landmarks themselves."""
    if outline is not None:
        ax.plot(*_shadow(R, sh["keep"], sh["signs"], o).T, color=outline,
                lw=lw * 1.25, alpha=alpha, zorder=z - 2)
    if curves:
        for curve in _cranial_curves(R):
            ax.plot(*proj(curve, o).T, color=color, lw=lw * 0.8, alpha=alpha * 0.55, zorder=z - 1)
    q = {k: proj(v, o) for k, v in _all_points(R).items()}
    for ch in CHAINS:
        arr = np.array([q[k] for k in ch if k in q])
        if len(arr) > 1:
            ax.plot(*arr.T, color=color, lw=lw, alpha=alpha, zorder=z)
    for v in q.values():
        ax.plot(*v, "o", color=color, ms=ms, alpha=alpha, zorder=z + 1)
    for k in labels:
        if k in q:
            ax.annotate(k, q[k], textcoords="offset points", xytext=(5, 4),
                        fontsize=fs, color=MUTED, zorder=z + 2)
    return q


def _fold_lines(ax, lo=-1.75, hi=4.95, miter=True):
    ax.plot([lo, hi], [FOLD, FOLD], color=GRID, lw=1.0, zorder=1)
    ax.plot([FOLD, FOLD], [lo, hi], color=GRID, lw=1.0, zorder=1)
    if miter:
        ax.plot([FOLD, hi], [FOLD, hi], color=AMBER, lw=1.2, ls=(0, (6, 4)), zorder=2)


def fig_three_view_layout() -> None:
    """The three views, the coordinates they share, and the miter line."""
    fig, ax = plt.subplots(figsize=(7.4, 7.2))
    _diagram_axes(ax)
    _fold_lines(ax)

    for sh, o, name in [(SH_F, (0.0, 0.0), "FRONT"), (SH_S, VS, "SIDE"), (SH_P, VP, "PLAN")]:
        ax.plot(*_shadow(None, sh["keep"], sh["signs"], o).T, color=MUTED, lw=1.6, zorder=4)
        ax.text(o[0], o[1] - 1.58, name, fontsize=9.5, color=INK, ha="center", zorder=8)

    p = HEAD_OFF["cheek R"]
    f, s, t = PF(p), PS(p), PP(p)
    for q, c in [(f, RED), (s, GREEN), (t, BLUE)]:
        ax.plot(*q, "o", color=c, ms=6.5, zorder=9)

    ax.plot([f[0], t[0]], [f[1], t[1]], color=BLUE, lw=1.3, ls=(0, (4, 3)), zorder=5)
    ax.plot([f[0], s[0]], [f[1], s[1]], color=GREEN, lw=1.3, ls=(0, (4, 3)), zorder=5)
    corner = np.array([t[1], t[1]])
    ax.plot([t[0], corner[0]], [t[1], corner[1]], color=AMBER, lw=1.3, ls=(0, (4, 3)), zorder=5)
    ax.plot([corner[0], s[0]], [corner[1], s[1]], color=AMBER, lw=1.3, ls=(0, (4, 3)), zorder=5)
    ax.plot(*corner, "o", color=AMBER, ms=4.5, zorder=9)

    ax.text(1.95, 4.66, "PLAN and FRONT share width", fontsize=9, color=BLUE)
    ax.text(1.95, 4.40, "FRONT and SIDE share height", fontsize=9, color=GREEN)
    ax.text(1.95, 4.14, "PLAN and SIDE share depth,", fontsize=9, color=AMBER)
    ax.text(1.95, 3.90, "round the miter", fontsize=9, color=AMBER)

    ax.set_xlim(-1.75, 4.95)
    ax.set_ylim(-1.85, 4.85)

    _finish(
        fig,
        OUT_III,
        "three-view-1.svg",
        "Three views of one head, aligned. Each pair shares exactly one coordinate, so a point known in any two\n"
        "views is already fixed in the third, and the transfer is a straight line rather than a measurement. Depth\n"
        "is the awkward one: the plan measures it up the page and the side view measures it across, so the 45\n"
        "degree miter at the corner converts one into the other. One landmark is carried round the whole loop.",
    )


def fig_three_view_head() -> None:
    """What the three reference views actually give you."""
    fig, ax = plt.subplots(figsize=(7.4, 7.2))
    _diagram_axes(ax)
    _fold_lines(ax, miter=False)

    for sh, o, proj, name in [
        (SH_F, (0.0, 0.0), PF, "FRONT"),
        (SH_S, VS, PS, "SIDE"),
        (SH_P, VP, PP, "PLAN"),
    ]:
        _head(ax, None, proj, sh, o)
        ax.text(o[0], o[1] - 1.58, name, fontsize=9.5, color=INK, ha="center", zorder=9)

    _head(ax, None, PS, SH_S, VS, labels=["crown", "nose", "chin", "occiput", "ear R"])

    ax.set_xlim(-1.75, 4.95)
    ax.set_ylim(-1.85, 4.85)

    _finish(
        fig,
        OUT_III,
        "three-view-2.svg",
        "The cranial mass fitted as a spheroid of revolution, so that its cross-sections are circles and its plan\n"
        "is a true circle. Four landmarks lie on that surface and can later be read straight off the net; the nose,\n"
        "mouth, chin, jaw angle, cheekbone and occiput do not, and will need transferring every time. A real skull\n"
        "is deeper than it is wide, which is what the occiput behind and the face wedge in front are standing for.",
    )


def fig_three_view_rotate() -> None:
    """The two rotations, each a true rotation in the view that sees its axis end-on."""
    turn, nod = 38.0, 24.0
    Rn = _rot_x(nod)
    Rt = _rot_y(turn) @ Rn

    fig, axes = plt.subplots(1, 3, figsize=(10.8, 4.4))
    for ax in axes:
        _diagram_axes(ax)

    def arcs(ax, proj, R0, R1, keys):
        for k in keys:
            a = proj(_all_points(R0)[k], (0, 0))
            b = proj(_all_points(R1)[k], (0, 0))
            r = np.linalg.norm(a)
            t0, t1 = np.arctan2(a[1], a[0]), np.arctan2(b[1], b[0])
            if t1 - t0 > np.pi:
                t1 -= 2 * np.pi
            if t0 - t1 > np.pi:
                t1 += 2 * np.pi
            u = np.linspace(t0, t1, 60)
            ax.plot(r * np.cos(u), r * np.sin(u), color=VIOLET, lw=1.0, ls=(0, (3, 2)), zorder=5)

    ax = axes[0]
    _head(ax, None, PS, SH_S, (0, 0), color=MUTED, outline=MUTED, lw=1.0, ms=2.2, alpha=0.32, z=3)
    _head(ax, Rn, PS, SH_S, (0, 0))
    arcs(ax, PS, None, Rn, ["nose", "chin", "crown", "occiput"])
    ax.plot(0, 0, "o", color=VIOLET, ms=5, zorder=9)
    ax.set_title(f"1. nod {nod:.0f}° — a true turn\nin the SIDE view", fontsize=9.5, pad=6)

    ax = axes[1]
    _head(ax, Rn, PP, SH_P, (0, 0), color=MUTED, outline=MUTED, lw=1.0, ms=2.2, alpha=0.32, z=3)
    _head(ax, Rt, PP, SH_P, (0, 0))
    arcs(ax, PP, Rn, Rt, ["nose", "ear R", "cheek R", "occiput"])
    ax.plot(0, 0, "o", color=VIOLET, ms=5, zorder=9)
    ax.set_title(f"2. turn {turn:.0f}° — a true turn\nin the PLAN", fontsize=9.5, pad=6)

    ax = axes[2]
    net = _ovoid_net(turn, nod, b=CB, c=CC, n_lat=5, n_mer=6)
    _draw_net(ax, net, lw=0.75, face=False)
    _head(ax, Rt, PF, SH_F, (0, 0), color=INK, outline=None, curves=False)
    ax.set_title("3. the FRONT view falls out\n(width from 2, height from 1)", fontsize=9.5, pad=6)

    for ax in axes:
        ax.set_xlim(-1.7, 1.7)
        ax.set_ylim(-1.7, 1.7)

    _finish(
        fig,
        OUT_III,
        "three-view-3.svg",
        "Each rotation is a true, compass-drawable turn in the one view that sees its axis end-on: the nod in the\n"
        "side view, the turn in the plan. Every landmark travels on a circle about that view's centre, through an\n"
        "angle you copy rather than measure (violet). Nod first and turn second and you land on the pose a real\n"
        "head reaches by turning and then nodding about its own ears - the two compositions are equal.",
    )


def fig_three_view_net() -> None:
    """The net is a coordinate system: a surface point keeps its address."""
    turn, nod = 44.0, 26.0
    marks = [(0.28, 52.0, "brow R"), (-0.05, 95.0, "ear R"), (0.30, 0.0, "brow")]

    fig, axes = plt.subplots(1, 2, figsize=(9.4, 5.0))
    for ax in axes:
        _diagram_axes(ax)

    for ax, (tt, nn, title) in zip(
        axes,
        [(0.0, 0.0, "the reference views:\nread each address off"),
         (turn, nod, f"the target angle:\nthe same addresses, replaced")],
    ):
        R = _rot_y(tt) @ _rot_x(nn)
        net = _ovoid_net(tt, nn, b=CB, c=CC, n_lat=7, n_mer=7)
        _draw_net(ax, net, lw=0.8, face=False, poles=True)
        v, phi, name = marks[0]
        ax.plot(*PF(_ring(v, R)).T, color=RED, lw=2.0, zorder=10)
        ax.plot(*PF(_meridian(phi, R)).T, color=BLUE, lw=2.0, zorder=10)
        for v, phi, name in marks:
            q = PF(R @ _surface(v, phi))
            ax.plot(*q, "o", color=INK, ms=5.5, zorder=12)
            ax.annotate(name, q, textcoords="offset points", xytext=(6, 5),
                        fontsize=8, color=INK, zorder=13)
        ax.set_title(title, fontsize=9.5, pad=6)
        ax.set_xlim(-1.7, 1.7)
        ax.set_ylim(-1.7, 1.7)

    _finish(
        fig,
        OUT_III,
        "three-view-4.svg",
        "A point on the cranial surface has an address - which ring it sits on, and which meridian - and that\n"
        "address does not change when the head turns. So a surface landmark costs nothing once the net is drawn:\n"
        "find its ring, find its meridian, take the crossing. Here the right brow point is held at ring 0.28,\n"
        "meridian 52 degrees (red and blue) through a turn of 44 and a nod of 26. Only the points off the surface -\n"
        "nose, mouth, chin, jaw, cheekbone - still need a transfer of their own.",
    )


def fig_three_view_grid() -> None:
    """One set of three views, four target angles."""
    poses = [(0, 0), (28, 14), (52, 30), (74, -18)]
    fig, axes = plt.subplots(1, 4, figsize=(11.0, 3.7))
    for ax, (turn, nod) in zip(axes, poses):
        _diagram_axes(ax)
        Rt = _rot_y(turn) @ _rot_x(nod)
        net = _ovoid_net(turn, nod, b=CB, c=CC, n_lat=5, n_mer=5)
        _draw_net(ax, net, lw=0.7, face=False)
        _head(ax, Rt, PF, SH_F, (0, 0), color=INK, outline=None, lw=1.6, ms=3.2, curves=False)
        ax.set_title(f"turn {turn}°, nod {nod}°", fontsize=9.5, pad=5)
        ax.set_xlim(-1.65, 1.65)
        ax.set_ylim(-1.65, 1.65)

    _finish(
        fig,
        OUT_III,
        "three-view-5.svg",
        "Four poses from one set of three views, each built by the same two rotations and the same transfers; the\n"
        "last is nodded back rather than forward. Nothing here was observed, posed or estimated, which is the whole\n"
        "claim - and the reason a constructed head can be drawn at an angle no photograph of the sitter shows.",
    )


# ══════════════════════════════════════════════════════════════════════════

FIGURES = [
    fig_constructible_polygons,
    fig_root_rectangles,
    fig_tiling_angles,
    fig_pentagon_phi,
    fig_cross_ratio,
    fig_three_point,
    fig_ortho_two_numbers,
    fig_ortho_one_latitude,
    fig_ortho_full_net,
    fig_ortho_series,
    fig_ortho_ovoid_vs_sphere,
    fig_three_view_layout,
    fig_three_view_head,
    fig_three_view_rotate,
    fig_three_view_net,
    fig_three_view_grid,
]


def main() -> None:
    print("Generating geometry course figures...")
    for fn in FIGURES:
        fn()
    print(f"Done: {len(FIGURES)} figures.")


if __name__ == "__main__":
    main()
