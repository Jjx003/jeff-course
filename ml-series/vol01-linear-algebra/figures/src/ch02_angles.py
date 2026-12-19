"""Chapter 2: the geometry of the dot product.
 - ch02_sign:        acute / right / obtuse angles and the sign of u.v, drawn as shadows
 - ch02_dial:        rotate a unit vector v around a unit u; u.v traces out cos(theta)
 - ch02_projection:  (a) projecting u onto the line of v, (b) coordinates in a tilted
                     orthonormal basis are dot products
 - ch02_random_angles: angles between random vectors pile up at 90 degrees as D grows
 - ch02_cauchy:      (a) u.v never escapes the wedge |u.v| <= |u||v| (random pairs),
                     (b) the triangle inequality
Every number drawn is computed here (seeded RNG)."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "shared"))
import numpy as np
import lmstyle as lm
import matplotlib.pyplot as plt
from matplotlib.patches import Arc, Polygon

lm.setup(accent="1A5276")


def arrow(ax, start, end, color, lw=2.0, ls="-", alpha=1.0, z=3, head=0.5):
    ax.annotate("", xy=end, xytext=start,
                arrowprops=dict(arrowstyle=f"-|>,head_length={head},head_width={head*0.5}",
                                color=color, lw=lw, ls=ls, alpha=alpha,
                                shrinkA=0, shrinkB=0), zorder=z)


def bare(ax, lo, hi):
    ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1])
    ax.set_aspect("equal"); ax.axis("off")


def right_angle(ax, corner, d1, d2, s=0.18, color="#777777"):
    d1 = np.asarray(d1, float) / np.linalg.norm(d1)
    d2 = np.asarray(d2, float) / np.linalg.norm(d2)
    c = np.asarray(corner, float)
    pts = np.array([c + s * d1, c + s * d1 + s * d2, c + s * d2])
    ax.plot(pts[:, 0], pts[:, 1], color=color, lw=0.7, zorder=4)


def angle_arc(ax, center, r, a0, a1, color, lw=1.0):
    ax.add_patch(Arc(center, 2 * r, 2 * r, theta1=a0, theta2=a1, color=color, lw=lw, zorder=4))


# ------------------------------------------------------------------ sign
def fig_sign():
    fig, axes = plt.subplots(1, 3, figsize=(lm.WIDTHS["wide"], 2.2))
    u = np.array([2.6, 0.0])
    cases = [(50, r"$\mathbf{u}\cdot\mathbf{v} > 0$", "shadow points along $\\mathbf{u}$", lm.GREEN),
             (90, r"$\mathbf{u}\cdot\mathbf{v} = 0$", "no shadow at all", lm.GRAY),
             (135, r"$\mathbf{u}\cdot\mathbf{v} < 0$", "shadow points backwards", lm.CORAL)]
    labels = ["(a) acute angle", "(b) right angle", "(c) obtuse angle"]
    for ax, (deg, eq, note, col), lab in zip(axes, cases, labels):
        th = np.radians(deg)
        v = 1.9 * np.array([np.cos(th), np.sin(th)])
        foot = (v @ u) / (u @ u) * u
        bare(ax, (-1.75, -0.75), (3.0, 2.35))
        ax.plot([-1.7, 2.95], [0, 0], color="#DDDDDD", lw=0.8, zorder=1)  # the line of u
        # shadow segment on u's line
        if abs(foot[0]) > 1e-9:
            ax.plot([0, foot[0]], [0, 0], color=col, lw=5, alpha=0.55, solid_capstyle="butt", zorder=2)
        ax.plot([v[0], foot[0]], [v[1], foot[1]], color=lm.GRAY, lw=0.8, ls=(0, (3, 2)), zorder=2)
        if deg != 90:
            right_angle(ax, foot, [0, 1], [1 if foot[0] < 0 else -1, 0], s=0.14)
        arrow(ax, (0, 0), u, lm.ACCENT, lw=2.0)
        arrow(ax, (0, 0), v, lm.PURPLE, lw=2.0)
        angle_arc(ax, (0, 0), 0.42, 0, deg, lm.INK, lw=0.8)
        ax.text(0.6 * np.cos(np.radians(min(deg, 100)) * 0.6), 0.6 * np.sin(np.radians(min(deg, 100)) * 0.6) + 0.05,
                r"$\theta$", fontsize=8.5, ha="center", va="center")
        ax.text(u[0] + 0.05, -0.2, r"$\mathbf{u}$", color=lm.ACCENT, fontsize=10, va="top", ha="right")
        if deg == 90:
            ax.text(0.15, v[1] - 0.1, r"$\mathbf{v}$", color=lm.PURPLE, fontsize=10, ha="left", va="top")
        else:
            ax.text(v[0] + (0.12 if deg < 90 else -0.12), v[1] + 0.05, r"$\mathbf{v}$", color=lm.PURPLE,
                    fontsize=10, ha="left" if deg < 90 else "right", va="bottom")
        ax.text(0.6, -0.42, eq, fontsize=8.5, ha="center", va="top")
        ax.text(0.6, 2.35, lab, fontsize=8.5, ha="center", va="top")
        if deg != 90:
            ax.text(foot[0] / 2, -0.1, "shadow", fontsize=7, color=col, ha="center", va="top")
    plt.subplots_adjust(wspace=0.05, left=0.01, right=0.99, bottom=0.02, top=0.98)
    lm.save(fig, __file__, "ch02_sign")


# ------------------------------------------------------------------ dial
def fig_dial():
    fig = plt.figure(figsize=(lm.WIDTHS["text"], 2.05))
    from matplotlib.colors import LinearSegmentedColormap
    cm = LinearSegmentedColormap.from_list("dial", [lm.BLUE, "#A7ACB3", lm.CORAL])
    angles = np.arange(0, 360, 30)
    # (a) the dial
    ax = fig.add_axes([0.0, 0.03, 0.42, 0.86])
    bare(ax, (-1.35, -1.3), (1.45, 1.3))
    t = np.linspace(0, 2 * np.pi, 300)
    ax.plot(np.cos(t), np.sin(t), color="#E3E3E3", lw=0.8, zorder=1)
    for a in angles:
        th = np.radians(a)
        c = np.cos(th)
        col = cm((1 - c) / 2)  # positive -> blue, zero -> pale, negative -> coral
        if a == 0:
            continue
        arrow(ax, (0, 0), (np.cos(th), np.sin(th)), col, lw=1.1, head=0.35, z=2)
        ax.text(1.2 * np.cos(th), 1.18 * np.sin(th), f"{c:+.2f}".replace("+0.00", "0").replace("-0.00", "0"),
                fontsize=6.5, ha="center", va="center", color=col)
    arrow(ax, (0, 0), (1, 0), lm.INK, lw=2.2, head=0.4, z=5)
    ax.text(0.62, -0.16, r"$\mathbf{u}$", fontsize=9.5, ha="center", va="center", color=lm.INK)
    ax.text(1.2, 0.0, "+1", fontsize=6.5, ha="center", va="center", color=cm(0.0))
    fig.text(0.01, 0.98, r"(a) $\mathbf{u}\cdot\mathbf{v}$ for unit arrows", fontsize=8.5, va="top")
    # (b) the curve
    ax = fig.add_axes([0.53, 0.2, 0.45, 0.62])
    tt = np.linspace(0, 360, 400)
    ax.plot(tt, np.cos(np.radians(tt)), color=lm.GRAY, lw=1.2, zorder=1)
    ax.axhline(0, color="#CCCCCC", lw=0.6, zorder=0)
    for a in np.arange(0, 361, 30):
        c = np.cos(np.radians(a))
        ax.scatter([a], [c], s=16, color=cm((1 - c) / 2), zorder=3, edgecolor="white", lw=0.4)
    ax.set_xticks([0, 90, 180, 270, 360])
    ax.set_xticklabels(["0°", "90°", "180°", "270°", "360°"])
    ax.set_yticks([-1, 0, 1])
    ax.set_xlim(-8, 368); ax.set_ylim(-1.15, 1.15)
    ax.set_xlabel(r"angle $\theta$ from $\mathbf{u}$ to $\mathbf{v}$")
    ax.text(185, 0.75, r"$\mathbf{u}\cdot\mathbf{v}=\cos\theta$", fontsize=8.5, ha="center")
    fig.text(0.53, 0.98, r"(b) the same numbers against $\theta$", fontsize=8.5, va="top")
    lm.save(fig, __file__, "ch02_dial")


# ------------------------------------------------------------------ projection
def fig_projection():
    fig, axes = plt.subplots(1, 2, figsize=(lm.WIDTHS["text"], 2.45))
    # (a) project u onto the line of v
    ax = axes[0]
    u = np.array([1.0, 3.0]); v = np.array([3.0, 1.0])
    c = (u @ v) / (v @ v); p = c * v; r = u - p
    bare(ax, (-0.9, -0.7), (3.8, 3.4))
    L = np.array([-0.6, 3.75])
    ax.plot(L, L / 3, color="#DDDDDD", lw=0.8, zorder=1)
    # sun rays, perpendicular to v
    n = np.array([-1.0, 3.0]) / np.sqrt(10)
    for s in np.linspace(-0.3, 3.5, 9):
        base = s * v / np.linalg.norm(v)
        ax.plot([base[0], base[0] + 3.3 * n[0]], [base[1], base[1] + 3.3 * n[1]],
                color=lm.GOLD, lw=0.5, alpha=0.35, zorder=0)
    ax.plot([u[0], p[0]], [u[1], p[1]], color=lm.GRAY, lw=0.9, ls=(0, (3, 2)), zorder=2)
    right_angle(ax, p, -v, r, s=0.2)
    arrow(ax, (0, 0), v, lm.PURPLE, lw=1.6, alpha=0.9)
    arrow(ax, (0, 0), u, lm.ACCENT, lw=2.0)
    arrow(ax, (0, 0), p, lm.GREEN, lw=3.0, z=4)
    arrow(ax, p, u, lm.CORAL, lw=1.6, z=4)
    ax.text(0.28, 1.6, r"$\mathbf{u}$", color=lm.ACCENT, fontsize=10, ha="right")
    ax.text(3.05, 1.17, r"$\mathbf{v}$", color=lm.PURPLE, fontsize=10)
    ax.text(1.25, 0.1, r"$\mathbf{p}$", color=lm.GREEN, fontsize=10, ha="left", va="top")
    ax.text(1.55, 1.95, r"$\mathbf{r}=\mathbf{u}-\mathbf{p}$", color=lm.CORAL, fontsize=8.5, ha="left")
    ax.text(1.45, -0.6, r"$\mathbf{p}=0.6\,\mathbf{v}=(1.8,\,0.6)$", fontsize=8.5, ha="center")
    ax.text(-0.85, 3.4, "(a) the shadow of $\\mathbf{u}$ on $\\mathbf{v}$", fontsize=8.5, va="top")
    # (b) coordinates in a tilted orthonormal basis
    ax = axes[1]
    bare(ax, (-1.2, -0.7), (3.4, 3.4))
    phi = np.radians(30)
    e1 = np.array([np.cos(phi), np.sin(phi)]); e2 = np.array([-np.sin(phi), np.cos(phi)])
    x = np.array([2.2, 2.4])
    a1, a2 = x @ e1, x @ e2
    for e in (e1, e2):
        ax.plot([-1.0 * e[0], 3.6 * e[0]], [-1.0 * e[1], 3.6 * e[1]], color="#DDDDDD", lw=0.8, zorder=1)
    ax.plot([x[0], a1 * e1[0]], [x[1], a1 * e1[1]], color=lm.GRAY, lw=0.8, ls=(0, (3, 2)))
    ax.plot([x[0], a2 * e2[0]], [x[1], a2 * e2[1]], color=lm.GRAY, lw=0.8, ls=(0, (3, 2)))
    right_angle(ax, a1 * e1, -e1, e2, s=0.16); right_angle(ax, a2 * e2, -e2, e1, s=0.16)
    ax.plot([0, a1 * e1[0]], [0, a1 * e1[1]], color=lm.GREEN, lw=5, alpha=0.4, solid_capstyle="butt")
    ax.plot([0, a2 * e2[0]], [0, a2 * e2[1]], color=lm.GOLD, lw=5, alpha=0.5, solid_capstyle="butt")
    arrow(ax, (0, 0), e1, lm.INK, lw=1.8); arrow(ax, (0, 0), e2, lm.INK, lw=1.8)
    ax.scatter(*x, s=22, color=lm.ACCENT, zorder=6)
    ax.text(x[0] + 0.1, x[1] + 0.08, r"$\mathbf{x}=(2.2,\,2.4)$", color=lm.ACCENT, fontsize=8.5,
            ha="center", va="bottom")
    ax.text(e1[0] + 0.12, e1[1] - 0.12, r"$\mathbf{q}_1$", fontsize=9.5, ha="left", va="top")
    ax.text(e2[0] - 0.12, e2[1] - 0.05, r"$\mathbf{q}_2$", fontsize=9.5, ha="right", va="top")
    ax.text(a1 * e1[0] + 0.12, a1 * e1[1] - 0.1, rf"$\mathbf{{x}}\cdot\mathbf{{q}}_1={a1:.2f}$",
            fontsize=8, color=lm.GREEN, ha="left", va="top")
    ax.text(a2 * e2[0] - 0.1, a2 * e2[1] + 0.05, rf"$\mathbf{{x}}\cdot\mathbf{{q}}_2={a2:.2f}$",
            fontsize=8, color=lm.WARN, ha="right", va="bottom")
    ax.text(-1.15, 3.4, "(b) coordinates are shadows", fontsize=8.5, va="top")
    print("tilted coords", a1, a2, "check", a1 * e1 + a2 * e2)
    plt.subplots_adjust(wspace=0.04, left=0.0, right=1.0, bottom=0.0, top=1.0)
    lm.save(fig, __file__, "ch02_projection")


# ------------------------------------------------------------------ random angles
def fig_random_angles():
    rng = np.random.default_rng(2)
    Ds = [2, 10, 100, 1000]
    fig, axes = plt.subplots(1, 4, figsize=(lm.WIDTHS["wide"], 1.8), sharey=False)
    bins = np.arange(0, 181, 3)
    for ax, D in zip(axes, Ds):
        U = rng.uniform(-1, 1, (20000, D)); V = rng.uniform(-1, 1, (20000, D))
        cos = (U * V).sum(1) / np.linalg.norm(U, axis=1) / np.linalg.norm(V, axis=1)
        ang = np.degrees(np.arccos(np.clip(cos, -1, 1)))
        ax.hist(ang, bins=bins, color=lm.ACCENT, alpha=0.8, lw=0)
        ax.axvline(90, color=lm.CORAL, lw=0.8, ls=(0, (3, 2)))
        ax.set_xlim(0, 180); ax.set_xticks([0, 90, 180]); ax.set_xticklabels(["0°", "90°", "180°"])
        ax.set_yticks([]); ax.spines["left"].set_visible(False)
        frac = np.mean(np.abs(ang - 90) < 5)
        ax.set_title(f"$D={D}$", fontsize=9, pad=12)
        ax.text(0.5, 1.02, f"{100*frac:.0f}% within 5° of 90°", transform=ax.transAxes, fontsize=7,
                va="bottom", ha="center", color=lm.GRAY)
        print(D, "mean", ang.mean(), "sd", ang.std(), "frac within 5", frac,
              "range", ang.min(), ang.max())
    axes[0].set_xlabel("angle between two random vectors", fontsize=8, loc="left")
    plt.subplots_adjust(wspace=0.22, left=0.01, right=0.99, bottom=0.25, top=0.8)
    lm.save(fig, __file__, "ch02_random_angles")


# ------------------------------------------------------------------ Cauchy-Schwarz
def fig_cauchy():
    rng = np.random.default_rng(7)
    fig, axes = plt.subplots(1, 2, figsize=(lm.WIDTHS["text"], 2.3),
                             gridspec_kw=dict(width_ratios=[1.15, 1]))
    ax = axes[0]
    D = 5
    U = rng.normal(size=(500, D)) * rng.uniform(0.2, 1.0, (500, 1))
    V = rng.normal(size=(500, D)) * rng.uniform(0.2, 1.0, (500, 1))
    x = np.linalg.norm(U, axis=1) * np.linalg.norm(V, axis=1)
    y = (U * V).sum(1)
    assert np.all(np.abs(y) <= x + 1e-12)
    m = 6.5
    ax.fill_between([0, m], [0, -m], [0, m], color=lm.ACCENT, alpha=0.06, lw=0)
    ax.plot([0, m], [0, m], color=lm.ACCENT, lw=1.0)
    ax.plot([0, m], [0, -m], color=lm.ACCENT, lw=1.0)
    ax.scatter(x, y, s=4, color=lm.GRAY, alpha=0.6, lw=0, zorder=2)
    # parallel pairs land exactly on the edges
    for k in [0.8, 2.2, 4.0, 5.6]:
        ax.scatter([k], [k], s=16, color=lm.GREEN, zorder=3)
        ax.scatter([k * 0.9], [-k * 0.9], s=16, color=lm.CORAL, zorder=3)
    ax.set_xlim(0, m); ax.set_ylim(-m, m)
    ax.set_xlabel(r"$\|\mathbf{u}\|\,\|\mathbf{v}\|$")
    ax.set_ylabel(r"$\mathbf{u}\cdot\mathbf{v}$", labelpad=1)
    ax.set_xticks([0, 2, 4, 6]); ax.set_yticks([-6, -3, 0, 3, 6])
    ax.text(2.4, 4.4, "same direction", fontsize=7.5, color=lm.GREEN, rotation=0, ha="right")
    ax.text(2.6, -4.6, "opposite", fontsize=7.5, color=lm.CORAL, ha="right")
    ax.text(0.0, 1.06, "(a) 500 random pairs in $\\mathbb{R}^5$", transform=ax.transAxes, fontsize=8.5)
    # (b) triangle inequality
    ax = axes[1]
    u = np.array([2.6, 0.5]); v = np.array([0.6, 1.7])
    bare(ax, (-0.2, -0.55), (3.45, 2.6))
    ax.fill([0, u[0], u[0] + v[0]], [0, u[1], u[1] + v[1]], color=lm.GOLD, alpha=0.12, lw=0)
    arrow(ax, (0, 0), u, lm.CORAL, lw=2.0)
    arrow(ax, u, u + v, lm.GREEN, lw=2.0)
    arrow(ax, (0, 0), u + v, lm.ACCENT, lw=2.2)
    ax.text(1.4, 0.05, r"$\mathbf{u}$", color=lm.CORAL, fontsize=10, va="top")
    ax.text(u[0] + v[0] / 2 + 0.1, u[1] + v[1] / 2, r"$\mathbf{v}$", color=lm.GREEN, fontsize=10)
    ax.text(1.15, 1.35, r"$\mathbf{u}+\mathbf{v}$", color=lm.ACCENT, fontsize=10, ha="right")
    nu, nv, ns = np.linalg.norm(u), np.linalg.norm(v), np.linalg.norm(u + v)
    ax.text(1.65, -0.42, rf"$\|\mathbf{{u}}+\mathbf{{v}}\|={ns:.2f}\ \leq\ {nu:.2f}+{nv:.2f}$",
            fontsize=8, ha="center")
    ax.text(-0.15, 2.6, "(b) the direct route is shortest", fontsize=8.5, va="top")
    plt.subplots_adjust(wspace=0.32, left=0.12, right=0.99, bottom=0.17, top=0.9)
    lm.save(fig, __file__, "ch02_cauchy")


if __name__ == "__main__":
    fig_sign()
    fig_dial()
    fig_projection()
    fig_random_angles()
    fig_cauchy()
