#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["matplotlib>=3.9", "numpy>=1.26"]
# ///
"""Generate the computed figures for the Number Theory course.

Run with:

    uv run tools/course-figures/number_theory_figures.py

Figures are written as SVG into `static/courses/number-theory/`. Set
FIG_PREVIEW_DIR to also write PNG previews there while iterating.

Every number drawn below is computed here, by the same rule the module states
in prose: Euclid's algorithm, a sieve, reduction mod n, Legendre symbols by
Euler's criterion, Hensel's lifting formula, continued-fraction recurrences,
the pentagonal-number recurrence, and so on. Nothing is traced from a
published figure, so a figure cannot drift from the text that cites it.

Plots get a mechanical text check on top of the block-diagram checks in
diagramkit: any two labels whose boxes overlap, or a label that leaves the
canvas, is printed as `  ! name: ...`. Treat that output as a build failure.
"""

from __future__ import annotations

import math
import os
import sys
from fractions import Fraction
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap

sys.path.insert(0, str(Path(__file__).resolve().parent))

OUT = Path(__file__).resolve().parents[2] / "static" / "courses" / "number-theory"

BG = "#f8fafc"
INK = "#0f172a"
MUTED = "#475569"
GRID = "#e2e8f0"
SOFT = "#94a3b8"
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
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 1.0,
        "axes.axisbelow": True,
        "figure.facecolor": BG,
        "axes.facecolor": BG,
        "savefig.facecolor": BG,
        "svg.fonttype": "none",
    }
)

PROBLEMS: list[str] = []


def _text_check(fig, name: str) -> None:
    """Report labels that overlap each other or leave the canvas.

    Collects every visible Text artist in the figure (titles, axis labels,
    tick labels, annotations, legend entries, the caption) and compares their
    rendered boxes pairwise. Tick labels of one axis are allowed to touch each
    other only if they do not actually overlap, same as everything else.
    """
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    W, H = fig.bbox.width, fig.bbox.height
    # Tick labels for ticks outside the view limits exist but are not drawn,
    # so only the ticks inside each axis' view interval are checked.
    ticks, drawn_ticks = set(), set()
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            lo, hi = sorted(axis.get_view_interval())
            for tk in axis.get_major_ticks() + axis.get_minor_ticks():
                for lab in (tk.label1, tk.label2):
                    ticks.add(id(lab))
                    on = lab.get_visible()
                    if on and lo - 1e-9 <= tk.get_loc() <= hi + 1e-9:
                        drawn_ticks.add(id(lab))
    texts = [t for t in fig.findobj(matplotlib.text.Text)
             if t.get_visible() and t.get_text().strip() and t.figure is fig
             and (id(t) not in ticks or id(t) in drawn_ticks)]
    boxes = []
    for t in texts:
        try:
            bb = t.get_window_extent(r)
        except Exception:
            continue
        if bb.width == 0 or bb.height == 0:
            continue
        boxes.append((t.get_text().replace("\n", " / "), bb))
    for s, bb in boxes:
        # A 1.5% margin: raster previews hint glyphs a little wider than the
        # SVG metrics, so a caption that "just fits" here clips in a PNG.
        if bb.x0 < -1 or bb.y0 < -1 or bb.x1 > 0.985 * W or bb.y1 > H + 1:
            msg = f"  ! {name}: {s!r} leaves the canvas"
            print(msg)
            PROBLEMS.append(msg)
    for i, (sa, a) in enumerate(boxes):
        for sb, b in boxes[i + 1:]:
            ox = min(a.x1, b.x1) - max(a.x0, b.x0)
            oy = min(a.y1, b.y1) - max(a.y0, b.y0)
            if ox > 1.0 and oy > 1.0:
                msg = f"  ! {name}: {sa!r} overlaps {sb!r}"
                print(msg)
                PROBLEMS.append(msg)


def _finish(fig, name: str, caption: str) -> None:
    """Lay the axes out above a reserved caption band, then write the SVG."""
    lines = caption.count("\n") + 1
    band_in = 0.16 + 0.165 * lines
    band = band_in / fig.get_figheight()
    if not any(getattr(ax, "_diagram", False) for ax in fig.axes):
        fig.tight_layout(rect=(0.0, band, 1.0, 1.0))
    fig.text(0.012, 0.012, caption, fontsize=9.5, color=MUTED, va="bottom", linespacing=1.5)
    _text_check(fig, name)
    path = OUT / name
    fig.savefig(path, format="svg")
    preview = os.environ.get("FIG_PREVIEW_DIR")
    if preview:
        fig.savefig(Path(preview) / name.replace(".svg", ".png"), dpi=110)
    plt.close(fig)
    print(f"wrote {path.relative_to(OUT.parents[2])}")


import diagramkit  # noqa: E402
from diagramkit import Diagram  # noqa: E402

diagramkit.WRITER = lambda fig, name, caption: _finish(fig, name, caption)


# ==========================================================================
# Shared arithmetic
# ==========================================================================


def sieve(n: int) -> np.ndarray:
    """is_prime[0..n] by the Sieve of Eratosthenes (module 07)."""
    is_p = np.ones(n + 1, dtype=bool)
    is_p[:2] = False
    for p in range(2, int(n ** 0.5) + 1):
        if is_p[p]:
            is_p[p * p :: p] = False
    return is_p


def legendre(a: int, p: int) -> int:
    """Legendre symbol by Euler's criterion (module 15)."""
    a %= p
    if a == 0:
        return 0
    return 1 if pow(a, (p - 1) // 2, p) == 1 else -1


def order(a: int, n: int) -> int:
    k, x = 1, a % n
    while x != 1:
        x = x * a % n
        k += 1
    return k


def mobius(n: int) -> int:
    m, k, p = n, 0, 2
    while p * p <= m:
        if m % p == 0:
            m //= p
            if m % p == 0:
                return 0
            k += 1
        p += 1
    if m > 1:
        k += 1
    return -1 if k % 2 else 1


def partitions(n_max: int) -> list[int]:
    """p(0..n_max) by Euler's pentagonal-number recurrence (module 26)."""
    p = [1] + [0] * n_max
    for n in range(1, n_max + 1):
        total, j = 0, 1
        while True:
            g1, g2 = j * (3 * j - 1) // 2, j * (3 * j + 1) // 2
            if g1 > n:
                break
            sign = 1 if j % 2 else -1
            total += sign * p[n - g1]
            if g2 <= n:
                total += sign * p[n - g2]
            j += 1
        p[n] = total
    return p


def cf_convergents(terms):
    """(p_k, q_k) from the recurrence p_k = a_k p_{k-1} + p_{k-2} (module 22)."""
    p2, p1, q2, q1 = 0, 1, 1, 0
    out = []
    for a in terms:
        p2, p1 = p1, a * p1 + p2
        q2, q1 = q1, a * q1 + q2
        out.append((p1, q1))
    return out


def sup(n: int) -> str:
    return str(n).translate(str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹"))


def _clean(ax) -> None:
    ax.grid(False)
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


# ==========================================================================
# 03 — Euclid's algorithm and Bezout
# ==========================================================================


def fig_euclid_rectangles() -> None:
    a, b = 252, 105
    fig, ax = plt.subplots(figsize=(7.6, 3.9))
    _clean(ax)
    ax.set_aspect("equal")
    colors = [BLUE, TEAL, VIOLET, ORANGE]
    x0, y0, w, h = 0, 0, a, b
    step = 0
    eqs = []
    while w and h:
        col = colors[step % len(colors)]
        if w >= h:
            q, r = divmod(w, h)
            eqs.append(f"{w} = {q}·{h} + {r}")
            for i in range(q):
                ax.add_patch(mpatches.Rectangle((x0 + i * h, y0), h, h, facecolor=col,
                                                alpha=0.16, edgecolor=col, linewidth=1.6))
                ax.text(x0 + i * h + h / 2, y0 + h / 2, str(h), ha="center", va="center",
                        color=col, fontsize=12 if h > 30 else 10, fontweight="bold")
            x0, w = x0 + q * h, r
        else:
            q, r = divmod(h, w)
            eqs.append(f"{h} = {q}·{w} + {r}")
            for i in range(q):
                ax.add_patch(mpatches.Rectangle((x0, y0 + i * w), w, w, facecolor=col,
                                                alpha=0.16, edgecolor=col, linewidth=1.6))
                ax.text(x0 + w / 2, y0 + i * w + w / 2, str(w), ha="center", va="center",
                        color=col, fontsize=12 if w > 30 else 10, fontweight="bold")
            y0, h = y0 + q * w, r
        step += 1
    ax.add_patch(mpatches.Rectangle((0, 0), a, b, facecolor="none", edgecolor=INK, linewidth=1.4))
    ax.text(a / 2, b + 6, f"{a}", ha="center", va="bottom", color=MUTED)
    ax.text(-6, b / 2, f"{b}", ha="right", va="center", color=MUTED)
    for i, (e, col) in enumerate(zip(eqs, colors)):
        ax.text(a + 14, b - 14 - i * 20, e, ha="left", va="center", color=col, fontsize=11)
    ax.set_xlim(-30, a + 120)
    ax.set_ylim(-6, b + 22)
    _finish(fig, "euclid-rectangles.svg",
            f"Euclid's algorithm on {a} x {b}: cut off as many {b}-squares as fit, then as many squares of the leftover side,\n"
            f"and so on. Each row of equations is one cut. The last square side, {eqs[-1].split('·')[1].split()[0]}, tiles every earlier square exactly,\n"
            "so it divides both sides; any common divisor of the sides divides every cut too. That side is the gcd.")


def fig_bezout_line() -> None:
    a, b = 252, 105
    g = math.gcd(a, b)
    A, B = a // g, b // g  # 12x + 5y = 1
    # Extended Euclid by back-substitution, as in the module.
    def ext(x, y):
        if y == 0:
            return x, 1, 0
        d, s, t = ext(y, x % y)
        return d, t, s - (x // y) * t
    _, x0, y0 = ext(a, b)
    assert a * x0 + b * y0 == g
    fig, ax = plt.subplots(figsize=(7.6, 4.3))
    xs = np.arange(-8, 10)
    ys = np.arange(-20, 19)
    X, Y = np.meshgrid(xs, ys)
    ax.scatter(X, Y, s=4, color=SOFT, zorder=1)
    t = np.linspace(-8.5, 9.5, 2)
    ax.plot(t, (1 - A * t) / B, color=BLUE, linewidth=1.6, zorder=2,
            label=f"{a}x + {b}y = {g}")
    sols = [(x0 + k * B, y0 - k * A) for k in range(-2, 3)]
    sols = [(x, y) for x, y in sols if -8 <= x <= 9 and -20 <= y <= 18]
    ax.scatter([s[0] for s in sols], [s[1] for s in sols], s=46, color=BLUE, zorder=3,
               label="integer solutions")
    ax.scatter([x0], [y0], s=110, facecolor="none", edgecolor=ORANGE, linewidth=2, zorder=4)
    ax.annotate(f"({x0}, {y0}) from back-substitution", (x0, y0), xytext=(x0 + 1.2, y0 + 7),
                color=ORANGE, fontsize=10, arrowprops=dict(arrowstyle="-", color=ORANGE, lw=0.9),
                bbox=dict(facecolor=BG, edgecolor="none", pad=1.5))
    s1, s2 = sols[1], sols[2]
    ax.annotate("", xy=s2, xytext=s1, arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=1.0,
                                                     shrinkA=6, shrinkB=6))
    ax.text((s1[0] + s2[0]) / 2 + 0.9, (s1[1] + s2[1]) / 2 + 2.5, f"step (+{B}, -{A})", color=MUTED,
            fontsize=10, va="bottom", bbox=dict(facecolor=BG, edgecolor="none", pad=1.5))
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_xlim(-8.5, 9.5)
    ax.set_ylim(-21, 19)
    ax.legend(loc="lower left", frameon=True, facecolor=BG, edgecolor=GRID, framealpha=1, fontsize=10)
    _finish(fig, "bezouts-identity.svg",
            f"Every integer point (x, y) with {a}x + {b}y = {g}. The line has slope -{a}/{b} = -{A}/{B}, so its integer points are spaced\n"
            f"exactly ({B}, -{A}) apart: one solution, found by running Euclid backwards, gives all the others.")


# ==========================================================================
# 05 / 07 — primes
# ==========================================================================


def fig_prime_distribution() -> None:
    N = 10 ** 6
    is_p = sieve(N)
    pi = np.cumsum(is_p)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.8))
    x = np.arange(2, 101)
    ax1.step(x, pi[2:101], where="post", color=BLUE, linewidth=1.6, label="π(x), counted")
    xx = np.linspace(2.5, 100, 300)
    ax1.plot(xx, xx / np.log(xx), color=ORANGE, linewidth=1.4, linestyle="--", label="x / ln x")
    ax1.set_xlabel("x")
    ax1.set_ylabel("primes ≤ x")
    ax1.set_title("Counting primes up to 100", fontsize=11)
    ax1.legend(frameon=False, fontsize=10, loc="upper left")
    xs = np.unique(np.logspace(1, 6, 400).astype(int))
    ratio = pi[xs] / (xs / np.log(xs))
    ax2.semilogx(xs, ratio, color=BLUE, linewidth=1.6)
    ax2.axhline(1.0, color=ORANGE, linestyle="--", linewidth=1.2)
    ax2.set_xlabel("x (log scale)")
    ax2.set_ylabel("π(x) / (x / ln x)")
    ax2.set_title("The ratio creeps toward 1", fontsize=11)
    ax2.set_ylim(0.9, 1.4)
    ax2.text(N, ratio[-1] + 0.03, f"{ratio[-1]:.3f} at 10⁶", ha="right", color=BLUE, fontsize=10)
    _finish(fig, "prime-distribution.svg",
            f"Left: the prime-counting staircase π(x) up to 100 (there are {pi[100]} primes) against x / ln x. Right: their ratio up to\n"
            f"10⁶, where π(10⁶) = {pi[N]}. The Prime Number Theorem says the ratio tends to 1; this plot shows how slowly it gets there.")


def fig_sieve_grid() -> None:
    N, cols = 100, 10
    is_p = sieve(N)
    spf = {}
    for p in (2, 3, 5, 7):
        for m in range(p * p, N + 1, p):
            spf.setdefault(m, p)
    pal = {2: BLUE, 3: TEAL, 5: VIOLET, 7: ORANGE}
    fig, ax = plt.subplots(figsize=(7.0, 6.4))
    _clean(ax)
    ax.set_aspect("equal")
    for n in range(1, N + 1):
        r, c = divmod(n - 1, cols)
        y = -r
        if is_p[n]:
            ax.add_patch(mpatches.Rectangle((c, y), 0.94, 0.94, facecolor="white",
                                            edgecolor=INK, linewidth=1.3))
            ax.text(c + 0.47, y + 0.47, str(n), ha="center", va="center", color=INK,
                    fontsize=11, fontweight="bold")
        elif n == 1:
            ax.add_patch(mpatches.Rectangle((c, y), 0.94, 0.94, facecolor=GRID, edgecolor="none"))
            ax.text(c + 0.47, y + 0.47, "1", ha="center", va="center", color=SOFT, fontsize=10)
        else:
            col = pal[spf[n]]
            ax.add_patch(mpatches.Rectangle((c, y), 0.94, 0.94, facecolor=col, alpha=0.18,
                                            edgecolor="none"))
            ax.text(c + 0.47, y + 0.47, str(n), ha="center", va="center", color=col, fontsize=10)
    handles = [mpatches.Patch(facecolor=pal[p], alpha=0.35, label=f"first crossed by {p}") for p in pal]
    handles.append(mpatches.Patch(facecolor="white", edgecolor=INK, label="never crossed: prime"))
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=3,
              frameon=False, fontsize=10)
    ax.set_xlim(-0.1, cols)
    ax.set_ylim(-(N // cols) + 0.9, 1.0)
    counts = {p: sum(1 for v in spf.values() if v == p) for p in pal}
    _finish(fig, "sieve-grid.svg",
            f"The sieve up to {N}, coloured by the pass that crosses each number out first: 2 removes {counts[2]},\n"
            f"3 removes {counts[3]}, 5 removes {counts[5]}, 7 removes {counts[7]}. Since 11² = 121 > {N}, nothing is left to cross after 7,\n"
            f"and the {int(is_p.sum())} white cells are the primes below {N}.")


# ==========================================================================
# 08 — congruences
# ==========================================================================


def fig_modular_clock() -> None:
    m, top = 12, 35
    fig, ax = plt.subplots(figsize=(6.4, 6.4))
    _clean(ax)
    ax.set_aspect("equal")
    for k in range(m):
        ang = math.pi / 2 - 2 * math.pi * k / m
        col = ORANGE if k == 3 else GRID
        ax.plot([0, 4.6 * math.cos(ang)], [0, 4.6 * math.sin(ang)], color=col,
                linewidth=1.6 if k == 3 else 1.0, zorder=0)
        ax.text(5.05 * math.cos(ang), 5.05 * math.sin(ang), str(k), ha="center", va="center",
                fontsize=12, color=ORANGE if k == 3 else INK, fontweight="bold")
    tt = np.linspace(0, top, 600)
    rr = 1.2 + tt / m
    aa = math.pi / 2 - 2 * math.pi * tt / m
    ax.plot(rr * np.cos(aa), rr * np.sin(aa), color=SOFT, linewidth=0.9, zorder=1)
    for n in range(top + 1):
        r = 1.2 + n / m
        ang = math.pi / 2 - 2 * math.pi * n / m
        hot = n % m == 3
        ax.scatter([r * math.cos(ang)], [r * math.sin(ang)], s=150 if hot else 120,
                   color=ORANGE if hot else "white", edgecolor=ORANGE if hot else MUTED,
                   linewidth=1.0, zorder=2)
        ax.text(r * math.cos(ang), r * math.sin(ang), str(n), ha="center", va="center",
                fontsize=7, color="white" if hot else INK, zorder=3)
    ax.set_xlim(-5.6, 5.6)
    ax.set_ylim(-5.6, 5.6)
    hits = [n for n in range(top + 1) if n % m == 3]
    _finish(fig, "modular-clock.svg",
            f"The integers 0 to {top} wound onto a 12-hour clock, one lap per 12. Numbers on the same ray leave\n"
            f"the same remainder: {', '.join(map(str, hits))} all land on 3 because their differences are multiples of 12.\n"
            "That is exactly what ≡ (mod 12) means.")


def fig_mult_table() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 4.9), gridspec_kw={"width_ratios": [6, 11]})
    cmap = ListedColormap(["#fde2e2"] + [plt.get_cmap("Blues")(0.12 + 0.6 * i / 11) for i in range(11)])
    for ax, m in zip(axes, (7, 12)):
        vals = np.array([[(a * b) % m for b in range(1, m)] for a in range(1, m)])
        ax.imshow(vals, cmap=cmap, vmin=0, vmax=11, origin="upper")
        ax.grid(False)
        for i in range(m - 1):
            for j in range(m - 1):
                v = vals[i, j]
                ax.text(j, i, str(v), ha="center", va="center",
                        fontsize=9 if m == 12 else 10, color=RED if v == 0 else INK)
        ax.set_xticks(range(m - 1))
        ax.set_xticklabels(range(1, m), fontsize=9)
        ax.set_yticks(range(m - 1))
        ax.set_yticklabels(range(1, m), fontsize=9)
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_title(f"a·b mod {m}", fontsize=11)
        if m == 12:
            r = 1  # row a = 2
            ax.add_patch(mpatches.Rectangle((-0.5, r - 0.5), m - 1, 1, facecolor="none",
                                            edgecolor=ORANGE, linewidth=2.0))
    row2 = [(2 * b) % 12 for b in range(1, 12)]
    _finish(fig, "mult-table-mod.svg",
            "Left: mod 7 every row is a reshuffle of 1-6, so multiplying by any nonzero c can be undone. Right: mod 12 the rows of\n"
            f"2, 3, 4, 6, 8, 9, 10 (gcd with 12 above 1) repeat values and hit 0 (red). Row 2 (outlined) is {row2[:6]}...: 2·1 ≡ 2·7,\n"
            "so 'cancel the 2' would claim 1 ≡ 7 (mod 12). Cancellation is safe exactly in the rows that are reshuffles.")


# ==========================================================================
# 09 — CRT
# ==========================================================================


def fig_crt_grid() -> None:
    m1, m2 = 3, 5
    fig, ax = plt.subplots(figsize=(7.4, 3.9))
    _clean(ax)
    ax.set_aspect("equal")
    pos = {x: (x % m2, x % m1) for x in range(m1 * m2)}
    for (c, r) in pos.values():
        ax.add_patch(mpatches.Rectangle((c - 0.45, -r - 0.45), 0.9, 0.9, facecolor="white",
                                        edgecolor=SOFT, linewidth=1.0))
    target = next(x for x in range(m1 * m2) if x % 3 == 2 and x % 5 == 3)
    for x in range(m1 * m2 - 1):
        (c0, r0), (c1, r1) = pos[x], pos[x + 1]
        if c1 == c0 + 1 and r1 == r0 + 1:
            ax.annotate("", xy=(c1, -r1), xytext=(c0, -r0),
                        arrowprops=dict(arrowstyle="-|>", color=SOFT, lw=0.9, shrinkA=11, shrinkB=11))
    for x, (c, r) in pos.items():
        hot = x == target
        if hot:
            ax.add_patch(mpatches.Rectangle((c - 0.45, -r - 0.45), 0.9, 0.9, facecolor=ORANGE,
                                            alpha=0.2, edgecolor=ORANGE, linewidth=1.8))
        ax.text(c, -r, str(x), ha="center", va="center", fontsize=13,
                color=ORANGE if hot else INK, fontweight="bold" if hot else "normal")
    for c in range(m2):
        ax.text(c, 0.75, str(c), ha="center", va="bottom", color=MUTED, fontsize=10)
    for r in range(m1):
        ax.text(-0.75, -r, str(r), ha="right", va="center", color=MUTED, fontsize=10)
    ax.text((m2 - 1) / 2, 1.25, "x mod 5", ha="center", va="bottom", color=MUTED, fontsize=10)
    ax.text(-1.25, -1, "x mod 3", ha="right", va="center", color=MUTED, fontsize=10, rotation=90)
    ax.set_xlim(-1.9, m2 - 0.3)
    ax.set_ylim(-m1 + 0.4, 1.8)
    lift = [target + 15 * k for k in range(7)]
    third = next(x for x in lift if x % 7 == 2)
    _finish(fig, "crt-grid.svg",
            "Each x from 0 to 14 placed at (x mod 5, x mod 3). Stepping x by 1 moves one cell diagonally and wraps at the edges,\n"
            "and because gcd(3, 5) = 1 the walk visits all 15 cells exactly once: every pair of remainders has exactly one x below 15.\n"
            f"Sun Tzu's first two conditions pick x = {target}; adding x ≡ 2 (mod 7) picks {third} from {', '.join(map(str, lift))}.")


# ==========================================================================
# 11 — Hensel (block diagram)
# ==========================================================================


def hensel_chain(r: int, p: int, n: int, levels: int):
    """Lift a simple root of x^2 - n from mod p to mod p^levels."""
    chain = [(r % p, None)]
    for k in range(1, levels):
        pk = p ** k
        f = r * r - n
        assert f % pk == 0
        C = f // pk
        t = (-C * pow(2 * r, -1, p)) % p
        r = r + t * pk
        assert (r * r - n) % (pk * p) == 0
        chain.append((r, t))
    return chain


def fig_hensel_lift() -> None:
    p, n, L = 7, 2, 4
    roots = [x for x in range(p) if (x * x - n) % p == 0]
    d = Diagram(70, caption_lines=3)
    ys = [62, 44, 26, 8]
    for col, r0 in zip((36, 78), roots):
        chain = hensel_chain(r0, p, n, L)
        prev = None
        for k, ((r, t), y) in enumerate(zip(chain, ys)):
            digits = []
            v = r
            for _ in range(k + 1):
                digits.append(v % p)
                v //= p
            sub = "digits " + " ".join(str(dd) for dd in reversed(digits))
            node = d.box(col, y, f"{r} mod {p ** (k + 1)}", sub=sub, w=34, h=11,
                         kind="key" if k == 0 else "op")
            if prev is not None:
                d.arrow(prev, node, label=f"t = {t}")
            prev = node
    d.note(2, 62, "mod 7", color=MUTED)
    d.note(2, 44, "mod 49", color=MUTED)
    d.note(2, 26, "mod 343", color=MUTED)
    d.note(2, 8, "mod 2401", color=MUTED)
    c1 = hensel_chain(roots[0], p, n, L)
    d.finish("hensels-lift.svg",
             f"Lifting the two roots of x² ≡ 2 (mod 7) with t ≡ -(f(r)/7ᵏ)·f'(r)⁻¹ (mod 7). Each lift keeps the earlier\n"
             f"base-7 digits and appends one more, t; so {c1[-1][0]} ≡ {c1[-2][0]} (mod 343), ≡ {c1[1][0]} (mod 49), ≡ {c1[0][0]} (mod 7).\n"
             "The two columns are r and -r: at every level they add up to the modulus.")


# ==========================================================================
# 13 — order and primitive roots
# ==========================================================================


def fig_order_cycle() -> None:
    p = 7
    fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.9), gridspec_kw={"width_ratios": [1, 1, 1.15]})
    for ax, g in zip(axes[:2], (3, 2)):
        _clean(ax)
        ax.set_aspect("equal")
        # Residues placed around the circle in the order of the powers of the
        # primitive root 3, so its cycle is the rim and 2's cycles are triangles.
        ring = [pow(3, k, p) for k in range(p - 1)]
        pts = {}
        for i, k in enumerate(ring):
            ang = math.pi / 2 - 2 * math.pi * i / (p - 1)
            pts[k] = (math.cos(ang), math.sin(ang))
        orbit, x = [1], g % p
        while x != 1:
            orbit.append(x)
            x = x * g % p
        col = GREEN if len(orbit) == p - 1 else ORANGE
        for k, (x0, y0) in pts.items():
            on = k in orbit
            ax.scatter([x0], [y0], s=430, color="white", edgecolor=col if on else SOFT,
                       linewidth=1.6, zorder=2)
            ax.text(x0, y0, str(k), ha="center", va="center", fontsize=12,
                    color=INK if on else SOFT, zorder=3)
        for a, b in zip(orbit, orbit[1:] + orbit[:1]):
            ax.annotate("", xy=pts[b], xytext=pts[a],
                        arrowprops=dict(arrowstyle="-|>", color=col, lw=1.3, shrinkA=13, shrinkB=13,
                                        connectionstyle="arc3,rad=-0.15" if len(orbit) == p - 1 else "arc3,rad=0.0"))
        ax.set_xlim(-1.35, 1.35)
        ax.set_ylim(-1.35, 1.35)
        ax.set_title(f"powers of {g} mod {p}: order {len(orbit)}", fontsize=11)
    ax = axes[2]
    q = 13
    orders = [order(a, q) for a in range(1, q)]
    divs = [d for d in range(1, q) if (q - 1) % d == 0]
    counts = [orders.count(d) for d in divs]
    phis = [sum(1 for k in range(1, d + 1) if math.gcd(k, d) == 1) for d in divs]
    assert counts == phis
    ax.bar([str(d) for d in divs], counts, color=BLUE, alpha=0.8)
    for i, c in enumerate(counts):
        ax.text(i, c + 0.08, str(c), ha="center", va="bottom", fontsize=10, color=INK)
    ax.set_xlabel("order d")
    ax.set_ylabel(f"elements mod {q} of order d")
    ax.set_title(f"orders of 1..{q - 1} mod {q}", fontsize=11)
    ax.set_ylim(0, max(counts) + 1)
    _finish(fig, "order-cycle.svg",
            f"Left: 3 is a primitive root mod 7; its powers 1, 3, 2, 6, 4, 5 visit every nonzero residue before returning to 1. Middle: 2 has\n"
            f"order 3 and only cycles through 1, 2, 4. Right: mod 13, the number of elements of each order d is {counts},\n"
            f"exactly φ(d) for each divisor d of 12, and the {counts[-1]} elements of order 12 are the primitive roots.")


# ==========================================================================
# 15 / 17 — quadratic residues and reciprocity
# ==========================================================================


def fig_quadratic_residues() -> None:
    primes = [p for p in range(3, 48) if all(p % d for d in range(2, int(p ** 0.5) + 1))]
    W = max(primes) - 1
    grid = np.full((len(primes), W), np.nan)
    for i, p in enumerate(primes):
        for a in range(1, p):
            grid[i, a - 1] = legendre(a, p)
    fig, ax = plt.subplots(figsize=(9.6, 4.6))
    cmap = ListedColormap([ORANGE, BLUE])
    ax.imshow(np.ma.masked_invalid(grid), cmap=cmap, vmin=-1, vmax=1, aspect="auto",
              interpolation="nearest", alpha=0.85)
    ax.grid(False)
    ax.set_yticks(range(len(primes)))
    ax.set_yticklabels([f"{p}{'  (1 mod 4)' if p % 4 == 1 else ''}" for p in primes], fontsize=9)
    ax.set_xticks([0, 9, 19, 29, 39])
    ax.set_xticklabels(["1", "10", "20", "30", "40"])
    ax.set_xlabel("a")
    ax.set_ylabel("odd prime p")
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    handles = [mpatches.Patch(color=BLUE, alpha=0.85, label="residue  (a/p) = +1"),
               mpatches.Patch(color=ORANGE, alpha=0.85, label="nonresidue  (a/p) = -1")]
    ax.legend(handles=handles, loc="upper right", frameon=False, fontsize=10)
    _finish(fig, "quadratic-residues.svg",
            "Each row is one odd prime p; cell a is blue when a is a square mod p (computed by Euler's criterion a^((p-1)/2) mod p).\n"
            "Every row is exactly half blue. Rows marked 1 mod 4 are mirror-symmetric, because there -1 is a square, so (a/p) = (-a/p);\n"
            "in the other rows (3 mod 4) the colours flip under the mirror. Columns 1 and 4 are blue in every row long enough to have them.")


def fig_gauss_lattice() -> None:
    p, q = 11, 7
    hp, hq = (p - 1) // 2, (q - 1) // 2
    below = [(x, y) for x in range(1, hp + 1) for y in range(1, hq + 1) if p * y < q * x]
    above = [(x, y) for x in range(1, hp + 1) for y in range(1, hq + 1) if p * y > q * x]
    assert len(below) == sum(q * k // p for k in range(1, hp + 1))
    assert len(above) == sum(p * k // q for k in range(1, hq + 1))
    assert len(below) + len(above) == hp * hq
    fig, ax = plt.subplots(figsize=(7.4, 4.5))
    ax.set_aspect("equal")
    ax.add_patch(mpatches.Rectangle((0, 0), p / 2, q / 2, facecolor="none", edgecolor=MUTED,
                                    linewidth=1.2, linestyle="--"))
    ax.plot([0, p / 2], [0, q / 2], color=INK, linewidth=1.3)
    ax.scatter([x for x, _ in below], [y for _, y in below], s=70, color=BLUE, zorder=3,
               label=f"below: {len(below)} points")
    ax.scatter([x for x, _ in above], [y for _, y in above], s=70, color=ORANGE, zorder=3,
               label=f"above: {len(above)} points")
    for k in range(1, hp + 1):
        c = q * k // p
        ax.text(k, -0.35, f"⌊7·{k}/11⌋={c}", ha="center", va="top", fontsize=8.5, color=BLUE)
    for k in range(1, hq + 1):
        c = p * k // q
        ax.text(-0.15, k, f"⌊11·{k}/7⌋={c}", ha="right", va="center", fontsize=8.5, color=ORANGE)
    ax.text(p / 2 + 0.15, q / 2, f"({p}/2, {q}/2)", ha="left", va="center", fontsize=9, color=MUTED)
    ax.text(2.6, 1.5, f"y = ({q}/{p}) x", rotation=math.degrees(math.atan(q / p)), fontsize=9,
            color=INK, ha="center", va="top")
    ax.set_xlim(-2.6, p / 2 + 1.8)
    ax.set_ylim(-1.0, q / 2 + 0.5)
    _clean(ax)
    for k in range(1, hp + 1):
        ax.plot([k, k], [0, q / 2], color=GRID, linewidth=0.8, zorder=0)
    for k in range(1, hq + 1):
        ax.plot([0, p / 2], [k, k], color=GRID, linewidth=0.8, zorder=0)
    ax.legend(loc="upper left", frameon=False, fontsize=10)
    _finish(fig, "gauss-lattice.svg",
            f"Eisenstein's count for p = {p}, q = {q}. The {hp}x{hq} = {hp * hq} lattice points inside the box split along the diagonal: the {len(below)} below\n"
            f"are counted column by column (blue labels), the {len(above)} above row by row (orange). So (7/11) = (-1)^{len(below)} = -1 and\n"
            f"(11/7) = (-1)^{len(above)} = +1, and their product is (-1)^{hp * hq} = (-1)^(((p-1)/2)·((q-1)/2)): reciprocity.")


# ==========================================================================
# 19 / 20 — quadratic forms and sums of squares
# ==========================================================================


def fig_quadratic_form() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 4.6))
    g = np.linspace(-3.4, 3.4, 400)
    X, Y = np.meshgrid(g, g)
    specs = [
        (axes[0], lambda x, y: x * x + x * y + y * y, (1, 3, 4, 7), "x² + xy + y²  (Δ = -3)"),
        (axes[1], lambda x, y: x * x - 2 * y * y, (-2, -1, 1, 2), "x² - 2y²  (Δ = 8)"),
    ]
    cols = [BLUE, TEAL, VIOLET, ORANGE]
    for ax, f, levels, title in specs:
        ax.set_aspect("equal")
        ax.contour(X, Y, f(X, Y), levels=sorted(levels), colors=[cols[sorted(levels).index(l)] for l in sorted(levels)],
                   linewidths=1.3)
        lat = range(-3, 4)
        for x in lat:
            for y in lat:
                v = f(x, y)
                if (x, y) == (0, 0):
                    continue
                if v in levels:
                    ax.scatter([x], [y], s=40, color=cols[sorted(levels).index(v)], zorder=3)
                else:
                    ax.scatter([x], [y], s=6, color=SOFT, zorder=2)
        ax.set_xlim(-3.4, 3.4)
        ax.set_ylim(-3.4, 3.4)
        ax.set_title(title, fontsize=11)
        handles = [plt.Line2D([], [], color=cols[i], marker="o", linewidth=1.3, markersize=5,
                              label=f"value {l}") for i, l in enumerate(sorted(levels))]
        ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.0, 1.0), frameon=False, fontsize=9)
    vals = sorted({x * x + x * y + y * y for x in range(-6, 7) for y in range(-6, 7)} - {0})[:8]
    _finish(fig, "quadratic-form.svg",
            "Level curves of two forms, with the lattice points that land on them. A positive definite form (left) has closed ellipses,\n"
            f"so each value is hit finitely often; its smallest values are {', '.join(map(str, vals))}, and 2 and 5 are skipped.\n"
            "An indefinite form (right) has hyperbolas running off to infinity, so a value hit once can be hit infinitely often.")


def r2(n: int) -> int:
    k = int(math.isqrt(n))
    return sum(1 for x in range(-k, k + 1) for y in range(-k, k + 1) if x * x + y * y == n)


def fig_two_squares() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 4.4), gridspec_kw={"width_ratios": [1, 1.3]})
    ax1.set_aspect("equal")
    ns = [(5, GREEN), (25, BLUE), (65, ORANGE)]
    th = np.linspace(0, 2 * np.pi, 400)
    for n, col in ns:
        R = math.sqrt(n)
        ax1.plot(R * np.cos(th), R * np.sin(th), color=col, linewidth=1.2)
        k = int(R)
        pts = [(x, y) for x in range(-k, k + 1) for y in range(-k, k + 1) if x * x + y * y == n]
        ax1.scatter([x for x, _ in pts], [y for _, y in pts], s=26, color=col, zorder=3,
                    label=f"n = {n}: {len(pts)} points")
    ax1.set_xlim(-8.6, 8.6)
    ax1.set_ylim(-8.6, 8.6)
    ax1.set_xticks([-8, -4, 0, 4, 8])
    ax1.set_yticks([-8, -4, 0, 4, 8])
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.08), frameon=False, fontsize=9, ncol=1)
    ax1.set_title("lattice points on x² + y² = n", fontsize=11)
    N = 50
    counts = [r2(n) for n in range(1, N + 1)]
    colors = [BLUE if c else "none" for c in counts]
    ax2.bar(range(1, N + 1), counts, color=colors, width=0.8)
    zeros = [n for n, c in zip(range(1, N + 1), counts) if c == 0]
    ax2.scatter(zeros, [0.25] * len(zeros), marker="x", color=ORANGE, s=18, zorder=3,
                label="no representation")
    ax2.set_xlabel("n")
    ax2.set_ylabel("ordered pairs (x, y) with x² + y² = n")
    ax2.set_title("how many ways, n ≤ 50", fontsize=11)
    ax2.legend(loc="upper left", frameon=False, fontsize=9)
    ax2.set_ylim(0, max(counts) + 2)
    first = ", ".join(map(str, zeros[:8]))
    _finish(fig, "two-squares-circles.svg",
            f"Left: 5 = 1² + 2² gives 8 signed, ordered points; 25 adds the axis points (±5, 0) and 65 = 5·13 has 16. Right: the count for\n"
            f"every n ≤ 50. The crosses ({first}, ...) are exactly the n with a prime ≡ 3 (mod 4) to an odd power.")


# ==========================================================================
# 22 — continued fractions
# ==========================================================================


def fig_continued_fractions() -> None:
    x = math.sqrt(2)
    conv = cf_convergents([1] + [2] * 9)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 4.2))
    ks = range(len(conv))
    vals = [p / q for p, q in conv]
    ax1.plot(list(ks)[:6], vals[:6], color=SOFT, linewidth=1.0, zorder=1)
    ax1.scatter([k for k in ks if k % 2 == 0][:3], [vals[k] for k in ks if k % 2 == 0][:3], color=BLUE,
                s=40, zorder=3, label="even k: below √2")
    ax1.scatter([k for k in ks if k % 2 == 1][:3], [vals[k] for k in ks if k % 2 == 1][:3], color=ORANGE,
                s=40, zorder=3, label="odd k: above √2")
    ax1.axhline(x, color=INK, linewidth=1.0, linestyle="--")
    for k in range(6):
        p, q = conv[k]
        ax1.text(k + 0.12, vals[k] + (0.025 if k % 2 else -0.025), f"{p}/{q}", fontsize=10,
                 va="bottom" if k % 2 else "top", color=ORANGE if k % 2 else BLUE)
    ax1.set_xlabel("k")
    ax1.set_ylabel("convergent p_k / q_k")
    ax1.set_title("√2 = [1; 2, 2, 2, ...]", fontsize=11)
    ax1.set_ylim(0.9, 1.6)
    ax1.set_xlim(-0.4, 6.0)
    ax1.legend(loc="lower right", frameon=False, fontsize=9)
    Q = 80
    bs = np.arange(1, Q + 1)
    best = [min(abs(x - a / b) for a in (math.floor(x * b), math.ceil(x * b))) for b in bs]
    ax2.loglog(bs, best, "o", color=SOFT, markersize=3, label="best a/b for each b")
    cq = [q for _, q in conv if q <= Q]
    ce = [abs(x - p / q) for p, q in conv if q <= Q]
    ax2.loglog(cq, ce, "o", color=BLUE, markersize=7, label="convergents")
    ax2.loglog(bs, 1 / bs.astype(float) ** 2, color=ORANGE, linewidth=1.2, label="1 / q²")
    ax2.set_xlabel("denominator q")
    ax2.set_ylabel("|√2 - p/q|")
    ax2.set_title("record holders are convergents", fontsize=11)
    ax2.legend(loc="lower left", frameon=False, fontsize=9)
    _finish(fig, "continued-fractions.svg",
            "Left: the convergents of √2 from the recurrence p_k = 2p_(k-1) + p_(k-2) alternate around √2 and close in from both sides.\n"
            f"Right: for every denominator up to {Q}, the error of the best fraction with that denominator. Each time the error sets a new\n"
            f"record, the fraction is a convergent ({', '.join(f'{p}/{q}' for p, q in conv if q <= Q)}), and every convergent sits under 1/q².")


def fig_stern_brocot() -> None:
    d = Diagram(62, caption_lines=4)

    # Build by mediants of the bounding pair (lo, hi), with hi = 1/0 as infinity.
    def mediant(lo_n, lo_d, hi_n, hi_d):
        return lo_n + hi_n, lo_d + hi_d

    rows = [[((1, 1), (0, 1), (1, 0))]]
    for _ in range(3):
        nxt = []
        for (v, lo, hi) in rows[-1]:
            nxt.append((mediant(*lo, *v), lo, v))
            nxt.append((mediant(*v, *hi), v, hi))
        rows.append(nxt)
    target = math.sqrt(2)
    path = set()
    v, lo, hi = (1, 1), (0, 1), (1, 0)
    for _ in range(5):
        path.add(v)
        if v[0] / v[1] < target:
            lo = v
        else:
            hi = v
        v = mediant(*lo, *hi)
    conv = {(p, q) for p, q in cf_convergents([1, 2, 2, 2])}
    ys = [56, 41, 26, 11]
    nodes = {}
    for depth, row in enumerate(rows):
        n = len(row)
        for i, (v, lo, hi) in enumerate(row):
            xc = (i + 0.5) * 100 / n
            kind = "key" if v in conv else ("alt" if v in path else "inert")
            nodes[v] = d.box(xc, ys[depth], f"{v[0]}/{v[1]}", w=9.5 if depth == 3 else 13, h=8, kind=kind)
            if depth:
                parent = rows[depth - 1][i // 2][0]
                d.arrow(nodes[parent], nodes[v], color=diagramkit.KINDS["key"][1] if v in path and parent in path else None)
    nxt = mediant(4, 3, 3, 2)
    assert nxt in path and nxt in conv
    d.note(54, 2.5, f"next, below 4/3: {nxt[0]}/{nxt[1]}", color=MUTED, ha="center")
    d.finish("stern-brocot.svg",
             "The Stern-Brocot tree: each fraction is the mediant (a+c)/(b+d) of the two fractions\n"
             "bracketing it, and every positive rational appears exactly once. Steering toward √2\n"
             "(right when √2 is larger) traces the coloured path 1/1, 2/1, 3/2, 4/3, 7/5, ... The convergents\n"
             "1/1, 3/2, 7/5 of √2 = [1; 2, 2, ...] (violet) all lie on it; 2/1 and 4/3 are in-between fractions.")


# ==========================================================================
# 24 — Pell
# ==========================================================================


def pell_fundamental(D: int):
    a0 = math.isqrt(D)
    m, dd, a = 0, 1, a0
    p2, p1, q2, q1 = 0, 1, 1, 0
    while True:
        p2, p1 = p1, a * p1 + p2
        q2, q1 = q1, a * q1 + q2
        if p1 * p1 - D * q1 * q1 == 1:
            return p1, q1
        m = dd * a - m
        dd = (D - m * m) // dd
        a = (a0 + m) // dd


def fig_pell() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 4.3))
    ax1.set_aspect("equal")
    xs = np.linspace(1, 8.5, 300)
    ax1.plot(xs, np.sqrt((xs ** 2 - 1) / 2), color=BLUE, linewidth=1.4, label="x² - 2y² = +1")
    xm = np.linspace(0, 8.5, 300)
    ax1.plot(xm, np.sqrt((xm ** 2 + 1) / 2), color=ORANGE, linewidth=1.4, label="x² - 2y² = -1")
    ax1.plot(xm, xm / math.sqrt(2), color=SOFT, linestyle="--", linewidth=1.0, label="y = x/√2")
    conv = cf_convergents([1, 2, 2, 2])
    for p, q in conv:
        v = p * p - 2 * q * q
        assert v in (1, -1)
        if p > 8.6:
            continue
        col = BLUE if v == 1 else ORANGE
        ax1.scatter([p], [q], s=46, color=col, zorder=3)
        if v == 1:
            ax1.text(p + 0.25, q - 0.2, f"({p}, {q})", fontsize=9.5, color=col, va="top", ha="left",
                     bbox=dict(facecolor=BG, edgecolor="none", pad=1.0))
        else:
            ax1.text(p - 0.25, q + 0.2, f"({p}, {q})", fontsize=9.5, color=col, va="bottom", ha="right",
                     bbox=dict(facecolor=BG, edgecolor="none", pad=1.0))
    ax1.set_xlim(0, 8.6)
    ax1.set_ylim(0, 6.4)
    ax1.set_xlabel("x")
    ax1.set_ylabel("y")
    ax1.legend(loc="lower right", frameon=True, facecolor=BG, edgecolor=GRID, framealpha=1, fontsize=9)
    ax1.set_title("convergents of √2 sit on the two hyperbolas", fontsize=11)
    for D, col in ((2, BLUE), (61, ORANGE)):
        x1, y1 = pell_fundamental(D)
        X, Y = 1, 0
        ns, logs = [], []
        for nidx in range(1, 7):
            X, Y = X * x1 + D * Y * y1, X * y1 + Y * x1
            assert X * X - D * Y * Y == 1
            ns.append(nidx)
            logs.append(math.log10(X))
        ax2.plot(ns, logs, "o-", color=col, linewidth=1.3, label=f"D = {D}: x₁ = {x1:,}")
    ax2.set_xlabel("n  (n-th solution)")
    ax2.set_ylabel("digits: log₁₀ xₙ")
    ax2.set_title("solutions grow geometrically", fontsize=11)
    ax2.legend(loc="upper left", frameon=False, fontsize=9)
    x61, y61 = pell_fundamental(61)
    _finish(fig, "pell-hyperbola.svg",
            "Left: the convergents 1/1, 3/2, 7/5, 17/12 of √2 alternate between x² - 2y² = -1 and +1 (17/12 is off the plot), hugging the\n"
            f"asymptote. Right: xₙ + yₙ√D = (x₁ + y₁√D)ⁿ, so log xₙ grows in a straight line. For D = 61 the first solution is already\n"
            f"x₁ = {x61:,}, y₁ = {y61:,}, found here by walking the convergents of √61.")


# ==========================================================================
# 26 — partitions
# ==========================================================================


def all_partitions(n, maxpart=None):
    if maxpart is None:
        maxpart = n
    if n == 0:
        yield []
        return
    for k in range(min(n, maxpart), 0, -1):
        for rest in all_partitions(n - k, k):
            yield [k] + rest


def fig_young() -> None:
    n = 5
    parts = list(all_partitions(n))
    pvals = partitions(n)
    assert len(parts) == pvals[n]
    fig, ax = plt.subplots(figsize=(9.4, 2.9))
    _clean(ax)
    ax.set_aspect("equal")
    x0 = 0.0
    for lam in parts:
        for r, row in enumerate(lam):
            for c in range(row):
                ax.add_patch(mpatches.Rectangle((x0 + c, -r), 0.92, 0.92, facecolor=BLUE, alpha=0.18,
                                                edgecolor=BLUE, linewidth=1.2))
        ax.text(x0 + max(lam) / 2 - 0.04, 1.35, "+".join(map(str, lam)), ha="center", va="bottom",
                fontsize=10, color=INK)
        x0 += max(max(lam), 2.6) + 1.0
    ax.set_xlim(-0.4, x0)
    ax.set_ylim(-n + 0.5, 2.3)
    _finish(fig, "young-diagram.svg",
            f"The p(5) = {pvals[n]} partitions of 5 as Young diagrams: one left-justified row of boxes per part, longest row on top.\n"
            "Reading a diagram by columns instead of rows gives another partition of 5 (4+1 becomes 2+1+1+1), a free symmetry of the picture.")


def fig_partition_growth() -> None:
    N = 400
    p = partitions(N)
    ns = np.arange(1, N + 1)
    hr = np.exp(np.pi * np.sqrt(2 * ns / 3)) / (4 * ns * np.sqrt(3))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 4.0))
    ax1.semilogy(ns, [p[n] for n in ns], color=BLUE, linewidth=1.8, label="p(n), exact")
    ax1.semilogy(ns, hr, color=ORANGE, linewidth=1.2, linestyle="--", label="Hardy-Ramanujan")
    ax1.set_xlabel("n")
    ax1.set_ylabel("p(n)  (log scale)")
    ax1.set_title("growth faster than any polynomial", fontsize=11)
    ax1.legend(loc="upper left", frameon=False, fontsize=9)
    ratio = np.array([p[n] for n in ns], dtype=float) / hr
    ax2.plot(ns, ratio, color=BLUE, linewidth=1.6)
    ax2.axhline(1.0, color=ORANGE, linestyle="--", linewidth=1.1)
    ax2.set_xlabel("n")
    ax2.set_ylabel("p(n) / approximation")
    ax2.set_title("the ratio tends to 1, slowly", fontsize=11)
    ax2.set_ylim(0.5, 1.05)
    ax2.text(N, ratio[-1] - 0.03, f"{ratio[-1]:.3f} at n = {N}", ha="right", va="top", fontsize=9.5, color=BLUE)
    digits = len(str(p[N]))
    _finish(fig, "partition-growth.svg",
            f"Left: p(n) from the pentagonal recurrence up to n = {N} (p({N}) has {digits} digits) against exp(π√(2n/3)) / (4n√3).\n"
            f"Right: their ratio, {ratio[99]:.3f} at n = 100. The formula has the right growth rate but approaches the truth only like 1 - c/√n.")


# ==========================================================================
# 29 — p-adic tree (block diagram)
# ==========================================================================


def fig_padic_tree() -> None:
    p = 3
    d = Diagram(66, caption_lines=4)
    root = d.box(50, 60, "ℤ₃", w=12, h=8, kind="inert")
    lvl1 = {}
    xs1 = (22, 50, 78)
    for r in range(p):
        lvl1[r] = d.box(xs1[r], 45, f"{r} mod 3", w=17, h=8, kind="alt" if r == 2 else "op")
        d.arrow(root, lvl1[r])
    lvl2 = {}
    for r in range(p * p):
        parent = r % p
        xc = xs1[parent] + (r // p - 1) * 9.0
        kind = "alt" if r == 8 else "op"
        lvl2[r] = d.box(xc, 29, str(r), w=7.5, h=8, kind=kind)
        d.arrow(lvl1[parent], lvl2[r])
    lvl3 = {}
    for r, xc in zip((8, 17, 26), (75, 86, 97)):
        lvl3[r] = d.box(xc, 12, f"{r}", w=9, h=8, kind="key" if r == 26 else "op")
        d.arrow(lvl2[8], lvl3[r])
    d.note(-2.5, 45, "mod 3", color=MUTED)
    d.note(-2.5, 29, "mod 9", color=MUTED)
    d.note(-2.5, 12, "mod 27", color=MUTED)

    def v3(n):
        k = 0
        while n % 3 == 0:
            n //= 3
            k += 1
        return k
    a, b = 8, 17
    c = 5
    assert a % 9 == b % 9 and a % 27 != b % 27 and a % 3 == c % 3 and a % 9 != c % 9
    d.finish("p-adic-tree.svg",
             "The 3-adic integers as a tree: each level fixes one more base-3 digit, i.e. the residue mod 3, 9, 27, ... (one branch\n"
             f"drawn to depth 3). Two numbers are 3-adically close when they share a long path: {a} and {b} split only at mod 27,\n"
             f"so |{b} - {a}|₃ = 3{sup(-v3(b - a))}, while {a} and {c} split at mod 9: |{a} - {c}|₃ = 3{sup(-v3(a - c))}. The path 2, 8, 26, ... ends in all 2s:\n"
             "it is the 3-adic expansion of -1 = 2 + 2·3 + 2·9 + ..., since 26 ≡ -1 (mod 27).")


# ==========================================================================
# 31 — Dirichlet series
# ==========================================================================


def fig_dirichlet() -> None:
    N = 1000
    is_p = sieve(N)
    target = math.pi ** 2 / 6
    ns = np.arange(1, N + 1)
    partial = np.cumsum(1.0 / ns ** 2)
    prod, euler = 1.0, []
    for n in ns:
        if is_p[n]:
            prod *= 1.0 / (1.0 - n ** -2.0)
        euler.append(prod)
    mu = np.array([mobius(int(n)) for n in ns])
    inv = np.cumsum(mu / ns ** 2.0)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 4.0))
    ax1.semilogx(ns, partial, color=BLUE, linewidth=1.6, label="Σ 1/n² over n ≤ N")
    ax1.semilogx(ns, euler, color=TEAL, linewidth=1.6, label="Π (1 - p⁻²)⁻¹ over p ≤ N")
    ax1.axhline(target, color=ORANGE, linestyle="--", linewidth=1.1, label="π²/6")
    ax1.set_xlabel("N (log scale)")
    ax1.set_ylabel("value")
    ax1.set_title("ζ(2) two ways", fontsize=11)
    ax1.set_ylim(1.0, 1.75)
    ax1.legend(loc="lower right", frameon=False, fontsize=9)
    ax2.semilogx(ns, inv, color=VIOLET, linewidth=1.4, label="Σ μ(n)/n² over n ≤ N")
    ax2.axhline(1 / target, color=ORANGE, linestyle="--", linewidth=1.1, label="6/π² = 1/ζ(2)")
    ax2.set_xlabel("N (log scale)")
    ax2.set_title("the Möbius series inverts it", fontsize=11)
    ax2.set_ylim(0.55, 1.05)
    ax2.legend(loc="upper right", frameon=False, fontsize=9)
    _finish(fig, "dirichlet-partial-sums.svg",
            f"Left: at s = 2 the Dirichlet series of 1 and its Euler product approach the same limit π²/6 ≈ {target:.4f}; at N = {N} the sum is off\n"
            f"by {target - partial[-1]:.4f} and the product by {target - euler[-1]:.4f}. Right: the series of μ(n), the inverse of 1 under convolution,\n"
            f"approaches 1/ζ(2) = 6/π² ≈ {1 / target:.4f}: multiplying the two series multiplies the coefficients by convolution.")


FIGURES = [
    fig_euclid_rectangles,
    fig_bezout_line,
    fig_prime_distribution,
    fig_sieve_grid,
    fig_modular_clock,
    fig_mult_table,
    fig_crt_grid,
    fig_hensel_lift,
    fig_order_cycle,
    fig_quadratic_residues,
    fig_gauss_lattice,
    fig_quadratic_form,
    fig_two_squares,
    fig_continued_fractions,
    fig_stern_brocot,
    fig_pell,
    fig_young,
    fig_partition_growth,
    fig_padic_tree,
    fig_dirichlet,
]


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    OUT.mkdir(parents=True, exist_ok=True)
    only = set(sys.argv[1:])
    for f in FIGURES:
        if not only or f.__name__ in only:
            f()
    print(f"{len(PROBLEMS)} text problems in plots")
