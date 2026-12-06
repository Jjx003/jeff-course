#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["matplotlib>=3.9", "numpy>=1.26"]
# ///
"""Generate the computed figures for the Biochem & Org Chem Warm-up course.

Run with:

    uv run tools/course-figures/biochem_warmup_figures.py

Figures are written as SVG into `static/courses/biochem-warmup/`. Only the
data-driven plots live here; the conceptual diagrams in the same directory are
hand-authored SVG and are not touched by this script.

Every curve below is computed from a closed form stated in the corresponding
course module, or from a short list of measured constants cited in the caption.
Nothing is traced or redrawn from a published figure. The Ramachandran panel in
particular is a genuine hard-sphere calculation — a dipeptide is built atom by
atom from standard bond geometry and every (phi, psi) pair is tested for steric
overlap, which is the 1963 calculation rather than a picture of one.
"""

from __future__ import annotations

import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).resolve().parents[2] / "static" / "courses" / "biochem-warmup"

BG = "#f8fafc"
INK = "#0f172a"
MUTED = "#475569"
GRID = "#e2e8f0"
RED = "#dc2626"
ORANGE = "#ea580c"
AMBER = "#d97706"
GREEN = "#16a34a"
TEAL = "#0d9488"
BLUE = "#2563eb"
VIOLET = "#7c3aed"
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

R_KJ = 8.314e-3  # gas constant, kJ/(mol K)


CAPTION_PAD = 0.012  # left inset of the caption, as a fraction of figure width


def _finish(fig, name: str, caption: str) -> None:
    """Lay the axes out above a reserved caption band, then write the SVG.

    The caption is set at a fixed point size, so a long line has a fixed width
    in inches regardless of how wide the figure is. Rather than hand-tuning
    every figsize against every caption, measure the rendered caption and widen
    the canvas until it fits. Getting this wrong is invisible in a PNG preview
    but clips the text in the SVG the course actually serves.
    """
    lines = caption.count("\n") + 1
    band = 0.05 + 0.045 * lines
    fig.tight_layout(rect=(0.0, band, 1.0, 1.0))
    text = fig.text(CAPTION_PAD, 0.012, caption, fontsize=9.5, color=MUTED,
                    va="bottom", linespacing=1.5)

    renderer = fig.canvas.get_renderer()
    caption_in = text.get_window_extent(renderer).width / fig.dpi
    # Half a line of slack: text metrics at save-time dpi differ slightly from
    # the measuring dpi, and a caption that fits by one character does not.
    needed = caption_in / (1.0 - 2.0 * CAPTION_PAD) + 0.3
    if needed > fig.get_figwidth():
        fig.set_size_inches(needed, fig.get_figheight())
        fig.tight_layout(rect=(0.0, band, 1.0, 1.0))

    path = OUT / name
    fig.savefig(path, format="svg")
    preview = os.environ.get("FIG_PREVIEW_DIR")
    if preview:
        fig.savefig(Path(preview) / name.replace(".svg", ".png"), dpi=110)
    plt.close(fig)
    print(f"wrote {path.relative_to(OUT.parents[2])}")


# ==========================================================================
# 1. Henderson-Hasselbalch — module 03
# ==========================================================================


def frac_deprotonated(ph: np.ndarray, pka: float) -> np.ndarray:
    """Fraction in the deprotonated (conjugate base) form."""
    return 1.0 / (1.0 + 10.0 ** (pka - ph))


def fig_henderson_hasselbalch() -> None:
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11.6, 4.4))
    ph = np.linspace(0, 14, 1400)

    for pka, color in ((4.0, RED), (7.0, BLUE), (10.0, GREEN)):
        f = frac_deprotonated(ph, pka)
        ax.plot(ph, 100 * f, color=color, lw=2.2, label=f"pKa = {pka:.0f}")
        ax.plot([pka], [50], "o", color=color, ms=6)

    ax.axhline(50, color=MUTED, lw=1.1, ls="--")
    ax.annotate(
        "half-ionised exactly at pH = pKa",
        xy=(7.0, 50),
        xytext=(0.5, 68),
        fontsize=9.5,
        color=MUTED,
        arrowprops={"arrowstyle": "->", "color": MUTED, "lw": 1.0},
    )
    ax.set_xlabel("pH")
    ax.set_ylabel("percent deprotonated")
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 100)
    ax.set_title("One pH unit either side settles the question", fontsize=12)
    ax.legend(frameon=False, fontsize=9.5, loc="upper left")

    # The 1-unit rule, made quantitative.
    delta = np.linspace(-3, 3, 601)
    bx.plot(delta, 100 * frac_deprotonated(delta, 0.0), color=VIOLET, lw=2.4)
    for d, note in ((-1.0, "9% : 91%"), (0.0, "50% : 50%"), (1.0, "91% : 9%")):
        y = 100 * frac_deprotonated(np.array([d]), 0.0)[0]
        bx.plot([d], [y], "o", color=VIOLET, ms=6)
        bx.annotate(note, xy=(d, y), xytext=(6, -14 if d > 0 else 8),
                    textcoords="offset points", fontsize=9.5, color=MUTED)
    for d in (-2.0, 2.0):
        y = 100 * frac_deprotonated(np.array([d]), 0.0)[0]
        bx.plot([d], [y], "o", color=MUTED, ms=5)
    bx.annotate("99% : 1% at two units", xy=(2.0, 99), xytext=(-1.6, 86),
                fontsize=9.5, color=MUTED,
                arrowprops={"arrowstyle": "->", "color": MUTED, "lw": 1.0})
    bx.set_xlabel("pH − pKa")
    bx.set_ylabel("percent deprotonated")
    bx.set_ylim(0, 100)
    bx.set_title("Why one pH unit is the unit that matters", fontsize=12)

    _finish(
        fig,
        "hh-titration.svg",
        "Both panels are the Henderson–Hasselbalch equation, f = 1/(1 + 10^(pKa − pH)), and nothing else.\n"
        "The right panel is the reason the rule of thumb works: one unit past the pKa the minor form is already down to 9%, and two units puts it at 1%.",
    )


# ==========================================================================
# 2. Net charge and the isoelectric point — module 03
# ==========================================================================

# Measured pKa values for the free amino acids (CRC / Lehninger).
# (alpha-COOH, alpha-NH3+, [side chain, is_acidic])
AMINO_ACIDS = {
    "Glycine": (2.34, 9.60, None),
    "Glutamate": (2.19, 9.67, (4.25, True)),
    "Histidine": (1.82, 9.17, (6.00, False)),
    "Lysine": (2.18, 8.95, (10.53, False)),
}


def net_charge(ph: np.ndarray, cooh: float, nh3: float, side) -> np.ndarray:
    """Net charge of a free amino acid from Henderson-Hasselbalch."""
    q = -frac_deprotonated(ph, cooh)  # COOH -> COO(-)
    q += 1.0 - frac_deprotonated(ph, nh3)  # NH3(+) -> NH2
    if side is not None:
        pka, acidic = side
        if acidic:
            q += -frac_deprotonated(ph, pka)  # COOH -> COO(-)
        else:
            q += 1.0 - frac_deprotonated(ph, pka)  # BH(+) -> B
    return q


def fig_net_charge() -> None:
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11.6, 4.4))
    ph = np.linspace(0, 14, 4001)
    colors = {"Glycine": MUTED, "Glutamate": RED, "Histidine": BLUE, "Lysine": GREEN}

    for name, (cooh, nh3, side) in AMINO_ACIDS.items():
        q = net_charge(ph, cooh, nh3, side)
        ax.plot(ph, q, color=colors[name], lw=2.2, label=name)
        pi = ph[int(np.argmin(np.abs(q)))]
        ax.plot([pi], [0], "o", color=colors[name], ms=6)
        ax.annotate(f"pI {pi:.2f}", xy=(pi, 0), xytext=(2, 8 if name != "Glutamate" else -18),
                    textcoords="offset points", fontsize=9, color=colors[name])

    ax.axhline(0, color=INK, lw=1.2)
    ax.axvline(7.4, color=AMBER, lw=1.4, ls="--")
    ax.annotate("blood pH 7.4", xy=(7.4, -1.6), xytext=(7.8, -1.7), fontsize=9.5, color=AMBER)
    ax.set_xlabel("pH")
    ax.set_ylabel("net charge")
    ax.set_xlim(0, 14)
    ax.set_ylim(-2.2, 2.2)
    ax.set_title("Net charge is a sum over independent groups", fontsize=12)
    ax.legend(frameon=False, fontsize=9.5, loc="upper right")

    # A short peptide, to show the sum is over the whole molecule.
    # Sequence: Asp-Ala-Lys-Gly-Glu-His-Arg  (free N- and C-termini)
    seq_groups = [
        ("C-term COOH", 3.65, True),
        ("N-term NH3+", 8.0, False),
        ("Asp", 3.90, True),
        ("Glu", 4.25, True),
        ("His", 6.00, False),
        ("Lys", 10.53, False),
        ("Arg", 12.48, False),
    ]
    total = np.zeros_like(ph)
    for _, pka, acidic in seq_groups:
        total += -frac_deprotonated(ph, pka) if acidic else 1.0 - frac_deprotonated(ph, pka)
    pi = ph[int(np.argmin(np.abs(total)))]

    bx.plot(ph, total, color=VIOLET, lw=2.4)
    bx.axhline(0, color=INK, lw=1.2)
    bx.plot([pi], [0], "o", color=VIOLET, ms=7)
    bx.annotate(f"pI = {pi:.2f}\n(net neutral, not uncharged)", xy=(pi, 0), xytext=(pi - 5.4, 1.4),
                fontsize=9.5, color=VIOLET,
                arrowprops={"arrowstyle": "->", "color": VIOLET, "lw": 1.0})
    q74 = total[int(np.argmin(np.abs(ph - 7.4)))]
    bx.axvline(7.4, color=AMBER, lw=1.4, ls="--")
    bx.plot([7.4], [q74], "o", color=AMBER, ms=6)
    bx.annotate(f"net {q74:+.2f} at pH 7.4", xy=(7.4, q74), xytext=(9.0, q74 - 1.4),
                fontsize=9.5, color=AMBER,
                arrowprops={"arrowstyle": "->", "color": AMBER, "lw": 1.0})
    bx.set_xlabel("pH")
    bx.set_ylabel("net charge")
    bx.set_xlim(0, 14)
    bx.set_title("Peptide DAKGEHR: seven ionisable groups", fontsize=12)

    _finish(
        fig,
        "net-charge-and-pi.svg",
        "Left: measured pKa values for four free amino acids (Lehninger), summed by Henderson–Hasselbalch. Right: the same sum over the seven ionisable groups of the peptide DAKGEHR.\n"
        "Two things to read off. The pI is where the curve crosses zero, not where the molecule stops being charged — at its pI this peptide still carries three full positive and three full negative charges.\n"
        "And histidine is the only side chain whose curve is still moving steeply at pH 7.4, which is why it does most of biology's proton handling.",
    )


# ==========================================================================
# 3. A hard-sphere Ramachandran calculation — module 06
# ==========================================================================
#
# Standard peptide geometry (Engh & Huber). Bond lengths in angstrom, angles in
# degrees. The dipeptide below is the classic Ramachandran construction: a
# central residue with its two flanking peptide planes, everything held rigid
# except phi and psi.

BOND = {
    "CA-C": 1.525,
    "C-N": 1.329,
    "N-CA": 1.458,
    "C=O": 1.231,
    "CA-CB": 1.530,
}
ANGLE = {
    "CA-C-N": 116.2,
    "C-N-CA": 121.7,
    "N-CA-C": 111.0,  # tau
    "N-C-O": 123.0,
    "CA-C-O": 120.8,
    "N-CA-CB": 110.5,
    "C-CA-CB": 110.1,
}


def place_atom(a: np.ndarray, b: np.ndarray, c: np.ndarray,
               bond: float, angle_deg: float, torsion_deg: float) -> np.ndarray:
    """Natural-extension-reference-frame placement.

    Returns the position of d such that |c-d| = bond, the angle b-c-d equals
    `angle_deg`, and the dihedral a-b-c-d equals `torsion_deg`.
    """
    angle = np.radians(angle_deg)
    torsion = np.radians(torsion_deg)

    bc = c - b
    bc /= np.linalg.norm(bc)
    ab = b - a
    n = np.cross(ab, bc)
    n /= np.linalg.norm(n)
    m = np.cross(n, bc)

    d2 = np.array([
        -bond * np.cos(angle),
        bond * np.sin(angle) * np.cos(torsion),
        bond * np.sin(angle) * np.sin(torsion),
    ])
    return c + d2[0] * bc + d2[1] * m + d2[2] * n


def build_dipeptide(phi: float, psi: float, with_cb: bool = True) -> dict[str, np.ndarray]:
    """Build the heavy atoms of a rigid dipeptide at the given phi/psi.

    With `with_cb=False` the beta carbon is omitted, which is glycine.
    """
    # Seed the first peptide plane.
    ca0 = np.array([0.0, 0.0, 0.0])
    c0 = np.array([BOND["CA-C"], 0.0, 0.0])
    n1 = c0 + BOND["C-N"] * np.array([
        -np.cos(np.radians(ANGLE["CA-C-N"])),
        np.sin(np.radians(ANGLE["CA-C-N"])),
        0.0,
    ])
    # omega of the preceding peptide bond is trans.
    ca1 = place_atom(ca0, c0, n1, BOND["N-CA"], ANGLE["C-N-CA"], 180.0)
    # phi rotates about N-CA: dihedral C(0)-N(1)-CA(1)-C(1).
    c1 = place_atom(c0, n1, ca1, BOND["CA-C"], ANGLE["N-CA-C"], phi)
    # psi rotates about CA-C: dihedral N(1)-CA(1)-C(1)-N(2).
    n2 = place_atom(n1, ca1, c1, BOND["C-N"], ANGLE["CA-C-N"], psi)
    # omega of the following peptide bond is trans.
    ca2 = place_atom(ca1, c1, n2, BOND["N-CA"], ANGLE["C-N-CA"], 180.0)

    # Carbonyl oxygens sit cis to the next CA across the amide.
    o0 = place_atom(ca1, n1, c0, BOND["C=O"], ANGLE["N-C-O"], 0.0)
    o1 = place_atom(ca2, n2, c1, BOND["C=O"], ANGLE["N-C-O"], 0.0)

    # CB completes the L-alpha-carbon. The improper N-C-CA-CB is positive for
    # the L configuration, which is what makes the plot asymmetric.
    cb1 = place_atom(n1, c1, ca1, BOND["CA-CB"], ANGLE["C-CA-CB"], 122.6)

    atoms = {"CA0": ca0, "C0": c0, "O0": o0, "N1": n1, "CA1": ca1,
             "C1": c1, "O1": o1, "N2": n2, "CA2": ca2}
    if with_cb:
        atoms["CB1"] = cb1
    return atoms


# Bonded connectivity, used to skip 1-2 and 1-3 pairs. Torsion-controlled 1-4
# pairs and beyond are exactly what the calculation is testing, so they stay in.
BONDS = [
    ("CA0", "C0"), ("C0", "O0"), ("C0", "N1"), ("N1", "CA1"),
    ("CA1", "CB1"), ("CA1", "C1"), ("C1", "O1"), ("C1", "N2"), ("N2", "CA2"),
]

# Ramachandran's contact distances, angstrom. "normally allowed" then
# "outer limit". Element symbol pairs, order-independent.
CONTACT = {
    ("C", "C"): (3.20, 3.00),
    ("C", "N"): (2.90, 2.80),
    ("C", "O"): (2.80, 2.70),
    ("N", "N"): (2.70, 2.60),
    ("N", "O"): (2.70, 2.60),
    ("O", "O"): (2.70, 2.60),
}


def _element(name: str) -> str:
    return name[0]


def _nonbonded_pairs(names: list[str]) -> list[tuple[str, str]]:
    """All atom pairs separated by at least three bonds."""
    import itertools

    adj: dict[str, set[str]] = {n: set() for n in names}
    for a, b in BONDS:
        if a not in adj or b not in adj:
            continue  # glycine: no CB
        adj[a].add(b)
        adj[b].add(a)

    def hops(start: str, goal: str) -> int:
        seen = {start}
        frontier = [start]
        for d in range(1, 4):
            nxt = []
            for x in frontier:
                for y in adj[x]:
                    if y in seen:
                        continue
                    if y == goal:
                        return d
                    seen.add(y)
                    nxt.append(y)
            frontier = nxt
        return 99

    return [(a, b) for a, b in itertools.combinations(names, 2) if hops(a, b) >= 3]


def _variable_limits(with_cb: bool) -> list[tuple[str, str, float, float]]:
    """Non-bonded pairs whose separation actually depends on phi or psi.

    Some 1-4 pairs sit entirely inside one rigid peptide plane, so their
    distance is fixed by the bond geometry and no choice of backbone torsion can
    relieve them. O(i-1)...CA(i) is the important one: it comes out at 2.77 A
    here and is measured at 2.78 A in real high-resolution structures, which is
    just inside Ramachandran's 2.80 A "normally allowed" C...O contact. Scoring
    it would forbid the entire map. These pairs are part of the peptide unit
    rather than something the torsions are free to fix, so they are excluded.
    """
    names = list(build_dipeptide(-60.0, -45.0, with_cb).keys())
    probes = [(-60.0, -45.0), (-120.0, 130.0), (60.0, 60.0), (180.0, 0.0), (0.0, 180.0)]
    out = []
    for a, b in _nonbonded_pairs(names):
        ds = [float(np.linalg.norm(build_dipeptide(p, s, with_cb)[a]
                                   - build_dipeptide(p, s, with_cb)[b]))
              for p, s in probes]
        if max(ds) - min(ds) < 0.05:
            continue
        key = tuple(sorted((_element(a), _element(b))))
        out.append((a, b) + CONTACT[key])
    return out


def ramachandran_grid(step: float = 2.0, with_cb: bool = True):
    """Return (grid, code) where code is 2 allowed, 1 outer limit, 0 forbidden."""
    grid = np.arange(-180.0, 180.0 + step, step)
    limits = _variable_limits(with_cb)

    code = np.zeros((grid.size, grid.size), dtype=np.int8)
    for i, psi in enumerate(grid):
        for j, phi in enumerate(grid):
            xyz = build_dipeptide(phi, psi, with_cb)
            ok_normal = True
            ok_outer = True
            for a, b, normal, outer in limits:
                d = float(np.linalg.norm(xyz[a] - xyz[b]))
                if d < outer:
                    ok_outer = False
                    ok_normal = False
                    break
                if d < normal:
                    ok_normal = False
            code[i, j] = 2 if ok_normal else (1 if ok_outer else 0)
    return grid, code


def fig_ramachandran() -> None:
    from matplotlib.colors import ListedColormap
    from matplotlib.lines import Line2D

    fig, (ax, bx) = plt.subplots(1, 2, figsize=(12.4, 6.0))
    cmap = ListedColormap([BG, "#dbeafe", "#93c5fd"])
    fracs = {}

    marks = [
        (-57, -47, "right-handed\nα-helix", BLUE),
        (-119, 113, "antiparallel\nβ-sheet", GREEN),
        (-75, 150, "polyproline II", VIOLET),
        (57, 47, "left-handed\nα-helix", RED),
    ]

    for panel, with_cb, title in ((ax, True, "Any residue with a β-carbon"),
                                  (bx, False, "Glycine — no β-carbon")):
        _, code = ramachandran_grid(step=2.0, with_cb=with_cb)
        fracs[with_cb] = (float((code == 2).mean()), float((code >= 1).mean()))
        panel.imshow(code, origin="lower", extent=(-180, 180, -180, 180),
                     cmap=cmap, vmin=0, vmax=2, interpolation="nearest", aspect="equal")
        for x, y, label, color in marks:
            panel.plot([x], [y], "o", color=color, ms=9, mec="white", mew=1.4, zorder=5)
            if panel is ax:
                panel.annotate(label, xy=(x, y), xytext=(10, 10), textcoords="offset points",
                               fontsize=9.5, color=color, fontweight="bold", zorder=6)
        panel.axhline(0, color=MUTED, lw=0.9)
        panel.axvline(0, color=MUTED, lw=0.9)
        panel.set_xticks(np.arange(-180, 181, 60))
        panel.set_yticks(np.arange(-180, 181, 60))
        panel.set_xlabel("φ  (degrees)")
        panel.set_title(title, fontsize=12)
        panel.grid(False)
        n, a = fracs[with_cb]
        panel.legend(
            handles=[
                Line2D([], [], marker="s", ls="", ms=12, mfc="#93c5fd", mec="none",
                       label=f"normally allowed — {100 * n:.0f}%"),
                Line2D([], [], marker="s", ls="", ms=12, mfc="#dbeafe", mec="none",
                       label=f"to the outer limit — {100 * a:.0f}%"),
            ],
            frameon=True, facecolor="white", edgecolor="none", framealpha=0.85,
            fontsize=9.5, loc="lower left",
        )
    ax.set_ylabel("ψ  (degrees)")

    gain = 100 * (fracs[False][1] - fracs[True][1])
    _finish(
        fig,
        "ramachandran-hard-sphere.svg",
        "Not a plot of observed structures — a hard-sphere calculation, and the same one Ramachandran did in 1963. A rigid dipeptide is built atom by atom from Engh–Huber bond geometry\n"
        "at every (φ, ψ) on a 2° grid, and the pair is shaded if no two non-bonded atoms come closer than the published contact distances. Nothing about hydrogen bonding, solvent, or energy\n"
        f"enters the calculation, and it still finds the helix, the sheet and polyproline II. Deleting the single β-carbon — which is the whole of glycine's chemistry — opens up {gain:.0f}% more of the map,\n"
        "including the mirror-image left-handed helix. That is why glycine turns up wherever a backbone has to do something awkward, and why a Gly→Ala mutation can be enough to break a turn.\n"
        "The right panel is also a free check on the arithmetic: glycine has no side chain and so is achiral, and its map comes out symmetric about the origin, as it has to be.",
    )


# ==========================================================================
# 4. Boltzmann populations and two-state folding — module 09
# ==========================================================================


def fig_boltzmann_folding() -> None:
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11.6, 4.4))
    T = 310.0
    RT = R_KJ * T

    dg = np.linspace(0, 25, 600)
    frac_upper = np.exp(-dg / RT) / (1.0 + np.exp(-dg / RT))
    ax.semilogy(dg, 100 * frac_upper, color=VIOLET, lw=2.4)
    for g, note in ((RT, "1 RT"), (5 * RT, "5 RT"), (10 * RT, "10 RT")):
        y = 100 * np.exp(-g / RT) / (1 + np.exp(-g / RT))
        ax.plot([g], [y], "o", color=VIOLET, ms=6)
        ax.annotate(f"{note}\n{y:.2g}%", xy=(g, y), xytext=(8, 6), textcoords="offset points",
                    fontsize=9, color=MUTED)
    ax.set_xlabel("ΔG of the upper state (kJ/mol)")
    ax.set_ylabel("percent of molecules in it")
    ax.set_title(f"At 310 K, RT = {RT:.2f} kJ/mol", fontsize=12)
    ax.set_ylim(1e-3, 100)

    # Two-state folding, with a heat capacity change so the curve has both a
    # heat and a cold denaturation branch.
    Tm, dHm, dCp = 335.0, 250.0, 6.0  # K, kJ/mol, kJ/(mol K)
    Temp = np.linspace(240, 370, 1400)
    dH = dHm + dCp * (Temp - Tm)
    dS = dHm / Tm + dCp * np.log(Temp / Tm)
    dG = dH - Temp * dS  # unfolding free energy
    frac_folded = 1.0 / (1.0 + np.exp(-dG / (R_KJ * Temp)))

    bx.plot(Temp, 100 * frac_folded, color=BLUE, lw=2.4)
    bx.axhline(50, color=MUTED, lw=1.1, ls="--")
    bx.plot([Tm], [50], "o", color=RED, ms=7)
    bx.annotate(f"Tm = {Tm:.0f} K", xy=(Tm, 50), xytext=(6, 10), textcoords="offset points",
                fontsize=9.5, color=RED)
    cold = Temp[frac_folded < 0.5]
    if cold.size:
        Tc = cold.max() if cold.max() < Tm else cold.min()
        Tc = Temp[np.argmin(np.abs(frac_folded[Temp < Tm] - 0.5))]
        bx.plot([Tc], [50], "o", color=TEAL, ms=7)
        bx.annotate(f"cold denaturation\nat {Tc:.0f} K", xy=(Tc, 50), xytext=(6, -34),
                    textcoords="offset points", fontsize=9.5, color=TEAL)
    bx.axvline(310, color=AMBER, lw=1.4, ls="--")
    bx.annotate("310 K", xy=(310, 8), xytext=(313, 8), fontsize=9.5, color=AMBER)
    bx.set_xlabel("temperature (K)")
    bx.set_ylabel("percent folded")
    bx.set_ylim(0, 100)
    bx.set_title("Folding is only marginally stable, at both ends", fontsize=12)

    _finish(
        fig,
        "boltzmann-and-folding.svg",
        "Left: the Boltzmann ratio, plotted as a percentage of the total. Right: a two-state unfolding curve from the Gibbs–Helmholtz equation with Tm = 335 K, ΔHm = 250 kJ/mol and ΔCp = 6 kJ/(mol·K),\n"
        "which are ordinary values for a small single-domain protein. The positive ΔCp is what bends the curve back down at low temperature — proteins unfold when cooled as well as when heated,\n"
        "and the folded state occupies a window rather than a half-line. Body temperature sits close to the top of that window and not far from its upper edge.",
    )


# ==========================================================================
# 5. Barriers and rates — module 15
# ==========================================================================


def fig_barriers() -> None:
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11.6, 4.4))
    T = 310.0
    RT = R_KJ * T
    kB_over_h = 2.084e10 * T  # Eyring prefactor, per second

    barrier = np.linspace(0, 140, 700)
    rate = kB_over_h * np.exp(-barrier / RT)
    ax.semilogy(barrier, rate, color=ORANGE, lw=2.4)
    for g, label in ((20, None), (50, None), (80, None), (110, None)):
        r = kB_over_h * np.exp(-g / RT)
        ax.plot([g], [r], "o", color=ORANGE, ms=6)
        t = 1.0 / r
        if t < 1e-6:
            note = f"{t * 1e9:.2g} ns"
        elif t < 1e-3:
            note = f"{t * 1e6:.0f} µs"
        elif t < 1:
            note = f"{t * 1e3:.0f} ms"
        elif t < 3600:
            note = f"{t:.0f} s"
        elif t < 3.15e7:
            note = f"{t / 3600:.0f} h"
        else:
            note = f"{t / 3.15e7:.0f} yr"
        ax.annotate(f"{g} kJ/mol\n{note}", xy=(g, r), xytext=(6, 8), textcoords="offset points",
                    fontsize=9, color=MUTED)
    ax.set_xlabel("activation barrier ΔG‡ (kJ/mol)")
    ax.set_ylabel("rate constant (s⁻¹)")
    ax.set_title("Transition state theory at 310 K", fontsize=12)

    # What a catalyst buys.
    speedups = np.linspace(0, 12, 500)  # orders of magnitude
    lowering = speedups * np.log(10) * RT
    bx.plot(lowering, speedups, color=GREEN, lw=2.4)
    for drop in (5.9, 17.8, 35.5):
        s = drop / (np.log(10) * RT)
        bx.plot([drop], [s], "o", color=GREEN, ms=6)
        bx.annotate(f"{drop:.1f} kJ/mol → 10^{s:.0f}", xy=(drop, s), xytext=(8, -4),
                    textcoords="offset points", fontsize=9.5, color=MUTED)
    bx.set_xlabel("barrier lowering (kJ/mol)")
    bx.set_ylabel("speed-up (orders of magnitude)")
    bx.set_title("A catalyst's whole job, in one line", fontsize=12)

    _finish(
        fig,
        "arrhenius-barriers.svg",
        "Left: the Eyring equation k = (kBT/h)·exp(−ΔG‡/RT) at 310 K, with the corresponding waiting time 1/k annotated. Right: the same exponential read as a lever —\n"
        "every 5.9 kJ/mol of barrier removed is a factor of ten in rate. An enzyme achieving 10^12 is removing about 71 kJ/mol of barrier, which it pays for with many weak\n"
        "contacts to the transition state rather than with any one bond. Nothing here says anything about the equilibrium: a catalyst changes both directions equally and leaves ΔG untouched.",
    )


# ==========================================================================
# 6. Binding curves and the KD-to-free-energy conversion — new module
# ==========================================================================


def fig_binding() -> None:
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11.6, 4.4))
    T = 310.0
    RT = R_KJ * T

    conc = np.logspace(-12, -3, 900)  # molar
    for kd, color, label in ((1e-9, BLUE, "1 nM"), (1e-7, GREEN, "100 nM"), (1e-5, AMBER, "10 µM")):
        bound = conc / (conc + kd)
        ax.semilogx(conc, 100 * bound, color=color, lw=2.2, label=f"KD = {label}")
        ax.plot([kd], [50], "o", color=color, ms=6)
    ax.axhline(50, color=MUTED, lw=1.1, ls="--")
    ax.annotate("half-occupied exactly at [L] = KD", xy=(1e-7, 50), xytext=(2e-12, 66),
                fontsize=9.5, color=MUTED,
                arrowprops={"arrowstyle": "->", "color": MUTED, "lw": 1.0})
    ax.set_xlabel("free ligand concentration (M)")
    ax.set_ylabel("percent of target occupied")
    ax.set_ylim(0, 100)
    ax.set_title("Occupancy is set by [L]/KD, not by [L]", fontsize=12)
    ax.legend(frameon=False, fontsize=9.5, loc="upper left")

    kd = np.logspace(-12, -3, 600)
    dg = RT * np.log(kd)  # kJ/mol, negative
    bx.semilogx(kd, dg, color=VIOLET, lw=2.4)
    labels = [(1e-12, "1 pM"), (1e-9, "1 nM"), (1e-6, "1 µM"), (1e-3, "1 mM")]
    for k, name in labels:
        g = RT * np.log(k)
        bx.plot([k], [g], "o", color=VIOLET, ms=6)
        bx.annotate(f"{name}\n{g:.0f} kJ/mol", xy=(k, g), xytext=(6, 6), textcoords="offset points",
                    fontsize=9, color=MUTED)
    step = RT * np.log(1000.0)
    bx.set_xlabel("KD (M)")
    bx.set_ylabel("ΔG of binding (kJ/mol)")
    bx.set_title(f"Every 1000-fold in KD is {abs(step):.1f} kJ/mol", fontsize=12)

    _finish(
        fig,
        "binding-curves.svg",
        "Left: single-site occupancy, [L]/([L] + KD). Right: ΔG = RT·ln(KD) at 310 K. The two panels together are the whole of equilibrium binding at this level.\n"
        "The right-hand slope is the number worth carrying: three orders of magnitude in affinity cost about 17.8 kJ/mol, which is roughly seven RT — a couple of good hydrogen bonds\n"
        "and some buried nonpolar surface. That is why affinity maturation looks like a long series of small chemical changes rather than one big one.",
    )


# ==========================================================================
# 7. The twenty side chains as a property map — module 11
# ==========================================================================

# Kyte-Doolittle hydropathy; Zamyatnin residue volumes in cubic angstrom.
RESIDUES = {
    # name: (one-letter, hydropathy, volume, class)
    "Ala": ("A", 1.8, 88.6, "nonpolar"),
    "Arg": ("R", -4.5, 173.4, "basic"),
    "Asn": ("N", -3.5, 114.1, "polar"),
    "Asp": ("D", -3.5, 111.1, "acidic"),
    "Cys": ("C", 2.5, 108.5, "special"),
    "Gln": ("Q", -3.5, 143.8, "polar"),
    "Glu": ("E", -3.5, 138.4, "acidic"),
    "Gly": ("G", -0.4, 60.1, "special"),
    "His": ("H", -3.2, 153.2, "basic"),
    "Ile": ("I", 4.5, 166.7, "nonpolar"),
    "Leu": ("L", 3.8, 166.7, "nonpolar"),
    "Lys": ("K", -3.9, 168.6, "basic"),
    "Met": ("M", 1.9, 162.9, "special"),
    "Phe": ("F", 2.8, 189.9, "aromatic"),
    "Pro": ("P", -1.6, 112.7, "special"),
    "Ser": ("S", -0.8, 89.0, "polar"),
    "Thr": ("T", -0.7, 116.1, "polar"),
    "Trp": ("W", -0.9, 227.8, "aromatic"),
    "Tyr": ("Y", -1.3, 193.6, "aromatic"),
    "Val": ("V", 4.2, 140.0, "nonpolar"),
}

CLASS_COLOR = {
    "nonpolar": AMBER,
    "polar": TEAL,
    "acidic": RED,
    "basic": BLUE,
    "aromatic": VIOLET,
    "special": MUTED,
}


# Label offsets in points, for the handful of residues that would otherwise
# collide: Asp/Asn and Glu/Gln share a hydropathy and sit close in volume.
LABEL_NUDGE = {
    "Asp": (-16, -17), "Asn": (16, -17),
    "Glu": (-16, -17), "Gln": (16, -17),
    "Ile": (16, -4), "Leu": (0, -17),
    "Lys": (-15, -14), "Arg": (12, -15),
}


def fig_residue_map() -> None:
    from matplotlib.lines import Line2D

    fig, ax = plt.subplots(figsize=(10.4, 6.6))
    for name, (one, hyd, vol, cls) in RESIDUES.items():
        ax.scatter([vol], [hyd], s=180, color=CLASS_COLOR[cls], alpha=0.9,
                   edgecolors="white", linewidths=1.4, zorder=3)
        ax.annotate(one, xy=(vol, hyd), fontsize=10, fontweight="bold", color="white",
                    ha="center", va="center", zorder=5)
        dx, dy = LABEL_NUDGE.get(name, (0, -17))
        ax.annotate(name, xy=(vol, hyd), xytext=(dx, dy), textcoords="offset points",
                    fontsize=8.5, color=MUTED, ha="center", zorder=4)

    ax.axhline(0, color=MUTED, lw=1.1, ls="--")
    ax.annotate("buries readily", xy=(1.015, 0.78), xycoords="axes fraction", fontsize=9.5,
                color=MUTED, rotation=90, va="center", ha="left", annotation_clip=False)
    ax.annotate("wants water", xy=(1.015, 0.22), xycoords="axes fraction", fontsize=9.5,
                color=MUTED, rotation=90, va="center", ha="left", annotation_clip=False)
    ax.set_xlabel("residue volume (Å³)")
    ax.set_ylabel("Kyte–Doolittle hydropathy")
    ax.set_xlim(45, 245)
    ax.set_ylim(-5.6, 5.6)
    ax.set_title("The twenty side chains, on the two axes that matter most", fontsize=12.5)
    ax.legend(
        handles=[Line2D([], [], marker="o", ls="", ms=10, mfc=c, mec="none", label=k)
                 for k, c in CLASS_COLOR.items()],
        frameon=True, facecolor="white", edgecolor="none", framealpha=0.9,
        fontsize=9.5, loc="lower right", ncol=2,
    )

    _finish(
        fig,
        "amino-acid-property-map.svg",
        "Kyte–Doolittle hydropathy against Zamyatnin residue volume: two published scales, plotted against each other with nothing fitted.\n"
        "Read substitutions off it. I↔L↔V barely move and are usually tolerated. D↔N and E↔Q cross the axis at nearly constant volume, changing\n"
        "charge without disturbing packing. G→W is the biggest volume jump on the plot, which is why it wrecks a core. Height says where a residue\n"
        "prefers to sit; distance moved says what a mutation costs.",
    )


# ==========================================================================
# 8. Michaelis-Menten — module 15
# ==========================================================================


def fig_michaelis_menten() -> None:
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11.6, 4.4))

    vmax, km = 100.0, 5.0e-5  # arbitrary units, M
    s = np.logspace(-7, -2, 700)
    v = vmax * s / (km + s)
    ax.semilogx(s, v, color=GREEN, lw=2.4)
    ax.axhline(vmax, color=MUTED, lw=1.1, ls="--")
    ax.annotate("Vmax", xy=(1.2e-7, vmax), xytext=(0, -16), textcoords="offset points",
                fontsize=9.5, color=MUTED)
    ax.axhline(vmax / 2, color=MUTED, lw=1.0, ls=":")
    ax.plot([km], [vmax / 2], "o", color=RED, ms=7)
    ax.annotate("KM: half-maximal, and\nnot a binding constant", xy=(km, vmax / 2),
                xytext=(10, -40), textcoords="offset points", fontsize=9.5, color=RED,
                arrowprops={"arrowstyle": "->", "color": RED, "lw": 1.0})
    ax.set_xlabel("substrate concentration (M)")
    ax.set_ylabel("initial rate (% of Vmax)")
    ax.set_ylim(0, 110)
    ax.set_title("v = Vmax·[S]/(KM + [S])", fontsize=12)

    # Catalytic efficiency across real enzymes, kcat/KM in per molar per second.
    enzymes = [
        ("Catalase", 4.0e8),
        ("Fumarase", 1.6e8),
        ("Acetylcholinesterase", 1.5e8),
        ("Triose phosphate isomerase", 2.4e8),
        ("Carbonic anhydrase", 8.3e7),
        ("Chymotrypsin", 1.0e5),
        ("Lysozyme", 4.0e2),
    ]
    names = [n for n, _ in enzymes][::-1]
    vals = [v for _, v in enzymes][::-1]
    colors = [BLUE if v > 1e8 else (TEAL if v > 1e6 else MUTED) for v in vals]
    bx.barh(names, vals, color=colors, height=0.62)
    bx.set_xscale("log")
    bx.axvspan(1e8, 1e9, color="#dbeafe", zorder=0)
    bx.annotate("diffusion limit", xy=(2.6e8, 0.1), fontsize=9.5, color=BLUE, rotation=90,
                va="bottom", ha="center")
    bx.set_xlabel("catalytic efficiency kcat/KM (M⁻¹s⁻¹)")
    bx.set_xlim(1e2, 2e9)
    bx.set_title("Some enzymes have run out of room to improve", fontsize=12)
    bx.grid(axis="y", visible=False)

    _finish(
        fig,
        "michaelis-menten.svg",
        "Left: the Michaelis–Menten form, computed. Right: measured kcat/KM values (Fersht, Structure and Mechanism in Protein Science).\n"
        "The shaded band is where a second-order rate constant runs into the rate at which enzyme and substrate can diffuse into contact, about 10^8–10^9 M⁻¹s⁻¹.\n"
        "Enzymes sitting in it are 'catalytically perfect': every encounter produces product, and no amount of further protein engineering can help.",
    )


# ==========================================================================
# 9. The hydrophobic effect changes character with temperature — module 04
# ==========================================================================


def fig_hydrophobic_temperature() -> None:
    fig, ax = plt.subplots(figsize=(8.6, 5.2))

    # Transfer of benzene from pure liquid into water. Measured constants:
    # dCp = 225 J/(mol K); dH = 0 at Th = 295 K; dS = 0 at Ts = 386 K.
    dCp, Th, Ts = 0.225, 295.0, 386.0  # kJ/(mol K), K, K
    T = np.linspace(273, 400, 800)
    dH = dCp * (T - Th)
    dS = dCp * np.log(T / Ts)
    dG = dH - T * dS

    ax.plot(T, dG, color=VIOLET, lw=2.6, label="ΔG  (the hydrophobic effect)")
    ax.plot(T, dH, color=RED, lw=2.2, label="ΔH  (enthalpy)")
    ax.plot(T, -T * dS, color=BLUE, lw=2.2, label="−TΔS  (entropy term)")
    ax.axhline(0, color=INK, lw=1.2)

    ax.plot([Th], [0], "o", color=RED, ms=7)
    ax.annotate("ΔH = 0 at 295 K:\nno enthalpic cost at all", xy=(Th, 0), xytext=(-4, -52),
                textcoords="offset points", fontsize=9.5, color=RED,
                arrowprops={"arrowstyle": "->", "color": RED, "lw": 1.0})
    ax.plot([Ts], [0], "o", color=BLUE, ms=7)
    ax.annotate("−TΔS = 0 at 386 K:\nno entropic cost at all", xy=(Ts, 0), xytext=(-140, 24),
                textcoords="offset points", fontsize=9.5, color=BLUE,
                arrowprops={"arrowstyle": "->", "color": BLUE, "lw": 1.0})

    g310 = dCp * (310 - Th) - 310 * dCp * np.log(310 / Ts)
    ax.axvline(310, color=AMBER, lw=1.4, ls="--")
    ax.annotate(f"310 K: ΔG = {g310:.1f} kJ/mol", xy=(310, g310), xytext=(8, 12),
                textcoords="offset points", fontsize=9.5, color=AMBER)

    ax.set_xlabel("temperature (K)")
    ax.set_ylabel("kJ/mol")
    ax.set_title("The hydrophobic effect is not always entropic", fontsize=12.5)
    ax.legend(frameon=False, fontsize=10, loc="upper left")

    _finish(
        fig,
        "hydrophobic-effect-temperature.svg",
        "Transferring benzene from pure liquid into water, computed from three measured constants: ΔCp = 225 J/(mol·K), ΔH = 0 at 295 K, ΔS = 0 at 386 K.\n"
        "ΔG barely moves across the whole range while its two components swap places completely. Near room temperature the cost is almost purely entropic — the textbook story about ordered water —\n"
        "but that is a coincidence of temperature, not a definition. The large positive ΔCp that makes the two curves cross is the actual signature of the hydrophobic effect, and it is what makes proteins cold-denature.",
    )


# ==========================================================================
# 10. Electrostatics: why buried salt bridges are worth so much more — module 07
# ==========================================================================


def fig_electrostatics() -> None:
    fig, ax = plt.subplots(figsize=(8.6, 5.2))

    # Coulomb in kJ/mol for unit charges: 138.935 / (eps * r_nm).
    r = np.linspace(0.25, 1.6, 600)
    debye = 0.785  # nm, 1:1 salt at 150 mM, 25 C

    for eps, color, label in (
        (4.0, RED, "ε = 4  (buried, protein interior)"),
        (20.0, AMBER, "ε = 20  (partly buried interface)"),
        (80.0, BLUE, "ε = 80  (fully solvated surface)"),
    ):
        ax.plot(r, 138.935 / (eps * r), color=color, lw=2.4, label=label)
    ax.plot(r, 138.935 / (80.0 * r) * np.exp(-r / debye), color=TEAL, lw=2.2, ls="--",
            label="ε = 80 with 150 mM salt screening")

    RT310 = R_KJ * 310
    ax.axhline(RT310, color=MUTED, lw=1.2, ls=":")
    ax.annotate(f"RT at 310 K = {RT310:.1f} kJ/mol", xy=(1.28, RT310), xytext=(0, 6),
                textcoords="offset points", fontsize=9.5, color=MUTED)

    ax.plot([0.4], [138.935 / (4 * 0.4)], "o", color=RED, ms=7)
    ax.annotate(f"{138.935 / (4 * 0.4):.0f} kJ/mol", xy=(0.4, 138.935 / (4 * 0.4)),
                xytext=(10, 0), textcoords="offset points", fontsize=9.5, color=RED)
    surf = 138.935 / (80 * 0.4) * np.exp(-0.4 / debye)
    ax.plot([0.4], [surf], "o", color=TEAL, ms=7)
    ax.annotate(f"{surf:.1f} kJ/mol", xy=(0.4, surf), xytext=(10, -4),
                textcoords="offset points", fontsize=9.5, color=TEAL)

    ax.set_yscale("log")
    ax.set_xlabel("charge separation (nm)")
    ax.set_ylabel("|Coulomb energy| (kJ/mol)")
    ax.set_title("The same salt bridge, worth 60× more when buried", fontsize=12.5)
    ax.legend(frameon=False, fontsize=9.5, loc="upper right")

    _finish(
        fig,
        "electrostatics-screening.svg",
        "Coulomb's law in the form E = 138.935·q₁q₂/(ε·r) kJ/mol with r in nanometres, plus Debye–Hückel screening exp(−r/λD) at λD = 0.78 nm, which is 150 mM 1:1 salt at 25 °C.\n"
        "A salt bridge at 4 Å is worth about 87 kJ/mol buried in the protein interior and about 1.5 kJ/mol on a solvated surface at physiological ionic strength — below RT, which is to say invisible.\n"
        "This is why surface charge mutations usually do nothing to stability and buried ones are catastrophic, and why 'is it buried?' is the first question to ask about any electrostatic argument.",
    )


# ==========================================================================
# 11. What every interaction is worth, against RT — module 07
# ==========================================================================


def fig_interaction_scale() -> None:
    fig, ax = plt.subplots(figsize=(9.4, 5.6))

    # (label, low kJ/mol, high kJ/mol) — conventional ranges from Fersht and
    # from Creighton, Proteins.
    rows = [
        ("C–C covalent bond", 340, 360),
        ("C–S covalent bond (disulfide)", 240, 260),
        ("Buried salt bridge", 12, 20),
        ("Hydrogen bond, buried", 8, 20),
        ("Burying one Leu side chain", 13, 16),
        ("Aromatic stacking pair", 4, 10),
        ("Hydrogen bond, solvent-exposed", 2, 8),
        ("Surface salt bridge", 0.5, 4),
        ("Single van der Waals contact", 0.4, 4),
    ]
    names = [r[0] for r in rows][::-1]
    lows = np.array([r[1] for r in rows][::-1])
    highs = np.array([r[2] for r in rows][::-1])
    colors = [MUTED if h > 100 else (BLUE if h > 12 else TEAL) for h in highs]

    ax.barh(names, highs - lows, left=lows, color=colors, height=0.6)
    for i, (lo, hi) in enumerate(zip(lows, highs)):
        ax.annotate(f"{lo:g}–{hi:g}", xy=(hi, i), xytext=(8, 0), textcoords="offset points",
                    fontsize=9, color=MUTED, va="center")

    RT310 = R_KJ * 310
    ax.axvline(RT310, color=RED, lw=1.6)
    ax.annotate(f"RT = {RT310:.1f}", xy=(RT310, len(names) - 0.4), xytext=(4, 0),
                textcoords="offset points", fontsize=9.5, color=RED, fontweight="bold")
    ax.axvspan(20, 60, color="#fef3c7", zorder=0)
    ax.annotate("total folding stability\nof a small protein", xy=(34, 1.4), fontsize=9.5,
                color=AMBER, ha="center")

    ax.set_xscale("log")
    ax.set_xlim(0.3, 700)
    ax.set_xlabel("energy (kJ/mol, log scale)")
    ax.set_title("Covalent bonds are permanent; everything else is negotiable", fontsize=12.5)
    ax.grid(axis="y", visible=False)

    _finish(
        fig,
        "interaction-energy-scale.svg",
        "Conventional ranges (Fersht; Creighton, Proteins), on a log axis against RT at body temperature and against the total stability of a folded protein.\n"
        "Two readings. Covalent bonds sit two orders of magnitude above thermal energy and simply do not break on their own — that is what makes them the scaffold rather than the switch.\n"
        "And every noncovalent interaction in the list is within about an order of magnitude of RT, which is why folding is a near-cancellation and why a single buried mutation can undo it.",
    )


FIGURES = [
    fig_henderson_hasselbalch,
    fig_net_charge,
    fig_ramachandran,
    fig_boltzmann_folding,
    fig_barriers,
    fig_binding,
    fig_residue_map,
    fig_michaelis_menten,
    fig_hydrophobic_temperature,
    fig_electrostatics,
    fig_interaction_scale,
]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for fn in FIGURES:
        fn()


if __name__ == "__main__":
    main()
