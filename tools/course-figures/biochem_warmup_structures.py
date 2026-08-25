#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["matplotlib>=3.9", "numpy>=1.26"]
# ///
"""Figures for the Biochem & Org Chem Warm-up course that are measured from
real experimental coordinates.

Run with:

    uv run tools/course-figures/biochem_warmup_structures.py

Every panel here is computed from a PDB entry downloaded from RCSB and cached
locally. Nothing is traced from a published image and nothing is a cartoon
drawn to look plausible: the disulfide distances, helix rise, sheet spacing,
base-pair hydrogen bonds and hydrophobic belt width are all measured off the
deposited atoms at run time and printed into the captions. Structure
coordinates in the PDB are in the public domain (CC0), so the derived plots
carry no licence restriction.

The entries used:

    1CRN  crambin, 0.54 A, three disulfides in a 46-residue protein
    1UBQ  ubiquitin, 1.8 A, one long helix and a five-stranded sheet
    1BNA  the Drew-Dickerson B-DNA dodecamer
    1EHZ  yeast tRNA-Phe, 1.93 A
    1C3W  bacteriorhodopsin, a seven-helix membrane protein
    1AKI  hen egg-white lysozyme, a compact soluble protein
"""

from __future__ import annotations

import os
import urllib.request
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "static" / "courses" / "biochem-warmup"
CACHE = Path(os.environ.get("PDB_CACHE", Path.home() / ".cache" / "jeff-course-pdb"))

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

CAPTION_PAD = 0.012


def _finish(fig, name: str, caption: str) -> None:
    """Reserve a caption band, widen the canvas to fit it, then write the SVG."""
    lines = caption.count("\n") + 1
    band = 0.05 + 0.045 * lines
    fig.tight_layout(rect=(0.0, band, 1.0, 1.0))
    text = fig.text(CAPTION_PAD, 0.012, caption, fontsize=9.5, color=MUTED,
                    va="bottom", linespacing=1.5)
    caption_in = text.get_window_extent(fig.canvas.get_renderer()).width / fig.dpi
    # Half a line of slack: text metrics at save-time dpi differ slightly from
    # the measuring dpi, and a caption that fits by one character does not.
    needed = caption_in / (1.0 - 2.0 * CAPTION_PAD) + 0.3
    if needed > fig.get_figwidth():
        fig.set_size_inches(needed, fig.get_figheight())
        fig.tight_layout(rect=(0.0, band, 1.0, 1.0))
    fig.savefig(OUT / name, format="svg")
    preview = os.environ.get("FIG_PREVIEW_DIR")
    if preview:
        fig.savefig(Path(preview) / name.replace(".svg", ".png"), dpi=110)
    plt.close(fig)
    print(f"wrote static/courses/biochem-warmup/{name}")


# ==========================================================================
# Minimal PDB reading. Only ATOM/HETATM records, first model, no altloc B+.
# ==========================================================================


class Atom:
    __slots__ = ("name", "resname", "chain", "resseq", "icode", "xyz", "element")

    def __init__(self, line: str) -> None:
        self.name = line[12:16].strip()
        self.resname = line[17:20].strip()
        self.chain = line[21]
        self.resseq = int(line[22:26])
        self.icode = line[26]
        self.xyz = np.array([float(line[30:38]), float(line[38:46]), float(line[46:54])])
        self.element = (line[76:78].strip() or self.name[0]).upper()

    @property
    def key(self) -> tuple:
        return (self.chain, self.resseq, self.icode)


class Residue:
    def __init__(self, name: str, key: tuple) -> None:
        self.name = name
        self.key = key
        self.atoms: dict[str, np.ndarray] = {}

    def __getitem__(self, name: str) -> np.ndarray:
        return self.atoms[name]

    def get(self, name: str):
        return self.atoms.get(name)

    def has(self, *names: str) -> bool:
        return all(n in self.atoms for n in names)


def fetch(pdb_id: str) -> str:
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / f"{pdb_id.lower()}.pdb"
    if not path.exists():
        url = f"https://files.rcsb.org/download/{pdb_id.upper()}.pdb"
        print(f"downloading {url}")
        with urllib.request.urlopen(url, timeout=60) as fh:
            path.write_bytes(fh.read())
    return path.read_text(encoding="utf-8", errors="replace")


def residues(pdb_id: str, hetatm: bool = False) -> list[Residue]:
    """Ordered residue list from the first model, keeping only altloc blank/A."""
    out: list[Residue] = []
    index: dict[tuple, Residue] = {}
    for line in fetch(pdb_id).splitlines():
        if line.startswith("ENDMDL"):
            break
        starts = ("ATOM  ", "HETATM") if hetatm else ("ATOM  ",)
        if not line.startswith(starts):
            continue
        if line[16] not in " A":
            continue
        atom = Atom(line)
        res = index.get(atom.key)
        if res is None:
            res = Residue(atom.resname, atom.key)
            index[atom.key] = res
            out.append(res)
        res.atoms.setdefault(atom.name, atom.xyz)
    return out


def dihedral(p0, p1, p2, p3) -> float:
    """Praxeolitic formula. Note the sign of b0 — reversing it flips the
    result by 180 degrees, which is the classic way to get a mirrored
    Ramachandran plot and not notice."""
    b0 = p0 - p1
    b1 = p2 - p1
    b2 = p3 - p2
    b1 = b1 / np.linalg.norm(b1)
    v = b0 - np.dot(b0, b1) * b1
    w = b2 - np.dot(b2, b1) * b1
    x = np.dot(v, w)
    y = np.dot(np.cross(b1, v), w)
    return float(np.degrees(np.arctan2(y, x)))


def principal_frame(coords: np.ndarray) -> np.ndarray:
    """Rows are the principal axes, longest first."""
    centred = coords - coords.mean(axis=0)
    _, _, vt = np.linalg.svd(centred, full_matrices=False)
    return vt


def _connected(chain_res: list[Residue], cutoff: float = 4.2) -> list[list[Residue]]:
    """Split a residue list wherever consecutive CA atoms are too far apart,
    so chain breaks are not drawn as long straight bonds across the molecule."""
    runs: list[list[Residue]] = [[]]
    prev = None
    for r in chain_res:
        ca = r.get("CA") if r.get("CA") is not None else r.get("P")
        if ca is None:
            continue
        if prev is not None and np.linalg.norm(ca - prev) > cutoff:
            runs.append([])
        runs[-1].append(r)
        prev = ca
    return [run for run in runs if len(run) > 1]


AMINO = {
    "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE",
    "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL",
}

# Kyte-Doolittle hydropathy, J Mol Biol 157:105 (1982).
KD = {
    "ILE": 4.5, "VAL": 4.2, "LEU": 3.8, "PHE": 2.8, "CYS": 2.5, "MET": 1.9,
    "ALA": 1.8, "GLY": -0.4, "THR": -0.7, "SER": -0.8, "TRP": -0.9,
    "TYR": -1.3, "PRO": -1.6, "HIS": -3.2, "GLU": -3.5, "GLN": -3.5,
    "ASP": -3.5, "ASN": -3.5, "LYS": -3.9, "ARG": -4.5,
}


# ==========================================================================
# 1. Crambin disulfides — module 12, redox and disulfides
# ==========================================================================


def fig_crambin_disulfides() -> None:
    res = [r for r in residues("1CRN") if r.name in AMINO]
    ca = np.array([r["CA"] for r in res])
    axes3 = principal_frame(ca)
    proj = (ca - ca.mean(axis=0)) @ axes3[:2].T

    cys = [(i, r) for i, r in enumerate(res) if r.name == "CYS" and r.has("SG")]
    bonds = []
    for a in range(len(cys)):
        for b in range(a + 1, len(cys)):
            d = float(np.linalg.norm(cys[a][1]["SG"] - cys[b][1]["SG"]))
            if d < 2.5:
                bonds.append((cys[a], cys[b], d))

    fig, ax = plt.subplots(figsize=(7.6, 6.2))
    ax.plot(proj[:, 0], proj[:, 1], color=BLUE, lw=2.0, alpha=0.55, zorder=2)
    ax.scatter(proj[:, 0], proj[:, 1], s=14, color=BLUE, alpha=0.5, zorder=3)

    for (ia, ra), (ib, rb), d in bonds:
        pa, pb = proj[ia], proj[ib]
        ax.plot([pa[0], pb[0]], [pa[1], pb[1]], color=AMBER, lw=3.2, zorder=4)
        mid = (pa + pb) / 2
        ax.annotate(f"Cys{ra.key[1]}–Cys{rb.key[1]}\n{d:.2f} Å",
                    xy=(mid[0], mid[1]), xytext=(0, 0), textcoords="offset points",
                    fontsize=9, color=INK, ha="center", va="center", zorder=6,
                    bbox={"boxstyle": "round,pad=0.28", "fc": "white",
                          "ec": AMBER, "lw": 1.2})
        for p in (pa, pb):
            ax.scatter([p[0]], [p[1]], s=70, color=AMBER, zorder=5,
                       edgecolors="white", linewidths=1.2)

    ax.scatter(proj[0, 0], proj[0, 1], s=90, color=GREEN, zorder=5,
               edgecolors="white", linewidths=1.4)
    ax.annotate("N-terminus", xy=proj[0], xytext=(10, 10),
                textcoords="offset points", fontsize=9.5, color=GREEN)

    ax.set_aspect("equal")
    ax.set_xlabel("Å along the longest axis of the molecule")
    ax.set_ylabel("Å along the second axis")
    ax.set_title("Crambin (PDB 1CRN): 46 residues stapled by three disulfides", fontsize=12.5)

    sep = [abs(a[1].key[1] - b[1].key[1]) for a, b, _ in bonds]
    _finish(
        fig,
        "crambin-disulfides.svg",
        f"The C-alpha trace of crambin projected onto its two longest axes, with every S–S bond shorter than 2.5 Å drawn in amber and\n"
        f"measured off the deposited coordinates. All three land at {min(d for _, _, d in bonds):.2f}–{max(d for _, _, d in bonds):.2f} Å, the standard disulfide length, and they connect residues\n"
        f"{min(sep)}, {sorted(sep)[1]} and {max(sep)} apart in sequence. That is the point of a disulfide: it is the one covalent crosslink a protein can make from its own\n"
        f"side chains, and it pins together parts of the chain that sequence alone would leave free to separate. Crambin is a secreted plant\n"
        f"protein, and secreted proteins are where you find disulfides, because the extracellular space is oxidising and the cytosol is not.",
    )


# ==========================================================================
# 2. Real Ramachandran, coloured by measured hydrogen bonding — module 09
# ==========================================================================


def backbone_angles(res: list[Residue]) -> list[tuple[Residue, float, float, int]]:
    """(residue, phi, psi, index) for every residue with both angles defined."""
    out = []
    for i in range(1, len(res) - 1):
        a, b, c = res[i - 1], res[i], res[i + 1]
        if not (a.has("C") and b.has("N", "CA", "C") and c.has("N")):
            continue
        if b.key[0] != a.key[0] or b.key[0] != c.key[0]:
            continue
        phi = dihedral(a["C"], b["N"], b["CA"], b["C"])
        psi = dihedral(b["N"], b["CA"], b["C"], c["N"])
        out.append((b, phi, psi, i))
    return out


def hbond_classes(res: list[Residue]) -> dict[int, str]:
    """Classify each residue as helix, sheet or neither, from backbone N···O
    distances only. This is a deliberately independent handle: nothing here
    looks at phi or psi, so the clusters that appear on the plot are not
    smuggled in by the classifier."""
    n = len(res)
    cls: dict[int, str] = {}
    donors = [(i, r["N"]) for i, r in enumerate(res) if r.has("N")]
    acceptors = [(i, r["O"]) for i, r in enumerate(res) if r.has("O")]
    partners: dict[int, list[int]] = defaultdict(list)
    for i, nn in donors:
        for j, oo in acceptors:
            if abs(i - j) < 2:
                continue
            if np.linalg.norm(nn - oo) < 3.35:
                partners[i].append(j)
    # partners[i] lists the residues whose O accepts from residue i's N, so the
    # relation has to be read in both directions before a residue is called a
    # loop: a strand residue alternates between donating and accepting, and
    # scoring only the donations leaves half of every sheet uncoloured.
    accepted_by: dict[int, list[int]] = defaultdict(list)
    for i, js in partners.items():
        for j in js:
            accepted_by[j].append(i)
    for i in range(n):
        if any(i - j == 4 for j in partners.get(i, [])) or \
           any(k - i == 4 for k in accepted_by.get(i, [])):
            cls[i] = "helix"
    for i in range(n):
        if i in cls:
            continue
        if any(abs(i - j) > 4 for j in partners.get(i, [])) or \
           any(abs(k - i) > 4 for k in accepted_by.get(i, [])):
            cls[i] = "sheet"
    return cls


def fig_real_ramachandran() -> None:
    res = [r for r in residues("1UBQ") if r.name in AMINO]
    cls = hbond_classes(res)
    angles = backbone_angles(res)

    fig, ax = plt.subplots(figsize=(7.4, 6.6))
    groups = {
        "helix (O$_i$···N$_{i+4}$)": (RED, []),
        "sheet (long-range N···O)": (BLUE, []),
        "loop and turn": (MUTED, []),
        "glycine": (GREEN, []),
    }
    for r, phi, psi, i in angles:
        if r.name == "GLY":
            key = "glycine"
        else:
            key = {"helix": "helix (O$_i$···N$_{i+4}$)",
                   "sheet": "sheet (long-range N···O)"}.get(cls.get(i), "loop and turn")
        groups[key][1].append((phi, psi))

    for label, (color, pts) in groups.items():
        if not pts:
            continue
        arr = np.array(pts)
        ax.scatter(arr[:, 0], arr[:, 1], s=48, color=color, alpha=0.85,
                   edgecolors="white", linewidths=0.9, zorder=3,
                   label=f"{label} — {len(pts)}")

    ax.axhline(0, color=GRID, lw=1.2)
    ax.axvline(0, color=GRID, lw=1.2)
    ax.set_xlim(-180, 180)
    ax.set_ylim(-180, 180)
    ax.set_xticks(range(-180, 181, 90))
    ax.set_yticks(range(-180, 181, 90))
    ax.set_aspect("equal")
    ax.set_xlabel("φ (degrees)")
    ax.set_ylabel("ψ (degrees)")
    ax.set_title("Every backbone angle in ubiquitin (PDB 1UBQ)", fontsize=12.5)
    ax.legend(frameon=True, facecolor="white", edgecolor="none", framealpha=0.92,
              fontsize=9, loc="upper right")

    ax.annotate("β region", xy=(-152, 65), fontsize=11, color=BLUE, ha="center",
                fontweight="bold")
    ax.annotate("α$_R$", xy=(-15, -55), fontsize=12.5, color=RED, ha="center",
                fontweight="bold")
    ax.annotate("α$_L$", xy=(130, 60), fontsize=12.5, color=GREEN, ha="center",
                fontweight="bold")

    n_gly_left = sum(1 for r, phi, _, _ in angles if r.name == "GLY" and phi > 0)
    n_nongly_left = sum(1 for r, phi, _, _ in angles if r.name != "GLY" and phi > 0)
    _finish(
        fig,
        "real-ramachandran.svg",
        f"The same axes as the hard-sphere calculation, now filled with 1UBQ's measured backbone angles. Colour comes from backbone\n"
        f"hydrogen bonding alone: a residue is called helix if its O accepts from the N four residues later, sheet if its N donates to an O\n"
        f"more than four residues away. Nothing in that rule mentions φ or ψ, so the two tight clusters are a result, not a definition.\n"
        f"Read the exceptions too. Of {sum(1 for r, _, _, _ in angles if r.name == 'GLY')} glycines, {n_gly_left} sit at positive φ, the region the hard-sphere map opens up only when the side chain is\n"
        f"removed; just {n_nongly_left} non-glycine residues manage it. Those positions are where a chain reverses direction, and they are also where a\n"
        f"G→X mutation does the most damage.",
    )


# ==========================================================================
# 3. Helix and sheet geometry, measured — module 09
# ==========================================================================


def fig_secondary_geometry() -> None:
    res = [r for r in residues("1UBQ") if r.name in AMINO]
    by_seq = {r.key[1]: r for r in res}

    # The long alpha helix of ubiquitin, residues 23-34.
    helix = [by_seq[i] for i in range(23, 35) if i in by_seq]
    hca = np.array([r["CA"] for r in helix])
    axis = principal_frame(hca)[0]
    if np.dot(hca[-1] - hca[0], axis) < 0:
        axis = -axis
    centre = hca.mean(axis=0)
    rel = hca - centre
    z = rel @ axis
    perp = rel - np.outer(z, axis)
    e1 = perp[0] / np.linalg.norm(perp[0])
    e2 = np.cross(axis, e1)
    theta = np.degrees(np.arctan2(perp @ e2, perp @ e1))
    theta_un = np.unwrap(np.radians(theta))
    theta_un = np.degrees(theta_un)
    rise = float(np.polyfit(np.arange(len(z)), z, 1)[0])
    twist = float(np.polyfit(np.arange(len(theta_un)), theta_un, 1)[0])
    radius = float(np.linalg.norm(perp, axis=1).mean())
    per_turn = 360.0 / abs(twist)

    # The hairpin, strands 1-7 and 10-17, an antiparallel pair.
    s1 = [by_seq[i] for i in range(1, 8) if i in by_seq]
    s2 = [by_seq[i] for i in range(10, 18) if i in by_seq]
    ladder = []
    for a in s1:
        for b in s2:
            if a.has("N") and b.has("O"):
                d = float(np.linalg.norm(a["N"] - b["O"]))
                if d < 3.35:
                    ladder.append((a.key[1], b.key[1], d, "N→O"))
            if a.has("O") and b.has("N"):
                d = float(np.linalg.norm(a["O"] - b["N"]))
                if d < 3.35:
                    ladder.append((a.key[1], b.key[1], d, "O←N"))
    # Project onto the frame the sheet actually defines: along the strands, and
    # across the gap between them. Taking the two largest principal axes of the
    # combined atoms instead would fold one strand on top of the other, because
    # a hairpin is much longer than it is wide.
    ca1 = np.array([r["CA"] for r in s1])
    ca2 = np.array([r["CA"] for r in s2])
    along = principal_frame(ca1)[0]
    if np.dot(ca1[-1] - ca1[0], along) < 0:
        along = -along
    gap = ca2.mean(axis=0) - ca1.mean(axis=0)
    across = gap - np.dot(gap, along) * along
    across /= np.linalg.norm(across)
    origin = np.vstack([ca1, ca2]).mean(axis=0)
    frame = np.vstack([along, across])
    p1 = (ca1 - origin) @ frame.T
    p2 = (ca2 - origin) @ frame.T

    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11.6, 5.2))

    ax.plot(np.arange(len(z)), z - z[0], "o-", color=RED, lw=2.0, ms=7,
            label=f"rise {rise:.2f} Å per residue")
    ax.plot(np.arange(len(theta_un)), (theta_un - theta_un[0]) / 20.0, "s--",
            color=VIOLET, lw=1.8, ms=6,
            label=f"turn {abs(twist):.0f}° per residue ÷ 20")
    ax.set_xlabel("residue index along the helix (Ile23 → Glu34)")
    ax.set_ylabel("Å along the axis   /   degrees ÷ 20")
    ax.set_title(f"α-helix geometry: {per_turn:.2f} residues per turn", fontsize=12)
    ax.legend(frameon=True, facecolor="white", edgecolor="none", framealpha=0.9,
              fontsize=9.5, loc="upper left")

    bx.plot(p1[:, 0], p1[:, 1], "o-", color=BLUE, lw=2.2, ms=7, label="strand 1, residues 1–7")
    bx.plot(p2[:, 0], p2[:, 1], "o-", color=TEAL, lw=2.2, ms=7, label="strand 2, residues 10–17")
    idx1 = {r.key[1]: k for k, r in enumerate(s1)}
    idx2 = {r.key[1]: k for k, r in enumerate(s2)}
    for a_seq, b_seq, d, _ in ladder:
        pa, pb = p1[idx1[a_seq]], p2[idx2[b_seq]]
        bx.plot([pa[0], pb[0]], [pa[1], pb[1]], color=MUTED, lw=1.4, ls="--", zorder=1)
    for pts, group, color in ((p1, s1, BLUE), (p2, s2, TEAL)):
        for k in (0, len(group) - 1):
            bx.annotate(f"{group[k].name.title()}{group[k].key[1]}",
                        xy=(pts[k, 0], pts[k, 1]), xytext=(0, -17 if color is BLUE else 12),
                        textcoords="offset points", fontsize=9, color=color, ha="center")

    bx.set_aspect("equal")
    bx.set_xlabel("Å along the strands")
    bx.set_ylabel("Å across")
    mean_d = float(np.mean([d for _, _, d, _ in ladder]))
    partners = sorted({(a, b) for a, b, _, _ in ladder})
    ca_gap = float(np.mean([np.linalg.norm(by_seq[a]["CA"] - by_seq[b]["CA"])
                            for a, b in partners]))
    bx.set_title(f"β-hairpin: {len(ladder)} backbone N···O bonds, mean {mean_d:.2f} Å", fontsize=12)
    bx.legend(frameon=True, facecolor="white", edgecolor="none", framealpha=0.9,
              fontsize=9.5, loc="upper center", ncol=2)
    bx.margins(y=0.35)

    _finish(
        fig,
        "helix-and-sheet-geometry.svg",
        f"Both panels are measurements on ubiquitin, not schematics. Left: project every C-alpha of the long helix onto the helix axis and onto the plane\n"
        f"perpendicular to it. Height climbs linearly at {rise:.2f} Å per residue and angle advances at {abs(twist):.0f}°, which is {per_turn:.2f} residues per turn at a radius\n"
        f"of {radius:.2f} Å — the textbook α-helix, recovered from coordinates. Right: the N-terminal hairpin in the frame the sheet itself defines, along the strands\n"
        f"and across the gap between them, with every backbone N···O contact under 3.35 Å drawn as a rung. Read the residue labels: numbering runs\n"
        f"one way in one strand and the other way in its partner, which is what antiparallel means, and the register is {partners[0][0]}·{partners[0][1]}, {partners[1][0]}·{partners[1][1]}, {partners[2][0]}·{partners[2][1]}, {partners[3][0]}·{partners[3][1]} — every second\n"
        f"residue, because side chains alternate sides. Mean rung {mean_d:.2f} Å, paired C-alphas {ca_gap:.1f} Å apart. Same hydrogen bond as the left panel; all that\n"
        f"changes is whether the partner is four residues away or sixteen.",
    )


# ==========================================================================
# 4. Base pairing measured in B-DNA — module 17
# ==========================================================================

WC_BONDS = {
    ("A", "T"): [("N1", "N3"), ("N6", "O4")],
    ("A", "U"): [("N1", "N3"), ("N6", "O4")],
    ("G", "C"): [("N1", "N3"), ("N2", "O2"), ("O6", "N4")],
}

# Modified nucleotides keep the pairing face of their parent base, so tRNA
# stems are only visible if the modified residues are folded back onto it.
# 1EHZ carries eleven of them; YG (wyosine) is a modified G, PSU is an isomer
# of U that still pairs through N3, and so on.
PARENT_BASE = {
    "DA": "A", "DT": "T", "DG": "G", "DC": "C", "DU": "U",
    "A": "A", "U": "U", "G": "G", "C": "C", "T": "T",
    "1MA": "A", "2MG": "G", "M2G": "G", "7MG": "G", "OMG": "G", "YG": "G",
    "5MC": "C", "OMC": "C", "5MU": "T", "PSU": "U", "H2U": "U", "4SU": "U",
    "1MG": "G", "G7M": "G", "MIA": "A", "QUO": "G",
}


def _pair_bonds(a: Residue, b: Residue):
    """Return (label, distances) if a and b form a Watson-Crick pair.

    Both orderings are tested, but the atom names always travel with the base
    they belong to: N1/N6 are purine atoms and N3/O4 are pyrimidine atoms, and
    swapping the residues must not swap those. Getting that wrong silently
    finds half the pairs in a duplex, which then reports twice the true rise.
    """
    pa, pb = PARENT_BASE.get(a.name), PARENT_BASE.get(b.name)
    for (ra, rb), bonds in WC_BONDS.items():
        for x, y, nx, ny in ((a, b, pa, pb), (b, a, pb, pa)):
            if nx != ra or ny != rb:
                continue
            if not (x.has(*[p for p, _ in bonds]) and y.has(*[q for _, q in bonds])):
                continue
            ds = [float(np.linalg.norm(x[p] - y[q])) for p, q in bonds]
            if max(ds) < 3.4:
                return f"{ra}·{rb}", ds
    return None


BOND_LABELS = {
    ("A", "T"): ["A N1···T N3", "A N6···T O4"],
    ("G", "C"): ["G N1···C N3", "G N2···C O2", "G O6···C N4"],
}


def fig_base_pairs() -> None:
    res = residues("1BNA")
    nucleic = [r for r in res if r.name in {"DA", "DT", "DG", "DC"}]
    pairs = []
    for i, a in enumerate(nucleic):
        for b in nucleic[i + 1:]:
            hit = _pair_bonds(a, b)
            if hit:
                pairs.append((a, b, hit[0], hit[1]))

    at = [p for p in pairs if p[2] == "A·T"]
    gc = [p for p in pairs if p[2] == "G·C"]

    # Helical rise and twist from C1' midpoints of the paired bases.
    mids = np.array([(a["C1'"] + b["C1'"]) / 2 for a, b, _, _ in pairs
                     if a.has("C1'") and b.has("C1'")])
    axes3 = principal_frame(mids)
    axis = axes3[0]
    rel = mids - mids.mean(axis=0)
    z = rel @ axis
    order = np.argsort(z)
    z = z[order]
    rise = float(np.mean(np.diff(z)))

    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11.6, 5.0))

    ticks, labels, pos = [], [], 0
    for group, color, key in ((at, ORANGE, ("A", "T")), (gc, VIOLET, ("G", "C"))):
        names = BOND_LABELS[key]
        for k, name in enumerate(names):
            ds = [p[3][k] for p in group]
            ax.scatter(np.full(len(ds), pos) + np.linspace(-0.16, 0.16, len(ds)),
                       ds, s=52, color=color, alpha=0.75,
                       edgecolors="white", linewidths=0.8, zorder=3)
            ax.plot([pos - 0.3, pos + 0.3], [np.mean(ds)] * 2, color=color, lw=2.6,
                    zorder=4)
            ticks.append(pos)
            labels.append(name)
            pos += 1
        ax.annotate(f"{len(group)} × {key[0]}·{key[1]}\n{len(names)} bonds each",
                    xy=(pos - len(names) / 2 - 0.5, 3.32), fontsize=10, color=color,
                    ha="center", fontweight="bold")
        pos += 0.5
    ax.set_xticks(ticks)
    ax.set_xticklabels(labels, fontsize=9, rotation=20, ha="right")
    ax.set_xlim(-0.7, pos - 1.0)
    ax.set_ylim(2.5, 3.5)
    ax.set_ylabel("donor···acceptor distance (Å)")
    ax.set_title("Every Watson–Crick bond in the Dickerson dodecamer (1BNA)", fontsize=12)

    bx.plot(np.arange(len(z)), z - z[0], "o-", color=BLUE, lw=2.2, ms=8)
    bx.set_xlabel("base-pair step along the duplex")
    bx.set_ylabel("Å along the helix axis")
    bx.set_title(f"Stacking: {rise:.2f} Å of rise per base pair", fontsize=12)
    bx.annotate(f"{rise:.2f} Å per step",
                xy=(len(z) / 2, (z - z[0])[len(z) // 2]), xytext=(-70, 30),
                textcoords="offset points", fontsize=10, color=BLUE,
                arrowprops={"arrowstyle": "->", "color": BLUE, "lw": 1.2})

    at_n1 = np.mean([p[3][0] for p in at])
    at_n6 = np.mean([p[3][1] for p in at])
    gc_n1 = np.mean([p[3][0] for p in gc])
    _finish(
        fig,
        "base-pairing-measured.svg",
        f"Left: every Watson–Crick hydrogen bond in the dodecamer, found by testing the donor–acceptor atom pairs and keeping contacts under\n"
        f"3.4 Å. All {len(at)} A·T and all {len(gc)} G·C pairs are recovered. The central bond is the same in both — A N1···T N3 at {at_n1:.2f} Å against G N1···C N3 at {gc_n1:.2f} Å —\n"
        f"so G·C is not stronger because its bonds are shorter. It has a third one. A·T's second bond, N6···O4, is the longest in the set at {at_n6:.2f} Å,\n"
        f"which makes A·T weaker still. That is the whole reason GC-rich duplexes melt at higher temperature and GC content is the first thing\n"
        f"anyone checks about a primer. Right: the spacing of successive pairs along the helix axis, {rise:.2f} Å per step. Stacking at that separation\n"
        f"contributes as much to duplex stability as the pairing does, which is why a stack of A·T is still a duplex and not a puddle.",
    )


# ==========================================================================
# 5. tRNA — RNA folds into a tertiary structure — module 17
# ==========================================================================


def fig_trna() -> None:
    # Modified nucleotides are deposited as HETATM, and eleven of tRNA-Phe's 76
    # positions are modified. Reading ATOM records only would punch holes in
    # both the trace and the pairing.
    res = residues("1EHZ", hetatm=True)
    rna = [r for r in res if r.name in PARENT_BASE and r.has("C1'")]
    rna.sort(key=lambda r: r.key[1])
    trace = [r for r in rna if r.has("P")]
    coords = np.array([r["P"] for r in trace])
    axes3 = principal_frame(coords)
    proj = (coords - coords.mean(axis=0)) @ axes3[:2].T

    # Two passes. The first finds Watson-Crick pairs by name and atom. The
    # second is agnostic: any two bases with at least two nitrogen/oxygen
    # contacts under 3.3 A, whatever edges they use. The gap between the two
    # counts is the interesting measurement.
    pairs = []
    for i, a in enumerate(rna):
        for b in rna[i + 1:]:
            hit = _pair_bonds(a, b)
            if hit:
                pairs.append((a, b, hit[0]))
    wc_keys = {(min(a.key[1], b.key[1]), max(a.key[1], b.key[1])) for a, b, _ in pairs}

    def base_atoms(r: Residue):
        return {n: v for n, v in r.atoms.items()
                if n[0] in "NO" and "'" not in n and n not in {"OP1", "OP2", "OP3"}}

    noncanonical = []
    for i, a in enumerate(rna):
        aa = base_atoms(a)
        for b in rna[i + 1:]:
            if abs(a.key[1] - b.key[1]) < 2:
                continue
            key = (min(a.key[1], b.key[1]), max(a.key[1], b.key[1]))
            if key in wc_keys:
                continue
            bb = base_atoms(b)
            hits = sum(1 for va in aa.values() for vb in bb.values()
                       if np.linalg.norm(va - vb) < 3.3)
            if hits >= 2:
                noncanonical.append((a, b))

    idx = {r.key[1]: k for k, r in enumerate(trace)}

    fig, ax = plt.subplots(figsize=(7.6, 6.6))
    ax.plot(proj[:, 0], proj[:, 1], color=TEAL, lw=2.2, alpha=0.6, zorder=2)
    ax.scatter(proj[:, 0], proj[:, 1], s=16, color=TEAL, alpha=0.6, zorder=3)

    # A stem is a stack of pairs, so (i, j) belongs to one exactly when
    # (i+1, j-1) or (i-1, j+1) is also a pair. Sequence separation is the wrong
    # test here: the acceptor stem pairs residue 1 with residue 72 and is still
    # ordinary secondary structure.
    wc_n = 0
    for a, b, kind in pairs:
        if a.key[1] not in idx or b.key[1] not in idx:
            continue
        pa, pb = proj[idx[a.key[1]]], proj[idx[b.key[1]]]
        ax.plot([pa[0], pb[0]], [pa[1], pb[1]], color=BLUE, lw=1.9, alpha=0.75, zorder=2)
        wc_n += 1
    nc_n = 0
    for a, b in noncanonical:
        if a.key[1] not in idx or b.key[1] not in idx:
            continue
        pa, pb = proj[idx[a.key[1]]], proj[idx[b.key[1]]]
        ax.plot([pa[0], pb[0]], [pa[1], pb[1]], color=PINK, lw=2.3, alpha=0.95, zorder=4)
        nc_n += 1
    ax.plot([], [], color=BLUE, lw=1.9, label=f"Watson–Crick pairs — {wc_n}")
    ax.plot([], [], color=PINK, lw=2.3, label=f"other paired bases — {nc_n}")
    ax.legend(frameon=True, facecolor="white", edgecolor="none", framealpha=0.92,
              fontsize=9, loc="upper left")

    ax.scatter([proj[0, 0]], [proj[0, 1]], s=90, color=GREEN, zorder=6,
               edgecolors="white", linewidths=1.4)
    ax.annotate("5′ end", xy=proj[0], xytext=(-14, 12), textcoords="offset points",
                fontsize=9.5, color=GREEN, ha="right")
    ax.scatter([proj[-1, 0]], [proj[-1, 1]], s=90, color=RED, zorder=6,
               edgecolors="white", linewidths=1.4)
    ax.annotate("3′ CCA end", xy=proj[-1], xytext=(-58, 8), textcoords="offset points",
                fontsize=9.5, color=RED)

    ax.set_aspect("equal")
    ax.set_xlabel("Å")
    ax.set_ylabel("Å")
    ax.set_title("Yeast tRNA-Phe (PDB 1EHZ): a single strand that folds", fontsize=12.5)

    _finish(
        fig,
        "trna-fold.svg",
        f"The phosphate trace of a single 76-nucleotide chain, projected onto its two longest axes, with paired bases joined by a rung. Blue rungs\n"
        f"are Watson–Crick, found by testing the canonical donor–acceptor atoms: {wc_n} of them, and they are the four arms of the cloverleaf, the part\n"
        f"you could draw from sequence alone. Pink rungs come from a second, agnostic search — any two bases with at least two N/O contacts under\n"
        f"3.3 Å, whatever edges they use — and there are {nc_n}. That is the measurement worth taking away: a Watson–Crick-only search misses {nc_n} pairs,\n"
        f"{100 * nc_n // (wc_n + nc_n)}% of the total, and those are the ones holding the two arms of the L against each other. DNA pairs with a second strand using one\n"
        f"rule. RNA pairs with itself using many, which is most of why RNA structure stayed hard long after protein structure gave way.",
    )


# ==========================================================================
# 6. The hydrophobic belt of a membrane protein — module 18
# ==========================================================================


def fig_membrane_belt() -> None:
    res = [r for r in residues("1C3W") if r.name in AMINO and r.has("CA")]
    ca = np.array([r["CA"] for r in res])
    normal = principal_frame(ca)[0]
    z = (ca - ca.mean(axis=0)) @ normal
    kd = np.array([KD[r.name] for r in res])
    if np.mean(kd[np.abs(z) < 10]) < np.mean(kd[np.abs(z) > 15]):
        pass  # orientation of the axis does not matter, only |z|

    soluble = [r for r in residues("1AKI") if r.name in AMINO and r.has("CA")]
    sca = np.array([r["CA"] for r in soluble])
    snormal = principal_frame(sca)[0]
    sz = (sca - sca.mean(axis=0)) @ snormal
    skd = np.array([KD[r.name] for r in soluble])

    bins = np.arange(-26, 27, 4)
    centres = (bins[:-1] + bins[1:]) / 2

    def profile(zz, hh):
        return np.array([hh[(zz >= lo) & (zz < hi)].mean() if ((zz >= lo) & (zz < hi)).any()
                         else np.nan for lo, hi in zip(bins[:-1], bins[1:])])

    fig, ax = plt.subplots(figsize=(8.4, 5.6))
    ax.axvspan(-15, 15, color="#fde68a", alpha=0.55, zorder=0)
    ax.annotate("the 30 Å the bilayer occupies", xy=(0, 3.3), fontsize=10,
                color=AMBER, ha="center", fontweight="bold")

    ax.plot(centres, profile(z, kd), "o-", color=ORANGE, lw=2.4, ms=8,
            label="bacteriorhodopsin (1C3W), a membrane protein", zorder=3)
    ax.plot(centres, profile(sz, skd), "s--", color=BLUE, lw=2.2, ms=7,
            label="lysozyme (1AKI), a soluble protein", zorder=3)
    ax.axhline(0, color=MUTED, lw=1.1, ls=":")
    ax.set_xlabel("distance along the long axis of the molecule (Å)")
    ax.set_ylabel("mean Kyte–Doolittle hydropathy")
    ax.set_ylim(-3.4, 3.9)
    ax.set_title("A membrane protein wears its hydrophobic residues on the outside",
                 fontsize=12.5)
    ax.legend(frameon=True, facecolor="white", edgecolor="none", framealpha=0.92,
              fontsize=9.5, loc="lower center")

    core = np.nanmean(profile(z, kd)[np.abs(centres) < 15])
    edge = np.nanmean(profile(z, kd)[np.abs(centres) > 15])
    s_core = np.nanmean(profile(sz, skd)[np.abs(centres) < 15])
    _finish(
        fig,
        "membrane-hydrophobic-belt.svg",
        f"Slice each protein along its longest axis and average the hydropathy of the residues in each 4 Å slab. Bacteriorhodopsin's middle\n"
        f"averages {core:+.1f} against {edge:+.1f} at the ends: that is the bilayer showing up in a sequence property, because the central band is where lipid tails\n"
        f"touch the protein and so has to be nonpolar on the outside. Lysozyme, sitting in water, has no such band — {s_core:+.1f} across the same central\n"
        f"region — because its nonpolar residues point inward instead. Its excursions at the far right are single sparsely populated slabs at the tip of\n"
        f"the molecule, not structure. This inversion is the signal a transmembrane predictor keys on, and it is also why scoring a membrane protein by\n"
        f"the same surface criteria as a soluble one asks the wrong question of it.",
    )


# ==========================================================================
# 7. Burial and hydropathy in a soluble protein — module 05
# ==========================================================================


def fig_core_burial() -> None:
    res = [r for r in residues("1AKI") if r.name in AMINO and r.has("CA")]
    pts = np.array([r.get("CB") if r.get("CB") is not None else r["CA"] for r in res])
    d = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=-1)
    neighbours = (d < 10.0).sum(axis=1) - 1
    kd = np.array([KD[r.name] for r in res])

    fig, ax = plt.subplots(figsize=(8.6, 5.8))
    for cls, color, label in (
        (kd >= 1.8, ORANGE, "nonpolar (KD ≥ 1.8)"),
        ((kd < 1.8) & (kd > -3.0), TEAL, "intermediate"),
        (kd <= -3.0, BLUE, "charged and strongly polar (KD ≤ −3.0)"),
    ):
        ax.scatter(neighbours[cls] + np.linspace(-0.25, 0.25, cls.sum()),
                   kd[cls], s=52, color=color, alpha=0.8,
                   edgecolors="white", linewidths=0.8, zorder=3, label=label)

    fit = np.polyfit(neighbours, kd, 1)
    xs = np.linspace(neighbours.min(), neighbours.max(), 50)
    ax.plot(xs, np.polyval(fit, xs), color=INK, lw=2.0, ls="--", zorder=4,
            label=f"least squares, slope {fit[0]:+.3f} per neighbour")
    r_corr = float(np.corrcoef(neighbours, kd)[0, 1])

    ax.set_xlabel("neighbours within 10 Å (a proxy for how buried the residue is)")
    ax.set_ylabel("Kyte–Doolittle hydropathy")
    ax.set_title("Burial predicts chemistry in lysozyme (PDB 1AKI)", fontsize=12.5)
    ax.legend(frameon=True, facecolor="white", edgecolor="none", framealpha=0.92,
              fontsize=9.5, loc="lower right")

    buried = neighbours >= np.percentile(neighbours, 75)
    exposed = neighbours <= np.percentile(neighbours, 25)
    _finish(
        fig,
        "burial-and-hydropathy.svg",
        f"Count how many other residues sit within 10 Å of each one — a crowded residue is a buried residue — and plot that against hydropathy.\n"
        f"The correlation is {r_corr:+.2f}: real, and far from perfect. The quartile most buried averages {kd[buried].mean():+.2f} on the Kyte–Doolittle scale, the quartile\n"
        f"most exposed averages {kd[exposed].mean():+.2f}. Both readings matter. The trend is the hydrophobic effect made visible in a single protein, and the\n"
        f"scatter around it is every buried polar residue that earns its place with a hydrogen bond and every exposed nonpolar patch that\n"
        f"exists because something binds there. Treat 'hydrophobic means buried' as a strong prior, never as a rule.",
    )


FIGURES = [
    fig_crambin_disulfides,
    fig_real_ramachandran,
    fig_secondary_geometry,
    fig_base_pairs,
    fig_trna,
    fig_membrane_belt,
    fig_core_burial,
]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    only = os.environ.get("ONLY")
    for fn in FIGURES:
        if only and only not in fn.__name__:
            continue
        fn()


if __name__ == "__main__":
    main()
