#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["matplotlib>=3.9", "numpy>=1.26"]
# ///
"""Generate the computed figures for the Machine Learning for Structural Biology course.

Run with:

    uv run tools/course-figures/ml_structural_biology_figures.py

Figures are written as SVG into `static/courses/ml-structural-biology/`. Only the
data-driven plots live here. The conceptual diagrams in the same directory
(`01-field-map.svg` through `27-agent-loop.svg`) are hand-authored SVG and are
not touched by this script.

Every number plotted below is computed from a closed form stated in the
corresponding course module, or simulated with a fixed seed, so a figure and the
module text around it cannot drift apart. Nothing here is traced or redrawn from
a published figure.
"""

from __future__ import annotations

import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).resolve().parents[2] / "static" / "courses" / "ml-structural-biology"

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


def _finish(fig, name: str, caption: str) -> None:
    """Lay the axes out above a reserved caption band, then write the SVG."""
    lines = caption.count("\n") + 1
    band = 0.05 + 0.045 * lines
    fig.tight_layout(rect=(0.0, band, 1.0, 1.0))
    fig.text(0.012, 0.012, caption, fontsize=9.5, color=MUTED, va="bottom", linespacing=1.5)
    path = OUT / name
    fig.savefig(path, format="svg")
    preview = os.environ.get("FIG_PREVIEW_DIR")
    if preview:
        fig.savefig(Path(preview) / name.replace(".svg", ".png"), dpi=110)
    plt.close(fig)
    print(f"wrote {path.relative_to(OUT.parents[2])}")


# --------------------------------------------------------------------------
# 1. The contrast transfer function — module 18
# --------------------------------------------------------------------------

LAMBDA_300KV = 0.0197  # electron wavelength in angstrom at 300 kV
CS = 2.7e7  # spherical aberration, 2.7 mm expressed in angstrom
AMPLITUDE_CONTRAST = 0.10


def ctf(k: np.ndarray, defocus_um: float) -> np.ndarray:
    """Weak-phase CTF. Underfocus is positive; k is in inverse angstrom."""
    dz = defocus_um * 1e4  # micrometres to angstrom
    chi = np.pi * LAMBDA_300KV * dz * k**2 - 0.5 * np.pi * CS * LAMBDA_300KV**3 * k**4
    a = AMPLITUDE_CONTRAST
    return -(np.sqrt(1 - a**2) * np.sin(chi) + a * np.cos(chi))


def fig_ctf() -> None:
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11.6, 4.3))

    k = np.linspace(1e-4, 0.25, 4000)
    for dz, color in ((0.5, BLUE), (1.0, GREEN), (2.0, AMBER)):
        ax.plot(k, ctf(k, dz), color=color, lw=1.6, label=f"defocus {dz} µm")
    ax.axhline(0, color=MUTED, lw=1.0)
    ax.set_xlabel("spatial frequency (Å$^{-1}$)")
    ax.set_ylabel("CTF")
    ax.set_ylim(-1.5, 1.15)
    ax.set_title("Every zero destroys a frequency", fontsize=12)
    ax.legend(frameon=False, fontsize=9.5, loc="lower center", ncols=3)

    secondary = ax.secondary_xaxis("top", functions=(lambda x: x, lambda x: x))
    ticks = np.array([1 / 20, 1 / 10, 1 / 6, 1 / 4])
    secondary.set_xticks(ticks)
    secondary.set_xticklabels(["20 Å", "10 Å", "6 Å", "4 Å"], fontsize=9)
    secondary.tick_params(colors=MUTED)

    # First zero against defocus, and the sqrt(lambda * dz) approximation.
    dz_um = np.linspace(0.2, 3.0, 400)
    k_fine = np.linspace(1e-4, 0.5, 60000)
    first_zero = []
    for dz in dz_um:
        c = ctf(k_fine, dz)
        sign_change = np.where(np.diff(np.sign(c)) != 0)[0]
        first_zero.append(1.0 / k_fine[sign_change[0]] if len(sign_change) else np.nan)
    bx.plot(dz_um, first_zero, color=RED, lw=2.0, label="numerical first zero")
    bx.plot(
        dz_um,
        np.sqrt(LAMBDA_300KV * dz_um * 1e4),
        color=MUTED,
        lw=1.6,
        ls="--",
        label=r"$\sqrt{\lambda\,\Delta z}$ approximation",
    )
    bx.set_xlabel("defocus (µm)")
    bx.set_ylabel("resolution of the first zero (Å)")
    bx.set_title("More defocus buys contrast and costs resolution", fontsize=12)
    bx.legend(frameon=False, fontsize=9.5)

    _finish(
        fig,
        "18-ctf-curves.svg",
        "Weak-phase CTF at 300 kV (λ = 0.0197 Å), Cs = 2.7 mm, 10% amplitude contrast.\n"
        "The dashed line is the small-Cs approximation used in the module 21 drill; it tracks the exact zero to within a few per cent over this range.",
    )


# --------------------------------------------------------------------------
# 2. The DDPM noise schedule — module 12
# --------------------------------------------------------------------------


def fig_ddpm_schedule() -> None:
    T = 1000
    beta = np.linspace(1e-4, 0.02, T)
    alpha_bar = np.cumprod(1.0 - beta)
    t = np.arange(1, T + 1)

    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11.6, 4.3))

    ax.plot(t, np.sqrt(alpha_bar), color=BLUE, lw=2.0, label=r"$\sqrt{\bar\alpha_t}$  (signal)")
    ax.plot(t, np.sqrt(1 - alpha_bar), color=RED, lw=2.0, label=r"$\sqrt{1-\bar\alpha_t}$  (noise)")
    ax.set_xlabel("timestep $t$")
    ax.set_ylabel("coefficient")
    ax.set_ylim(0, 1.05)
    ax.set_title(r"$x_t=\sqrt{\bar\alpha_t}\,x_0+\sqrt{1-\bar\alpha_t}\,\epsilon$", fontsize=12)
    ax.legend(frameon=False, fontsize=9.5, loc="center right")

    snr = alpha_bar / (1 - alpha_bar)
    bx.semilogy(t, snr, color=VIOLET, lw=2.0)
    bx.axhline(1.0, color=MUTED, lw=1.2, ls="--")
    crossing = int(np.argmin(np.abs(snr - 1.0)))
    bx.axvline(t[crossing], color=MUTED, lw=1.0, ls=":")
    bx.annotate(
        f"SNR = 1 at t ≈ {t[crossing]}",
        xy=(t[crossing], 1.0),
        xytext=(t[crossing] + 60, 40),
        fontsize=9.5,
        color=MUTED,
        arrowprops={"arrowstyle": "-", "color": MUTED, "lw": 1.0},
    )
    bx.set_xlabel("timestep $t$")
    bx.set_ylabel(r"SNR $=\bar\alpha_t/(1-\bar\alpha_t)$")
    bx.set_title("Roughly three-quarters of the schedule sits below SNR 1", fontsize=12)

    _finish(
        fig,
        "12-ddpm-schedule.svg",
        "The original DDPM schedule: β linear from 1e-4 to 0.02 over T = 1000 steps.\n"
        "Coarse structure is decided in the low-SNR steps on the right; the high-SNR steps on the left only refine detail.",
    )


# --------------------------------------------------------------------------
# 3. TM-score normalisation — module 08
# --------------------------------------------------------------------------


def d0_of_length(L: np.ndarray | float) -> np.ndarray | float:
    return 1.24 * np.cbrt(np.asarray(L, dtype=float) - 15.0) - 1.8


def fig_tm_score() -> None:
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11.6, 4.3))

    L = np.arange(20, 1001)
    ax.plot(L, d0_of_length(L), color=BLUE, lw=2.0)
    for length in (50, 100, 300, 1000):
        offset = {50: (10, -16), 100: (10, -16), 300: (10, -16), 1000: (-12, -22)}[length]
        ax.plot([length], [d0_of_length(length)], "o", color=RED, ms=6)
        ax.annotate(
            f"L={length}: $d_0$={d0_of_length(length):.1f} Å",
            xy=(length, d0_of_length(length)),
            xytext=offset,
            textcoords="offset points",
            fontsize=9.5,
            color=MUTED,
            ha="right" if length == 1000 else "left",
        )
    ax.set_xlabel("chain length $L$")
    ax.set_ylabel("$d_0$ (Å)")
    ax.set_title(r"$d_0 = 1.24\,\sqrt[3]{L-15} - 1.8$", fontsize=12)

    d = np.linspace(0, 20, 500)
    for length, color in ((50, RED), (100, AMBER), (300, GREEN), (1000, BLUE)):
        contribution = 1.0 / (1.0 + (d / d0_of_length(length)) ** 2)
        bx.plot(d, contribution, color=color, lw=1.8, label=f"L = {length}")
    bx.axhline(0.5, color=MUTED, lw=1.0, ls="--")
    bx.set_xlabel("distance after superposition $d_i$ (Å)")
    bx.set_ylabel(r"per-residue term $1/(1+(d_i/d_0)^2)$")
    bx.set_title("The same 5 Å error counts differently by length", fontsize=12)
    bx.legend(frameon=False, fontsize=9.5)

    _finish(
        fig,
        "08-tm-score-normalisation.svg",
        "TM-score's length normalisation is the whole reason it can be compared across proteins: a fixed 0.5 threshold means the same thing at L = 50 and L = 1000.\n"
        "The dashed line marks the distance at which a residue contributes half its maximum — by construction, exactly $d_0$.",
    )


# --------------------------------------------------------------------------
# 4. Boltzmann populations and the accuracy they demand — module 25
# --------------------------------------------------------------------------

RT_310 = 8.314e-3 * 310.0  # kJ/mol


def fig_boltzmann() -> None:
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11.6, 4.3))

    dg = np.linspace(0, 20, 400)
    minority = 100.0 * np.exp(-dg / RT_310) / (1.0 + np.exp(-dg / RT_310))
    ax.semilogy(dg, minority, color=BLUE, lw=2.0)
    for gap, label in ((RT_310, "RT"), (6.0, "6 kJ/mol"), (12.0, "12 kJ/mol")):
        pct = 100.0 * np.exp(-gap / RT_310) / (1.0 + np.exp(-gap / RT_310))
        ax.plot([gap], [pct], "o", color=RED, ms=6)
        ax.annotate(
            f"{label}: {pct:.1f}%",
            xy=(gap, pct),
            xytext=(8, 6),
            textcoords="offset points",
            fontsize=9.5,
            color=MUTED,
        )
    ax.set_xlabel(r"free energy gap $\Delta G$ (kJ/mol)")
    ax.set_ylabel("population of the upper state (%)")
    ax.set_title(f"At 310 K, RT = {RT_310:.2f} kJ/mol", fontsize=12)

    err = np.linspace(0, 8, 400)
    bx.plot(err, np.exp(err / RT_310), color=RED, lw=2.0)
    bx.axhline(2.0, color=MUTED, lw=1.2, ls="--")
    two_fold = RT_310 * np.log(2.0)
    bx.axvline(two_fold, color=MUTED, lw=1.0, ls=":")
    bx.annotate(
        f"a factor-of-two population error\nneeds only {two_fold:.2f} kJ/mol of energy error",
        xy=(two_fold, 2.0),
        xytext=(two_fold + 0.4, 9.0),
        fontsize=9.5,
        color=MUTED,
        arrowprops={"arrowstyle": "-", "color": MUTED, "lw": 1.0},
    )
    bx.set_yscale("log")
    bx.set_xlabel("error in the free energy difference (kJ/mol)")
    bx.set_ylabel("resulting factor error in the population ratio")
    bx.set_title("Energies enter exponentially", fontsize=12)

    _finish(
        fig,
        "25-boltzmann-populations.svg",
        "Why equilibrium sampling is a harder target than it looks: predicting a population to within a factor of two requires free energies good to about 1.8 kJ/mol,\n"
        "which is well below the systematic error of most force fields — and a 1% state, the kind allostery often turns on, sits 12 kJ/mol up.",
    )


# --------------------------------------------------------------------------
# 5. What an Evoformer-class model costs — modules 06 and 09
# --------------------------------------------------------------------------


def fig_evoformer_cost() -> None:
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11.6, 4.3))

    L = np.arange(50, 3001)
    c_z = 128
    one_copy_mb = L**2 * c_z * 2 / 1e6  # bf16
    ax.loglog(L, one_copy_mb, color=BLUE, lw=2.0, label="one pair tensor")
    ax.loglog(L, one_copy_mb * 48, color=RED, lw=2.0, label="one copy per block (48 blocks)")
    ax.axhline(80_000, color=MUTED, lw=1.2, ls="--")
    ax.annotate("80 GB", xy=(2600, 80_000), xytext=(0, 7), textcoords="offset points",
                fontsize=9.5, color=MUTED, ha="right")
    for length in (200, 500, 1500):
        ax.plot([length], [length**2 * c_z * 2 / 1e6], "o", color=INK, ms=5)
        ax.annotate(
            f"L={length}: {length**2 * c_z * 2 / 1e6:.0f} MB",
            xy=(length, length**2 * c_z * 2 / 1e6),
            xytext=(6, -14),
            textcoords="offset points",
            fontsize=9,
            color=MUTED,
        )
    ax.set_xlabel("chain length $L$")
    ax.set_ylabel("memory (MB, bf16)")
    ax.set_title(r"Pair tensor: $L^2 c_z$, $c_z=128$", fontsize=12)
    ax.legend(frameon=False, fontsize=9.5, loc="lower right")

    lengths = np.array([100, 200, 300, 500, 800, 1200, 2000, 3000])
    rel_triangle = (lengths / 300.0) ** 3
    rel_pair = (lengths / 300.0) ** 2
    width = 0.38
    idx = np.arange(len(lengths))
    bx.bar(idx - width / 2, rel_pair, width, color=BLUE, label=r"pair memory $\propto L^2$")
    bx.bar(idx + width / 2, rel_triangle, width, color=RED, label=r"triangle update $\propto L^3$")
    bx.set_yscale("log")
    bx.set_xticks(idx)
    bx.set_xticklabels([str(v) for v in lengths])
    bx.set_xlabel("chain length $L$")
    bx.set_ylabel("cost relative to $L=300$")
    bx.set_title("Quadrupling the length is 64× the triangle term", fontsize=12)
    bx.legend(frameon=False, fontsize=9.5, loc="upper left")

    _finish(
        fig,
        "06-evoformer-cost.svg",
        "The two numbers that govern AlphaFold-class engineering. Memory is quadratic in length and compute is cubic, so long chains exhaust memory first and then compute.\n"
        "The 80 GB line is a single H100; the upper curve assumes one pair tensor retained per block, which is what naive activation storage costs before checkpointing.",
    )


# --------------------------------------------------------------------------
# 6. lDDT is local, RMSD is global — module 08
# --------------------------------------------------------------------------


def _compact_chain(rng: np.random.Generator, n: int, step: float = 3.8) -> np.ndarray:
    """A self-avoiding-ish random chain with roughly protein-like density."""
    pts = np.zeros((n, 3))
    direction = rng.standard_normal(3)
    direction /= np.linalg.norm(direction)
    for i in range(1, n):
        # Bias each step back towards the centroid so the chain stays compact.
        pull = -pts[i - 1] * 0.06
        direction = direction + 0.55 * rng.standard_normal(3) + pull
        direction /= np.linalg.norm(direction)
        pts[i] = pts[i - 1] + step * direction
    return pts


def _kabsch_rmsd(p: np.ndarray, q: np.ndarray) -> float:
    pc = p - p.mean(axis=0)
    qc = q - q.mean(axis=0)
    u, _, vt = np.linalg.svd(pc.T @ qc)
    d = np.sign(np.linalg.det(vt.T @ u.T))
    rot = vt.T @ np.diag([1.0, 1.0, d]) @ u.T
    aligned = pc @ rot.T
    return float(np.sqrt(np.mean(np.sum((aligned - qc) ** 2, axis=1))))


def _lddt(ref: np.ndarray, model: np.ndarray, cutoff: float = 15.0) -> float:
    """Standard lDDT over Cα pairs, four thresholds, sequence separation >= 1."""
    n = len(ref)
    dref = np.linalg.norm(ref[:, None, :] - ref[None, :, :], axis=-1)
    dmod = np.linalg.norm(model[:, None, :] - model[None, :, :], axis=-1)
    sep = np.abs(np.arange(n)[:, None] - np.arange(n)[None, :])
    mask = (dref < cutoff) & (sep >= 1)
    diff = np.abs(dref[mask] - dmod[mask])
    preserved = np.mean([(diff < t).mean() for t in (0.5, 1.0, 2.0, 4.0)])
    return float(100.0 * preserved)


def fig_lddt_vs_rmsd() -> None:
    rng = np.random.default_rng(7)
    n_half = 90
    domain_a = _compact_chain(rng, n_half)
    domain_b = _compact_chain(rng, n_half)
    # Place the second domain alongside the first, joined by a hinge.
    hinge = domain_a[-1] + np.array([6.0, 0.0, 0.0])
    domain_b = domain_b - domain_b[0] + hinge
    reference = np.vstack([domain_a, domain_b])

    angles = np.arange(0, 61, 2.5)
    rmsds, lddts = [], []
    axis = np.array([0.0, 0.0, 1.0])
    for deg in angles:
        theta = np.deg2rad(deg)
        c, s = np.cos(theta), np.sin(theta)
        rot = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        moved = (domain_b - hinge) @ rot.T + hinge
        model = np.vstack([domain_a, moved])
        rmsds.append(_kabsch_rmsd(model, reference))
        lddts.append(_lddt(reference, model))

    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11.6, 4.3))

    ax.plot(angles, rmsds, color=RED, lw=2.2, label="global RMSD after superposition")
    ax.set_xlabel("hinge rotation of the second domain (degrees)")
    ax.set_ylabel("RMSD (Å)", color=RED)
    ax.tick_params(axis="y", colors=RED)
    ax2 = ax.twinx()
    ax2.plot(angles, lddts, color=GREEN, lw=2.2, label="lDDT")
    ax2.set_ylabel("lDDT", color=GREEN)
    ax2.tick_params(axis="y", colors=GREEN)
    ax2.set_ylim(0, 100)
    ax2.grid(False)
    ax.set_title("One hinge, two verdicts", fontsize=12)
    lines = ax.get_lines() + ax2.get_lines()
    ax.legend(lines, [ln.get_label() for ln in lines], frameon=False, fontsize=9.5, loc="center right")

    bx.plot(rmsds, lddts, color=VIOLET, lw=2.0)
    bx.scatter(rmsds, lddts, c=angles, cmap="viridis", s=22, zorder=3)
    for deg, r, l in zip(angles, rmsds, lddts):
        if deg in (20, 40, 60):
            bx.annotate(f"{deg:.0f}°", xy=(r, l), xytext=(2, -16), textcoords="offset points",
                        fontsize=9.5, color=MUTED)
    bx.set_xlabel("RMSD (Å)")
    bx.set_ylabel("lDDT")
    bx.set_ylim(0, 100)
    bx.set_title("A large RMSD does not imply a wrong local structure", fontsize=12)

    _finish(
        fig,
        "08-lddt-vs-rmsd.svg",
        "A simulated two-domain chain (2 × 90 residues, fixed seed) with the second domain rotated about a hinge; both domains are internally untouched.\n"
        "RMSD is computed after optimal superposition of the whole chain; lDDT uses the standard four thresholds over Cα pairs within 15 Å. Domain packing is the only thing that changed.",
    )


# --------------------------------------------------------------------------
# 7. Reading an FSC curve — modules 18 and 20
# --------------------------------------------------------------------------


def fig_fsc() -> None:
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11.6, 4.3))

    k = np.linspace(1e-3, 0.60, 1600)

    def fsc_from_bfactor(b: float, n_particles: float) -> np.ndarray:
        # Spectral SNR falls off with a B-factor envelope and rises with N.
        # SSNR is a power ratio, so the envelope carries exp(-Bk^2/2); the
        # familiar exp(-Bk^2/4) is the corresponding *amplitude* envelope, which
        # is what a Guinier plot of structure-factor amplitudes shows.
        ssnr = (n_particles / 1e5) * 40.0 * np.exp(-b * k**2 / 2.0)
        return ssnr / (1.0 + ssnr)

    for b, color, label in ((80, BLUE, "B = 80 Å²"), (150, GREEN, "B = 150 Å²"), (300, AMBER, "B = 300 Å²")):
        curve = fsc_from_bfactor(b, 1e5)
        ax.plot(k, curve, color=color, lw=1.9, label=label)
        crossing = np.argmin(np.abs(curve - 0.143))
        ax.plot([k[crossing]], [0.143], "o", color=color, ms=6)
        ax.annotate(f"{1 / k[crossing]:.1f} Å", xy=(k[crossing], 0.143), xytext=(4, 10),
                    textcoords="offset points", fontsize=9.5, color=color)
    ax.axhline(0.143, color=RED, lw=1.4, ls="--")
    ax.annotate("0.143 criterion", xy=(0.005, 0.143), xytext=(0, 8), textcoords="offset points",
                fontsize=9.5, color=RED)
    ax.set_xlabel("spatial frequency (Å$^{-1}$)")
    ax.set_ylabel("FSC between half-maps")
    ax.set_ylim(0, 1.02)
    ax.set_title("Resolution is where the curve crosses a threshold", fontsize=12)
    ax.legend(frameon=False, fontsize=9.5, loc="upper right")

    counts = np.logspace(3, 6.3, 200)
    res = []
    for n in counts:
        curve = fsc_from_bfactor(150.0, n)
        crossing = np.argmin(np.abs(curve - 0.143))
        res.append(1.0 / k[crossing])
    bx.semilogx(counts, res, color=VIOLET, lw=2.2)
    for n in (1e4, 1e5, 1e6):
        curve = fsc_from_bfactor(150.0, n)
        crossing = np.argmin(np.abs(curve - 0.143))
        bx.plot([n], [1 / k[crossing]], "o", color=RED, ms=6)
        bx.annotate(f"{1 / k[crossing]:.1f} Å", xy=(n, 1 / k[crossing]), xytext=(6, 6),
                    textcoords="offset points", fontsize=9.5, color=MUTED)
    bx.set_xlabel("particles averaged")
    bx.set_ylabel("resolution at FSC = 0.143 (Å)")
    bx.set_title("Diminishing returns: resolution improves logarithmically", fontsize=12)

    _finish(
        fig,
        "18-fsc-resolution.svg",
        "A model, not a measurement: spectral SNR is taken as 40·(N/10⁵)·exp(−Bk²/2) and FSC as SSNR/(1+SSNR), which is the standard relationship between the two.\n"
        "The 40 is an arbitrary scale chosen to put the crossings in a realistic range; the Bk²/2 is the power convention, since SSNR is a ratio of intensities and not of amplitudes.\n"
        "The shape is what matters — a global FSC number says nothing about which regions of the map carry that resolution, which is exactly the failure mode module 18 warns about.",
    )


# --------------------------------------------------------------------------
# 8. Why direct coupling analysis is data-hungry — module 05
# --------------------------------------------------------------------------


def fig_dca_parameters() -> None:
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11.6, 4.3))

    q = 21  # 20 amino acids plus gap
    L = np.arange(30, 1001)
    fields = L * q
    couplings = L * (L - 1) / 2 * q**2
    ax.loglog(L, fields, color=BLUE, lw=2.0, label=r"fields  $Lq$")
    ax.loglog(L, couplings, color=RED, lw=2.0, label=r"couplings  $\binom{L}{2}q^2$")
    for length in (100, 300):
        total = length * q + length * (length - 1) / 2 * q**2
        ax.plot([length], [total], "o", color=INK, ms=5)
        ax.annotate(f"L={length}: {total:.1e} parameters", xy=(length, total), xytext=(6, -16),
                    textcoords="offset points", fontsize=9, color=MUTED)
    ax.set_xlabel("chain length $L$")
    ax.set_ylabel("number of Potts-model parameters")
    ax.set_title("A pairwise model over 21 states is enormous", fontsize=12)
    ax.legend(frameon=False, fontsize=9.5, loc="upper left")

    lengths = np.array([50, 100, 200, 300, 500])
    depths = np.array([1e2, 1e3, 1e4, 1e5])
    for depth, color in zip(depths, (RED, AMBER, GREEN, BLUE)):
        params = lengths * q + lengths * (lengths - 1) / 2 * q**2
        bx.loglog(lengths, params / (depth * lengths), color=color, lw=1.9,
                  label=f"$N_{{eff}}$ = {depth:.0e}")
    bx.axhline(1.0, color=MUTED, lw=1.4, ls="--")
    bx.annotate("as many parameters as observations", xy=(52, 1.0), xytext=(0, 8),
                textcoords="offset points", fontsize=9.5, color=MUTED)
    bx.set_xlabel("chain length $L$")
    bx.set_ylabel("parameters per observed residue")
    bx.set_title("Regularisation is doing the work, not the data", fontsize=12)
    bx.legend(frameon=False, fontsize=9.5, loc="upper left")

    _finish(
        fig,
        "05-dca-parameters.svg",
        "The counting behind coevolution's depth requirement. A 300-residue Potts model carries about 2 × 10⁷ parameters; at N_eff = 10⁴, already deep for most families,\n"
        "that is roughly seven parameters for every residue observed — which is why every practical method leans on strong regularisation, pseudo-likelihood, or an inverse-covariance shortcut.",
    )


if __name__ == "__main__":
    fig_ctf()
    fig_ddpm_schedule()
    fig_tm_score()
    fig_boltzmann()
    fig_evoformer_cost()
    fig_lddt_vs_rmsd()
    fig_fsc()
    fig_dca_parameters()
