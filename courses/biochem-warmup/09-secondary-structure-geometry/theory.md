## The hydrogen-bond budget, in numbers

Take a 100-residue protein. It has roughly 100 backbone N–H groups and 100
backbone C=O groups. Unfolded in water, essentially all of them are hydrogen
bonded to solvent. Folded, most are buried.

If burying an unsatisfied donor costs on the order of 5–20 kJ/mol and the whole
fold is worth 30 kJ/mol, then the protein can afford almost none of them. A
well-folded structure typically leaves fewer than 10% of buried polar backbone
atoms without a partner, and those that remain usually sit at functional sites
where the cost is bought back by binding something.

**Key idea:** this is the quantitative reason secondary structure is not
optional. It is not that helices and sheets are elegant; it is that a compact
chain with no regular secondary structure would carry a desolvation debt it
cannot pay.

## Why 3.6 and not 4

An $i \to i+3$ hydrogen bond gives the $3_{10}$ helix: three residues per turn,
ten atoms in the ring closed by the hydrogen bond. It exists, usually as one or
two turns at the end of an α-helix, but it is strained — the hydrogen bond is
bent and the backbone is tighter than it prefers.

An $i \to i+5$ pattern gives the π-helix, which is wider, leaves a hole down the
axis, and is rarer still.

The $i \to i+4$ α-helix wins because at 3.6 residues per turn the donor and
acceptor line up nearly straight while φ and ψ stay near the middle of the
allowed α region. It is the compromise that costs least on both axes at once.

## Amphipathicity as a sequence signal

Because the helix advances 100° per residue, residues $i$ and $i+3$ are 300°
apart, and residues $i$ and $i+4$ are 400° = 40° apart. Both land near the same
face. A helix with hydrophobic residues spaced 3, 4, 3, 4 therefore has a
continuous nonpolar stripe running along it.

The standard way to see this is the **helical wheel**: plot residue $n$ at angle
$100n$ degrees and look for a nonpolar arc. Quantitatively, the hydrophobic
moment

$$
\mu_H = \left\| \sum_n H_n \, \big(\cos 100n^\circ,\ \sin 100n^\circ\big) \right\|
$$

where $H_n$ is the hydrophobicity of residue $n$ on some scale (Kyte–Doolittle,
say) and the double bars take the length of the summed 2D vector. Each residue
contributes an arrow pointing at its position on the wheel, scaled by how
hydrophobic it is, so $\mu_H$ is large when the nonpolar residues cluster on one
face and near zero when they are spread evenly. High $\mu_H$ with high mean hydrophobicity suggests a
membrane-spanning helix; high $\mu_H$ with moderate mean hydrophobicity suggests
a surface helix packing against the rest of the protein.

This is a rare case where a genuine three-dimensional property is legible
directly in the one-dimensional sequence, which is why it was one of the first
things sequence-based methods learned to exploit.

## Assignment is a convention, not a fact

**Pitfall:** "this residue is in a helix" sounds like an observation. It is a
decision made by an algorithm.

DSSP, the standard, assigns secondary structure from backbone hydrogen bonds
using an electrostatic energy criterion rather than a distance cutoff, then
applies rules about how many consecutive bonds constitute an element. STRIDE
adds φ/ψ terms. Different programs disagree at the ends of elements routinely,
and the disagreements are largest exactly where you would expect: the first and
last turn of a helix, and the frayed edges of a sheet.

The classification in this module's figure uses a plain 3.35 Å N···O cutoff,
which is cruder than DSSP and will differ from it at the margins. That is fine
for showing the clusters exist. It would not be fine for reporting a percentage
in a paper.

Two practical consequences:

- Secondary-structure content quoted to the nearest percent is over-precise
  unless the method is named.
- Any model trained on DSSP labels has learned DSSP's conventions along with the
  physics, including its edge cases.

## The helix dipole, quantified

Each peptide unit has a dipole moment of about 3.5 debye (the debye, D, is the
usual unit of molecular dipole moment), lying roughly along the helix axis with
its positive end (N–H) toward the N-terminus and its negative end (C=O) toward
the C-terminus. In a helix these align, and the sum behaves approximately like
a charge of $+\frac{1}{2}e$ at the N-terminus and $-\frac{1}{2}e$ at the
C-terminus, where $e$ is the charge of one proton.

That is a small charge but it sits at a specific place, and it explains a
recurring structural observation: phosphate-binding sites, and anion-binding
sites generally, sit at helix N-termini far more often than chance would
predict. The Rossmann fold's nucleotide site is the classic example.
