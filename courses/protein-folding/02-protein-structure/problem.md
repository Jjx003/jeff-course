A protein's shape gets described at four nested levels, and the vocabulary is so
embedded in the field that every structure-prediction paper assumes you have it.
Worth twenty minutes now to stop it being friction for the next twenty modules.

> **Before you start:** this builds on *Amino acids: the alphabet of life* —
> residues, side chains, hydrogen bonds and salt bridges. The maths is 3-D
> coordinates $(x, y, z)$ and the ordinary straight-line distance between two
> points, which is taught below with numbers before it appears as a formula.

```mermaid
flowchart LR
    primary["Primary<br/>amino-acid sequence"] --> secondary["Secondary<br/>local helices and sheets"]
    secondary --> tertiary["Tertiary<br/>full 3D fold of one chain"]
    tertiary --> quaternary["Quaternary<br/>assembly of multiple chains"]
```

## Primary: the sequence, and nothing else

The **primary structure** is the amino-acid sequence, written N-terminus to
C-terminus — from the end with the free amino group to the end with the free
carboxyl.

```text
N-terminus ── M G L S D G E W Q L V L N V W G K V E A D I ──→ C-terminus
```

This is all AlphaFold2 and ESMFold get as input. Everything below — the helices,
the fold, the assembly — is supposed to follow from it under the right physical
conditions. That supposition is the protein folding problem, and module 4 gives it
the fifty years of history it deserves.

## Secondary: two shapes and a shrug

The **secondary structure** is the local pattern the backbone falls into. Two
patterns dominate and a third category mops up the rest.

Each backbone unit carries a **carbonyl** (`C=O`, the oxygen can accept a
hydrogen bond) and an **amide** `N–H` (the hydrogen can donate one). Number the
residues $1, 2, 3, \dots$ from the N-terminus and call any one of them $i$; then
$i+4$ is the residue four places further along.

The **α-helix** is a right-handed spring, about 3.6 residues per turn, held
together by a hydrogen bond from the carbonyl oxygen of residue $i$ to the amide
hydrogen of residue $i+4$ — residue 1's `C=O` to residue 5's `N–H`, 2 to 6, and
so on. Sequences rich in `A`, `L`, `M`, `Q` and `E` tend to
form them.

The **β-sheet** is several stretched-out strands lying side by side, hydrogen
bonding across to their neighbours, pleated like a folded fan. Strands can run the
same direction (parallel) or opposite directions (antiparallel). `V`, `I`, `T`,
`F` and `Y` favour them.

Everything else — **loops, turns and coil** — is where the chain changes direction.
Glycine and proline dominate here, for the reasons module 1 gave. A typical protein
is roughly 30 % helix, 20 % sheet, 50 % loop.

![An alpha helix picked out in colour within the folded chain of protein 1EFN, the rest of the chain drawn in grey](https://upload.wikimedia.org/wikipedia/commons/a/ad/Folding_proteine_1EFN_focussing_on_alpha_helix.png)

*Image from Wikimedia Commons, Juergen Bode, CC BY-SA 3.0.*

![Diagram of an antiparallel beta sheet, two extended strands running in opposite directions with hydrogen bonds drawn as dashed lines between backbone amides and carbonyls](https://upload.wikimedia.org/wikipedia/commons/b/b7/Beta_sheet_bonding_antiparallel-color.svg)

*Image from Wikimedia Commons, Fvasconcellos, public domain.*

### Why there are only two shapes

Here is the thing that makes secondary structure feel less arbitrary. A single
bond can often spin like an axle; the angle of that spin, measured by looking
down the bond, is a **torsion** (or dihedral) angle. Each residue
has exactly two free rotations in its backbone — **φ** about the `N–Cα` bond and
**ψ** about the `Cα–C` bond. (The third, **ω** about the peptide bond, is locked
flat at 180°.) So the entire backbone of an $L$-residue protein is described by
$2L$ numbers.

Now plot every possible $(\varphi, \psi)$ and ask which ones a real chain can
physically adopt without atoms overlapping — a **steric clash**, since every atom
takes up space. Almost none of them:

![Two panels. Left, a Ramachandran map computed from hard-sphere sterics on a one-degree grid, showing a large allowed region in the upper left for beta sheets and another in the lower left for alpha helices, a thin sliver near phi plus sixty degrees, and a much larger pale region inside a dashed line that only glycine can reach. The canonical left-handed helix point at phi plus fifty-seven, psi plus forty-seven is marked just outside the alanine sliver but inside the glycine region. Right, a helical wheel showing eighteen residues placed at one hundred degrees apart, with positions one, four, five, eight, twelve and fifteen highlighted on one face.](/courses/protein-folding/02-ramachandran.svg)

That map is not copied from a textbook — it is computed here by building a
dipeptide at every $(\varphi, \psi)$ and rejecting the ones where two atoms
overlap. The result is the famous Ramachandran plot, and the two big islands *are*
the β-sheet and α-helix regions. The pink point is the left-handed helix
($\varphi \approx +57°$, $\psi \approx +47°$): in this hard-sphere model a
residue with a Cβ clashes there by under a tenth of an ångström even at the most
forgiving contact distances, while glycine, with no Cβ, reaches it freely. Real
side chains can pay that small strain, but rarely do: the left-handed residues
you find in real structures are mostly glycine, with asparagine and aspartate
next.

**Key idea:** Secondary structure has only two common shapes because sterics allow
only two big islands. The α-helix and the β-sheet are not a design choice made by
evolution; they are most of what a chain of L-amino acids can physically be.

The right-hand panel is the other consequence of the helix geometry. At 100° of
twist per residue, positions $i$, $i+3$, $i+4$ and $i+7$ all land on roughly the
same side of the helix — which is why an **amphipathic helix**, greasy on one face
and polar on the other, shows a 3-to-4 residue periodicity in its sequence. You can
often spot one by eye.

## Tertiary: the fold of one chain

The **tertiary structure** is the complete three-dimensional arrangement of one
polypeptide chain: the helices and sheets, how they pack against each other, where
every side-chain atom ends up, and the disulfide bridges and salt bridges pinning
it all together.

When someone says "the structure of myoglobin" this is what they mean — a globular
bundle of eight α-helices wrapped around a heme group, greasy side chains pointing
in, polar ones pointing out, exactly as module 1's hydrophobicity rule predicts.

![Ribbon view of a single myoglobin chain, eight alpha helices packed around a central heme group](/courses/protein-folding/myoglobin-1mbn.png)

*Structure image from PDBe/RCSB PDB, PDB ID `1MBN`.*

## Quaternary: chains that need each other

Plenty of proteins only work as **assemblies**. How the chains sit relative to each
other is the **quaternary structure**.

The canonical example is **haemoglobin**, the oxygen carrier in your blood: four
separate chains, two α and two β — Greek letters here meaning two different
subunits, nothing to do with secondary structure — packed into one unit. Each chain
on its own looks a great deal like myoglobin. Only the assembled tetramer has the
cooperative oxygen binding that makes haemoglobin useful, where binding one oxygen
makes the next one easier.

![Ribbon view of the haemoglobin tetramer, four related chains each with a heme group, packed into a single assembly](/courses/protein-folding/hemoglobin-4hhb.png)

*Structure image from PDBe/RCSB PDB, PDB ID `4HHB`.*

AlphaFold2's original release predicted single chains. AlphaFold-Multimer and then
AlphaFold3 added assemblies, which is dramatically harder: the model now has to
work out how the chains find each other, not just how each one folds.

## How a structure sits on disk

The classic file format is **PDB**. One line per atom, coordinates in ångströms
($1\ \text{Å} = 10^{-10}\,\text{m}$), and — crucially — **fixed column positions**,
not whitespace separation:

```text
ATOM      1  N   MET A   1      24.277   8.374  -9.854  1.00 38.41           N
ATOM      2  CA  MET A   1      24.404   9.859  -9.939  1.00 37.59           C
ATOM      3  C   MET A   1      25.814  10.249 -10.359  1.00 35.99           C
ATOM      4  O   MET A   1      26.748   9.450 -10.286  1.00 36.31           O
ATOM      5  CB  MET A   1      24.070  10.495  -8.596  1.00 41.07           C
```

Reading left to right: serial number, atom name (`N` nitrogen, `CA` alpha carbon,
`C` carbonyl carbon, `O` carbonyl oxygen, `CB` beta carbon), residue name, chain
id, residue number, the three Cartesian coordinates, occupancy (the fraction of
molecules in which the atom sits there), B-factor (how smeared-out its position
is), and the element symbol right-justified at the end.

**Pitfall:** those columns are the format. A parser that splits on whitespace works
until it meets a coordinate like `-124.277  -9.854`, where two fields run together
with no space between them. Module 8 makes you parse this properly, by column.

For most machine learning the only view that matters is the **alpha-carbon trace**:
the `(x, y, z)` of every `CA` in order, a polyline through space. All the
side-chain detail is thrown away and most structural similarity metrics do not miss
it.

There is also **mmCIF**, which has been the authoritative PDB archive format since
2014 and is the only format large entries exist in at all. Most tools read both.

## Structure as an image: distance and contact maps

Instead of coordinates, store the pairwise distances. Start with numbers. The
first two atoms in the PDB snippet above are `N` at $(24.277, 8.374, -9.854)$ and
`CA` at $(24.404, 9.859, -9.939)$. Subtract coordinate by coordinate, square,
add, take the square root:

$$\sqrt{0.127^2 + 1.485^2 + (-0.085)^2} = \sqrt{2.229} \approx 1.49\ \text{Å}$$

That is the length of the `N–CA` covalent bond, and the recipe is the ordinary
straight-line (**Euclidean**) distance, written $\lVert \mathbf{a} - \mathbf{b} \rVert$
for points $\mathbf{a}$ and $\mathbf{b}$. In NumPy it is
`np.linalg.norm(a - b)`.

For a chain of length $L$
that is an $L \times L$ matrix whose $(i, j)$ entry is the distance between the
alpha carbons of residues $i$ and $j$:

$$D_{ij} = \lVert \mathbf{r}_i^{\text{CA}} - \mathbf{r}_j^{\text{CA}} \rVert$$

Here $\mathbf{r}_i^{\text{CA}}$ is just the $(x, y, z)$ of residue $i$'s `CA` atom.
That is the **distance map**. Threshold it — 8 Å is the usual choice — and you get
the **contact map**:

$$C_{ij} = \mathbb{1}\!\left[ D_{ij} < 8\ \text{Å} \right]$$

The $\mathbb{1}[\cdot]$ is an **indicator**: 1 if the condition is true, 0 if
not — `int(d < 8.0)` in Python. A three-residue toy with `CA` atoms at
$(0,0,0)$, $(3,4,0)$ and $(0,0,12)$:

```text
        D (Å)              C (contact < 8 Å)
      1     2     3           1  2  3
1   0.0   5.0  12.0       1   1  1  0
2   5.0   0.0  13.0       2   1  1  0
3  12.0  13.0   0.0       3   0  0  1
```

Both matrices are symmetric ($D_{ij} = D_{ji}$), and the diagonal is trivially a
"contact" with itself. Real neighbouring `CA` atoms sit about 3.8 Å apart, so
$i$ and $i+1$ are always in contact; the informative entries are pairs far apart
in the sequence, conventionally $|i - j| \ge 24$ for **long-range** contacts.

Both are just 2-D images; you can `plt.imshow` them. Helices show up as a thick
band along the diagonal, sheets as off-diagonal stripes, and contacts between parts
of the chain that are far apart in sequence — the rare, precious long-range
contacts — as isolated bright spots. Those spots are what pin down the global fold.

> **Pitfall (a common misreading of AlphaFold2):** it is tempting to say that
> AlphaFold2 predicts a distance map and then reconstructs coordinates from it.
> That describes AlphaFold **1**, at CASP13. AlphaFold2's structure module outputs
> per-residue backbone frames and atom coordinates *directly* from its single and
> pair representations (internal per-residue and per-pair feature arrays); the
> **distogram** — a predicted histogram of distances for each residue pair —
> survives only as an auxiliary training loss.
> The pair representation certainly encodes pairwise geometry — that is why
> distance maps are the right mental picture — but it is not the route to the
> coordinates. Modules 16 and 17 take the real path apart.

![Ribbon view of crambin, a very small plant protein with two short helices and a beta hairpin](/courses/protein-folding/crambin-1crn.png)

*Crambin is tiny, which makes it the right mental model for alpha-carbon traces and
contact maps. Structure image from PDBe/RCSB PDB, PDB ID `1CRN`.*

## Why the hierarchy maps onto the tooling

| Level | What you predict | Typical tool |
|---|---|---|
| Primary | given as input | — |
| Secondary | helix / sheet / coil per residue | a small head on a PLM |
| Tertiary | full 3-D fold of one chain | AlphaFold2, ESMFold |
| Quaternary | how the chains assemble | AlphaFold-Multimer, AlphaFold3, Boltz |

A protein language model like ESM-2 is trained on primary structure alone and ends
up encoding signal about every level above it. That is the whole reason ESMFold can
predict a tertiary structure from one sequence with no alignment — the story
modules 11 through 18 tell.

## Recap

- Four levels: **primary** (sequence), **secondary** (helix / sheet / coil),
  **tertiary** (one chain's full fold), **quaternary** (multi-chain assembly).
- Only two secondary-structure shapes are common because **sterics allow only two
  large regions** of the $(\varphi, \psi)$ plane.
- PDB files are **fixed-column**; the alpha-carbon trace is enough for most ML.
- The **distance map** is structure as an image — but AlphaFold2 outputs
  coordinates directly, with the distogram only as an auxiliary loss.

Next: why a chain folds at all, and why it does not take longer than the age of the
universe.
