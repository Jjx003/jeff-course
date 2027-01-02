Everything so far has been letters. This module is the first time the course
touches actual coordinates — and the last time for a while, because the next
seven modules are about models that only see text. Worth doing carefully: the
contact map you build here is the object AlphaFold2's pair representation is a
learned, high-resolution version of.

## What to build

Parse a small embedded PDB structure with Biopython, extract every
**alpha-carbon coordinate** from chain A, and compute:

1. The number of CA atoms parsed (and the first three residues' names
   and sequence numbers as a sanity check).
2. The shape of the pairwise Euclidean distance matrix in Ångströms.
3. The **minimum non-zero** entry of that matrix (the closest CA-CA
   distance — should be ~3.8 Å for any sensible chain).
4. The **maximum** entry (the longest CA-CA distance — a rough proxy
   for the protein's size).
5. The number of **contacts**: residue pairs $(i, j)$ with $D_{ij} < 8\ \text{Å}$
   and $|i - j| \ge 2$. Excluding $|i - j| < 2$ removes trivial neighbours
   along the backbone — the contacts that survive are the structural
   ones.

## Input

The starter file embeds a small 10-residue **toy** structure as a PDB
string. Each residue is an alanine, and the alpha carbons are arranged
as a flat hairpin in the $xy$ plane:

```text
   y=3.8  R10  R9   R8   R7   R6
                                 |
   y=0.0  R1   R2   R3   R4   R5
          x=0  3.8  7.6  11.4 15.2
```

The chain runs $\text{R1} \to \text{R2} \to \dots \to \text{R5}$ along
the bottom row, then bends up at $\text{R6}$ and runs back
$\text{R6} \to \text{R10}$ along the top row. The two rows are stacked
3.8 Å apart in $y$ — close enough for many cross-row CA pairs to count
as contacts. This is structurally what a tiny **beta-hairpin** looks like
(without the hydrogen bonds that make a real one).

![Crambin structure, PDB ID 1CRN](/courses/protein-folding/crambin-1crn.png)

*Real PDB files are much richer than the toy string in this exercise. Crambin
is a compact 46-residue protein often used for structure-parsing examples.
Structure image from PDBe/RCSB PDB, PDB ID `1CRN`.*

Each CA's position is three numbers $(x, y, z)$ in Ångströms, read from fixed
character columns of its `ATOM` line (the theory tab shows the layout). Stacked
for 10 residues they form an array `coords` of shape `(10, 3)`: one row per
residue, columns `x`, `y`, `z`. Distances come from that array; if the
broadcasting step is unfamiliar, the theory tab works one distance by hand
first.

Use `Bio.PDB.PDBParser`:

```python
from io import StringIO
from Bio.PDB import PDBParser
parser = PDBParser(QUIET=True)
structure = parser.get_structure("toy", StringIO(PDB_STRING))
```

A `Structure` contains a list of `Model`s, each contains a list of
`Chain`s, each contains a list of `Residue`s, each contains a list of
`Atom`s. To grab CA atoms from chain A:

```python
chain = structure[0]["A"]
ca_atoms = [res["CA"] for res in chain
            if "CA" in res and res.id[0] == " "]
coords = np.array([atom.coord for atom in ca_atoms])
```

**Pitfall:** the `res.id[0] == " "` check filters out HETATM records — waters,
ligands, ions, modified residues. The toy file has none, but a real structure is
full of them, and forgetting the check is how you end up with a "protein" whose
chain wanders off into a cluster of water molecules. Pick the habit up now.

## Required output (exact)

```text
Parsed 10 alpha-carbons from chain A
First residues: ALA1, ALA2, ALA3
Distance matrix shape: (10, 10)
Min non-zero distance: 3.800 A
Max distance: 15.668 A
Number of contacts (d < 8.0 A, |i-j| >= 2): 18
```

Note the format of the residue summary: `<RESNAME><resnum>` with no
space.

## Why contacts matter

**Key idea:** the **contact map** $C_{ij} = \mathbb{1}[D_{ij} < 8\ \text{Å}]$ is
the most important intermediate representation in modern structure prediction.
AlphaFold2's pair representation is a richer, distance-binned version of one.
ESM-2's attention maps encode one implicitly. Predicting "is residue 47 near
residue 142?" for every pair turns out to be *almost* the same problem as
predicting the fold — which is why co-evolution methods worked at all, and why
the field spent a decade on contact prediction before anyone predicted
coordinates directly.

Two things to carry forward:

- A protein with many **long-range** contacts is compact. The long-range ones are
  also by far the hardest to predict, and the ones that pin down the topology.
- Residue pairs that co-evolve in an MSA (module 7) are overwhelmingly more
  likely to be in contact. That is the entire bridge from module 7 to module 17.

> **Try it:** the toy structure is a flat hairpin with two rows of five residues,
> 3.8 Å apart along the chain and 3.8 Å between rows. Before running the script,
> work out how many contacts you expect at $d < 8$ Å with $|i-j| \ge 2$.
>
> **Answer:** 18. Along each row, every residue reaches its $i\pm2$ neighbour at
> 7.6 Å — that is 3 pairs on the bottom row and 3 on the top. The cross-row
> stacks (1,10), (2,9), (3,8) and (4,7) sit at exactly 3.8 Å; (5,6) is also
> 3.8 Å apart but is excluded because $|i-j| = 1$. Each bottom residue also
> reaches the top residue one column over, at $\sqrt{3.8^2 + 3.8^2} \approx
> 5.37$ Å — 8 diagonal pairs. Two columns over is $\approx 8.50$ Å, just out.
> $3 + 3 + 4 + 8 = 18$ — and the cross-row pairs are precisely the contacts
> that tell you this is a hairpin rather than a straight chain.
