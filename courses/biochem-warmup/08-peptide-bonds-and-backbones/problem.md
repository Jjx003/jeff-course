## The backbone is a constrained chain

A protein is often introduced as "a chain of amino acids." That is true, but
it can be misleading. The chain is not freely jointed. The peptide bond has
partial double-bond character, and the allowed rotations around the backbone
are strongly constrained by steric clashes.

Those constraints are what make helices, sheets, turns, and loops possible.

## Forming a peptide bond

A peptide bond links the carboxyl group of one amino acid to the amino group
of the next. In simplified organic chemistry terms, it is an amide formed by
condensation:

![Peptide bond formation by condensation](/courses/biochem-warmup/peptide-bond-formation.svg)

$$
\text{amino acid}_1 + \text{amino acid}_2 \rightarrow
\text{dipeptide} + H_2O
$$

The reverse reaction is **hydrolysis**, where water breaks the amide bond.
In cells, ribosomes form peptide bonds during translation, and proteases
catalyze hydrolysis when proteins are degraded or processed.

Protein sequences are written from the **N-terminus** to the **C-terminus**:

```text
N-terminus -- residue 1 -- residue 2 -- residue 3 -- C-terminus
```

## Amide resonance and planarity

The peptide bond is an amide. The nitrogen lone pair can overlap with the
carbonyl pi system, creating resonance:

$$
O=C-NH \leftrightarrow ^{-}O-C=N^{+}H
$$

Because of this resonance, the $C-N$ peptide bond has partial double-bond
character. It is shorter and harder to rotate around than a normal single
bond. The atoms around the peptide bond tend to lie in one plane.

This planarity means the backbone is built from relatively rigid peptide
planes connected by two main rotating bonds per residue.

## Phi and psi

The two key backbone torsion angles are:

- $\phi$ (phi): rotation around the $N-C_\alpha$ bond.
- $\psi$ (psi): rotation around the $C_\alpha-C$ bond.

```mermaid
flowchart LR
    N["N"] --- CA["C alpha"] --- C["C=O"] --- N2["N"]
    CA -. "phi: N-C alpha" .- N
    CA -. "psi: C alpha-C" .- C
```

The peptide bond torsion is usually called $\omega$ (omega). For ordinary
peptide bonds, $\omega$ is usually near $180^\circ$ (trans). The cis form near
$0^\circ$ is rare, except it is less rare before proline.

## Ramachandran: the whole map from hard spheres alone

A **Ramachandran plot** maps allowed combinations of $\phi$ and $\psi$. Most
combinations are forbidden because atoms would collide.

The remarkable thing about this — and the reason the 1963 result was so
influential — is how little you need to assume to get it. Take standard bond
lengths and angles, treat every atom as a hard sphere with a fixed radius, build
a dipeptide, and reject any $(\phi, \psi)$ where two atoms overlap. No energy
function, no electrostatics, no solvent, no quantum mechanics. Steric exclusion
and nothing else.

![Ramachandran map computed from hard-sphere sterics, for a general residue and for glycine](/courses/biochem-warmup/ramachandran-hard-sphere.svg)

That figure is that calculation, run here rather than copied. The result:

- Only about **7% of the map** survives the strict contact limits, and about
  **25%** survives the relaxed ones. Three quarters of all conceivable backbone
  conformations are simply impossible.
- The surviving regions are not arbitrary. The upper-left island is the
  β/extended region, the lower-left island is the right-handed α-helix, and a
  sliver near $\phi = +60°$ is the left-handed helix. **Secondary structure sits
  where sterics permit it**, and that fact was known before either motif had been
  observed in a real protein.
- **Glycine's map is different and symmetric.** Removing the side chain opens up
  roughly 44%/65% of the map, including the whole positive-φ half. The symmetry
  is a free correctness check on the calculation: glycine has no side chain, so
  it is achiral at the α-carbon, so its map must be symmetric about the origin —
  and it is.

The intuition to carry: protein backbones are flexible enough to fold and
constrained enough to make recurring local shapes, and the constraint is mostly
just atoms not being allowed to occupy the same place.

## Proline and glycine

Two residues deserve special attention:

- **Proline** has a side chain that loops back to the backbone nitrogen. This
  restricts $\phi$ and removes the normal backbone amide hydrogen. Proline can
  kink helices and often appears in turns.
- **Glycine** has only hydrogen as its side chain. It is small, achiral at the
  alpha carbon, and unusually flexible. Glycine often appears where the
  backbone needs to adopt tight or otherwise strained angles.

These are not "good" or "bad" residues. They are geometry tools.

Two numbers make the point concrete. Proline's $\phi$ is confined to roughly
$-63 \pm 15°$ by its ring, against a range of well over a hundred degrees for
everything else. And the *cis* peptide bond, under 0.1% for ordinary residues, is
about **5%** before proline — because proline's ring makes the two forms nearly
equal in energy. Cis-proline isomerisation is slow, seconds rather than
microseconds, and it is a known rate-limiting step in the folding of proteins
that contain one.

## Why this matters downstream

Peptide planarity is not a piece of trivia; it is the reason protein structure
is a tractable computational problem at all.

A chain of $n$ residues has roughly $3n$ backbone rotatable bonds if you count
naively. Planarity removes a third of them. What remains is $2n$ angles, and the
Ramachandran map says most of even that is forbidden. The search space is still
astronomically large — that is Levinthal's paradox — but it is astronomically
large in a highly structured way, and every structural method exploits the
structure:

- **Internal-coordinate representations** parameterise a backbone by $\phi$ and
  $\psi$ with $\omega$ fixed at 180°, so a conformation is $2n$ numbers rather
  than $3n$ Cartesian triples.
- **Frame-based representations** place a rigid unit per residue and predict a
  rotation and translation for each, which is the same idea in different
  coordinates.
- **Structure validation** checks how many residues fall in disallowed
  Ramachandran regions. A handful of outliers in a large structure is normal and
  often functionally meaningful; a high rate means the model is wrong.

The through-line is that everything downstream inherits its coordinate system
from one resonance effect in one bond.

## Recap

- Peptide bonds form by condensation and break by hydrolysis.
- Amide resonance gives peptide bonds partial double-bond character.
- Peptide bond planarity leaves $\phi$ and $\psi$ as the main backbone
  rotations.
- Ramachandran plots summarize which angle pairs avoid steric clashes, and hard
  spheres alone forbid about three quarters of the map.
- Proline restricts the backbone and removes its amide hydrogen; glycine loosens
  it and opens the positive-φ half of the map.

Next, the two backbone geometries that turn these allowed angles into the
recurring shapes every protein is built from.
