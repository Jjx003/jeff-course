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

**Key idea:** because of this resonance, the $C-N$ peptide bond has partial
double-bond character. It is shorter (about 1.33 Å against 1.46 Å for the
neighbouring $N-C_\alpha$ single bond) and hard to rotate around, so the six
atoms $C_\alpha$, C, O, N, H and the next $C_\alpha$ lie in one plane.

This planarity means the backbone is built from relatively rigid peptide
planes connected by two main rotating bonds per residue.

## Phi and psi

**Definition (torsion angle):** for four bonded atoms A–B–C–D, the angle
between the plane containing A, B, C and the plane containing B, C, D, seen
down the B–C bond. It measures rotation about that central bond.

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
  sliver near $\phi = +60°$ is the left-handed helix.
- **Glycine's map is different and symmetric.** Removing the side chain opens up
  roughly 44%/65% of the map, including the whole positive-φ half. The symmetry
  is a free correctness check on the calculation: glycine has no side chain, so
  it is achiral at the α-carbon, so its map must be symmetric about the origin —
  and it is.

**Key idea:** secondary structure sits where sterics permit it. Protein
backbones are flexible enough to fold and constrained enough to make recurring
local shapes, and the constraint is mostly just atoms not being allowed to
occupy the same place.

## Proline and glycine

Two residues deserve special attention:

- **Proline** has a side chain that loops back to the backbone nitrogen. This
  restricts $\phi$ and removes the normal backbone amide hydrogen. Proline can
  kink helices and often appears in turns.
- **Glycine** has only hydrogen as its side chain. It is small, achiral at the
  alpha carbon, and unusually flexible. Glycine often appears where the
  backbone needs to adopt tight or otherwise strained angles.

These are not "good" or "bad" residues. They are geometry tools.

### Glycine, proline, and the reason sailors got scurvy

The most abundant protein in your body is collagen — roughly a third of your
total protein — and it is built almost entirely out of the two residues above.

Collagen's sequence is a repeat: **Gly-X-Y**, over and over, where Y is very
often proline. Three chains wind around each other into a tight triple helix,
and the geometry only works because:

- **Every third residue is glycine.** The three strands pack so closely that the
  position facing the axis has room for a hydrogen and nothing else. Any other
  side chain does not fit. This is not a preference; it is a measurement.
- **Proline rigidifies the strands.** Its locked φ is what gives each chain the
  extended left-handed twist the superhelix needs.

Then comes the part that killed sailors. Many of collagen's prolines are
enzymatically converted to **4-hydroxyproline** after the chain is made, and the
extra hydroxyl stabilises the triple helix substantially — collagen without it
unravels near body temperature. The enzyme that installs it, prolyl
4-hydroxylase, needs **vitamin C** to keep its active-site iron in the right
oxidation state.

No vitamin C, no hydroxyproline. No hydroxyproline, no stable collagen. And
collagen is what holds skin, blood vessels, gums, and old wound scars together —
so scurvy presents as bleeding gums, teeth falling out, vessels leaking, and,
famously, old healed wounds reopening. Every symptom is one missing hydroxyl on
one residue, multiplied across a third of the body's protein.

> **A mutation that proves the glycine rule.** Osteogenesis imperfecta, brittle
> bone disease, comes in two broad genetic kinds. The mildest, commonest form
> usually comes from a type I collagen gene that makes too little protein. The
> severe and lethal forms are most often something subtler: a single glycine in
> the triple helix replaced by something larger — one residue, in a position
> where only hydrogen fits. Severity depends on which chain is hit, how bulky
> the replacement is and where along the helix it sits. A normal-looking amount
> of collagen with one wrong residue does more damage than half as much
> correct collagen, which is a clear demonstration that "glycine is small" is
> a load-bearing structural fact.

Two numbers make the point concrete. Proline's $\phi$ is confined to roughly
$-63 \pm 15°$ by its ring, against a range of well over a hundred degrees for
everything else. And the *cis* peptide bond, under 0.1% for ordinary residues, is
about **5%** before proline — because proline's ring makes the two forms nearly
equal in energy. Cis-proline isomerisation is slow, seconds rather than
microseconds, and it is a known rate-limiting step in the folding of proteins
that contain one.

## Constrained enough to crystallise

![Protein crystals photographed under polarised light, appearing as sharp coloured geometric blocks](/courses/biochem-warmup/protein-crystals.jpg)

Those angular, brightly coloured blocks are protein. A crystal a fifth of a
millimetre across contains something like 10¹³–10¹⁴ copies of a single
molecule, stacked in a repeating lattice, and they
were grown by letting a drop of concentrated protein solution slowly lose water
until the protein came out of solution in an ordered form rather than as an
amorphous mess.

That this is possible at all is the point. You cannot crystallise a floppy
object. A crystal requires that every copy adopt the *same* conformation, to
within a fraction of an ångström, and hold it while its neighbours pack against
it. The constraints in this module — a planar peptide unit, two angles per
residue, most of the map forbidden — are what make a protein rigid enough to
qualify.

They are also the reason crystallography works as a method. Some 80% of the
structures in the Protein Data Bank were solved this way: shine X-rays at one of
these, measure the diffraction, and reconstruct the electron density that
produced it. Every number in this module — 1.33 Å for the amide C–N, 180° for
ω — was measured from crystals like these before anyone could compute them.

> **Growing them is still guesswork.** Crystallisation conditions cannot be
> predicted from sequence. The standard method is to set up hundreds or
> thousands of drops with different salts, pH values, precipitants and
> temperatures, and wait to see which ones produce anything. Membrane proteins
> may resist for years. This is exactly the bottleneck cryo-EM removed, and a
> large part of why the field changed shape around 2013.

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
