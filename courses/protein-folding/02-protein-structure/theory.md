## φ, ψ and ω, precisely

Three bonds per residue can in principle rotate:

- **φ (phi)** — about the `N–Cα` bond.
- **ψ (psi)** — about the `Cα–C` bond.
- **ω (omega)** — about the `C–N` peptide bond.

**Definition (why ω does not count):** the peptide `C–N` bond has partial
double-bond character from resonance with the carbonyl, so the six atoms
`Cα–C(=O)–N(–H)–Cα` are coplanar and ω is locked at 180° (*trans*). The cis form,
ω ≈ 0°, costs a few kcal/mol and is essentially only seen before proline, where
it appears in roughly 5 % of `X`–Pro bonds. Two free angles per residue, then, not
three.

That planarity is doing more work than it looks. It removes a third of the
backbone's degrees of freedom, it is what makes the Ramachandran map in problem.md
two-dimensional and therefore drawable, and it is the reason a protein backbone can
be reconstructed exactly from a list of torsions — the trick the next few modules
lean on.

## How many distinct folds are there?

Strikingly few. CATH, which classifies every known tertiary structure, currently
lists on the order of **1,400 topologies** — against hundreds of thousands of
distinct proteins in the PDB and hundreds of millions of known sequences.

**Key idea:** the structural vocabulary is small and the sequence vocabulary is
enormous. Many unrelated sequences land on the same fold, which is precisely the
redundancy a learned model can exploit — and a large part of why machine learning
works as well as it does here.

## Domains: the unit that actually folds

Most proteins longer than ~150 residues fold into several **domains** —
semi-independent units that fold on their own and usually correspond to one
function. A signalling protein might carry one domain that binds DNA, another that
binds a small molecule, and a third that anchors it to the membrane, each drawn
from the same small library of topologies.

This matters for machine learning in three ways:

- Most benchmarks — CASP targets, the original AlphaFold2 evaluation — are
  implicitly single-domain.
- Multi-domain proteins have flexible linkers, so the full structure genuinely has
  parts that move relative to each other. A single predicted structure is a
  snapshot of something that is not static, and inter-domain orientation is the
  thing prediction gets wrong most often. Module 19's metrics are built around
  exactly this failure mode.
- Lead optimisation almost always targets one domain: the one doing the job.

## Where structures come from

![Protein crystals grown in microgravity, angular translucent blocks against a dark background](https://upload.wikimedia.org/wikipedia/commons/a/ad/Protein_crystals_grown_in_space.jpg)

*Crystals grown for X-ray crystallography. Image from Wikimedia Commons / NASA
Marshall Space Flight Center, public domain.*

Three experimental methods produced essentially every structure in the PDB before
AlphaFold2, and every one of them is a compromise:

| Method | Strength | Limitation |
|---|---|---|
| X-ray crystallography | High resolution, ≤ 2 Å | Needs a well-ordered crystal, which many proteins refuse to form |
| Cryo-electron microscopy | Huge, membrane-bound and dynamic complexes | Resolution typically 3–4 Å |
| NMR spectroscopy | Dynamics, in solution, no crystal | Small proteins only, ≲ 25 kDa |

![A noisy cryo-EM micrograph of cell lysate, grey speckle with faint particle outlines scattered across it](https://upload.wikimedia.org/wikipedia/commons/c/c0/Cryo-EM_image_of_C._thermophilum_lysate.jpg)

*What cryo-EM starts from, before reconstruction. Image from Wikimedia Commons,
Pkastrit, CC BY-SA 4.0.*

A structure's resolution, in ångströms and *lower is better*, is the first thing to
check. A 1.5 Å crystal structure places atoms with confidence; a 4 Å cryo-EM map
gives you a backbone trace and approximate side chains.

**Pitfall:** "solved structure" does not mean "ground truth". A crystal structure
is a model fitted to a diffraction pattern, in a crystal lattice, often at 100 K,
frequently with a bound cryoprotectant and sometimes with a mutation introduced to
make it crystallise. Predictions are graded against these, so the ceiling on
"accuracy" is the agreement between two independent experimental determinations of
the same protein — not perfection.

The **pLDDT** score in module 19 is best read as an attempt to mimic per-residue
crystallographic confidence.

## Disorder: the part that has no structure

Not every stretch of every protein folds. **Intrinsically disordered regions**
stay floppy and sample many conformations. Roughly a third of human proteins carry
a substantial disordered region, and some proteins are disordered end to end.

For machine learning this is awkward in an instructive way:

- AlphaFold2 gives these regions very low pLDDT, which is its honest way of saying
  "no single structure exists here". Reading low pLDDT as "the model failed" is a
  mistake; often it is the model being right.
- Sequence-based PLMs still produce embeddings for disordered regions, and those
  embeddings often capture function — binding partners, phosphorylation sites —
  with no fold to hang it on.
- Designing disordered proteins is an active field and almost entirely outside
  this course.
