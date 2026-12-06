## What this course was for

The Machine Learning for Structural Biology track reads primary literature. Its
papers do not pause to define a dissociation constant, explain why a peptide
bond is planar, or say what a glycan is. They assume it, the way a numerical
analysis paper assumes calculus.

**Key idea:** this course is that assumption, made explicit.

It is deliberately not a preview of that track: nothing here covers Evoformer architecture, diffusion schedules,
contrastive training, or cryo-EM reconstruction. Those are the other course's
subject. This one supplies the physical vocabulary those subjects are written
in — and stops.

![The chemistry in this course, mapped onto where the structural biology track uses it](/courses/biochem-warmup/course-bridge-map.svg)

## The map, module by module

Read this table as a set of promissory notes coming due.

| From this course | Where it is assumed | What it is doing there |
|---|---|---|
| Peptide bond planarity, φ/ψ | The Protein Folding Problem; AlphaFold2 | Why backbone geometry is two angles per residue, and what "torsion-space" and "frames" mean |
| Ramachandran allowed regions | AlphaFold2; Ab Initio and Atomic Models | Structure validation; what a violation score is measuring |
| Secondary structure geometry | Inverse Folding; Binder Design | Designed backbones are mostly idealised helices and sheets — this is what "idealised" means |
| Levinthal's problem, folding funnels | The Protein Folding Problem | Why search fails and why the landscape argument replaced it |
| Marginal stability (20–60 kJ/mol) | Binder Design; Physics-Based Modeling | Why a design can be confidently predicted and still not fold |
| Hydrophobic effect, $\Delta C_p$ | Physics-Based Modeling | What implicit solvent models approximate, and what they get wrong |
| Salt bridges, $\varepsilon$ and screening | Physics-Based Modeling; Binder Design | Why force fields need a dielectric treatment at all |
| Boltzmann distribution | Flow Matching and Ensembles; Physics-Based Modeling | The exact target a "Boltzmann generator" is trying to sample |
| $\Delta G = -RT\ln K$ | Physics-Based Modeling; Small Molecules | Converting between predicted energies and reported constants |
| $K_D$, occupancy, residence time | Binder Design; Small Molecules | Reading affinity tables; why pose accuracy and affinity are different claims |
| Desolvation, entropy costs of binding | Small Molecules | Why docking scores correlate so weakly with measured affinity |
| Kinetics versus thermodynamics | Physics-Based Modeling; Flow Matching | Why an ensemble method that reproduces populations says nothing about rates |
| Stereochemistry and chirality | Small Molecules; Ab Initio and Atomic Models | Chirality checks in PoseBusters; why a mirrored ligand is a failure not a rounding error |
| Cysteine, disulfides, redox compartments | Inverse Folding; Binder Design | Whether a designed sequence's cysteines make sense for its intended compartment |
| Nucleic acid backbone, base pairing | AlphaFold3 and Cofolding; Genome Language Models | What the model is being asked to place; what a nucleotide token represents |
| RNA tertiary structure, non-canonical pairs | AlphaFold3 and Cofolding | Why nucleic acid accuracy trails protein accuracy so badly |
| Major groove readout | Genome Language Models | What a sequence-specific DNA-binding protein is physically reading |
| Membrane protein inversion | Cryo-EM Image Formation; Benchmarks | Why cryo-EM opened membrane structures, and why hydrophobicity-based scores mislead on them |
| Glycans and missing density | AlphaFold3; Benchmarks | Why a perfect match to a deposited structure can still be a partial model |
| Amino acid property map | Protein Language Models; Inverse Folding | What a substitution matrix has learned, and what "conservative mutation" means physically |

## Six habits worth carrying across

Beyond the facts, this course was trying to install a few reflexes. They matter
more than any single number.

**Convert affinity into energy on sight.** 5.9 kJ/mol per order of magnitude at
310 K. When a design paper reports a binder improved from 300 nM to 3 nM, that
is 12 kJ/mol — roughly one buried salt bridge. Sometimes that is obviously
plausible; sometimes converting it makes an implausible claim visible
immediately.

**Ask what was there before.** Binding displaces water; folding buries groups
that were solvated; a mutation replaces a residue that was doing something. Every
energetic claim in structural biology is a difference, and the trap is always to
count only one side of it.

**Separate "which state is lowest" from "which state will be occupied."**
Thermodynamics and kinetics answer different questions. A method that samples a
Boltzmann distribution tells you nothing about rates. A method that finds a
global minimum tells you nothing about whether the molecule can get there.

**Check the compartment.** Disulfides need an oxidising environment; membrane
proteins have inverted surfaces; RNA needs Mg²⁺. Predictions are made in a
vacuum and molecules are not.

**Notice what is missing from the file.** Glycans, ions, waters, lipids,
disordered loops, and modified residues are frequently absent from deposited
coordinates. A model evaluated against the file is evaluated against a partial
molecule — and a parser that reads only ATOM records may drop even more.

**Distrust round numbers you did not verify.** Every figure in this course was
computed rather than redrawn, and doing it that way caught real errors: a
dihedral sign convention that mirrored a Ramachandran plot, a base-pair search
that found half the pairs in a duplex and so reported twice the true helical
rise. The check that caught the second one was noticing that 6.76 Å is exactly
twice 3.38. Arithmetic that comes out too clean is worth a second look, and
arithmetic that disagrees with a textbook by exactly a factor of two is almost
never the textbook's fault.

## What this course does not cover, on purpose

An honest list, so nothing here is mistaken for a complete preparation.

- **No machine learning.** No architectures, no training objectives, no
  attention, no diffusion. The other track starts from the assumption that you
  bring that separately.
- **No experimental methods in depth.** Crystallography, NMR and cryo-EM are
  mentioned only where the chemistry explains something. Image formation, the
  CTF, and reconstruction are taught properly in the other track.
- **No metabolism, no cell biology, no genetics.** Real biochemistry courses
  spend most of their time there. None of it is on the path to reading a
  structure prediction paper.
- **No detailed reaction mechanisms.** Enzyme catalysis appears as barriers and
  rates, not as arrow-pushing. If you need the mechanistic organic chemistry, a
  proper organic sequence is the right source and this is not a substitute.
- **No structural bioinformatics tooling.** Alignment algorithms, MSA
  construction, and PDB curation are prerequisites of a different kind, and the
  other track introduces the ones it needs.
- **Not a substitute for reading structures.** The fastest single improvement
  available after this course is to open five or six PDB entries in a viewer and
  look at them: a small soluble protein, a membrane protein, a glycoprotein, a
  DNA-binding complex, an RNA. Half of what is written here becomes obvious on
  sight and stays obvious.

## What the other course is standing on

![A Titan Krios cryo-electron microscope, a floor-to-ceiling column in a laboratory](/courses/biochem-warmup/titan-krios.jpg)

That is a Titan Krios. It is taller than a person, costs somewhere in the
range of five to seven million dollars before the building modifications, and
sits on its own vibration-isolated foundation in a tightly temperature-controlled
room, because a fraction of a degree of thermal drift or a passing lorry will
ruin an exposure.

It fires electrons at protein frozen in a film of vitreous ice a few tens of
nanometres thick, and it is where an enormous fraction of recent structural
biology comes from — particularly the membrane proteins from the last section,
which resisted crystallisation for decades.

Worth registering two things before the other course starts talking about
reconstruction algorithms:

- **The data are appalling.** Electrons destroy the specimen, so the dose has to
  be kept low enough that a single particle image is almost pure noise. The
  entire method is built around averaging hundreds of thousands of individually
  useless images of molecules in unknown orientations. Every algorithm in that
  section exists because of that constraint.
- **Everything is expensive.** A structure is instrument time, sample
  preparation, and months of work. That is the honest reason structure
  prediction mattered so much: the PDB's few hundred thousand entries represent
  an enormous accumulated cost, and predicting one costs minutes.

The chemistry in this course is what those instruments and those models are both
trying to see.

## Where to go next

The intended path is straight into **Machine Learning for Structural Biology**,
starting at its Foundations section. Its first three modules — the field map, the
folding problem, and where structures come from — overlap this course by design
at exactly one point: the folding problem. It restates Levinthal and the funnel
picture in the language of a search problem, and you will find it easy. That is
the intended handoff.

Two other honest options:

- If the chemistry here felt thin rather than familiar, a real biochemistry text
  is worth the time. Lehninger or Berg's *Biochemistry* cover in depth what this
  course covers in a sitting.
- If the machine learning is the gap rather than the biology, close that first.
  The other track assumes diffusion models, transformers, and training dynamics
  the way this one assumes nothing.

## Recap

- This course exists to supply the physical vocabulary the structural biology
  track uses without defining: backbone geometry, noncovalent forces, energetics,
  affinity, and the chemistry of the molecules that are not proteins.
- Each idea here has a specific destination, listed in the table above.
- The habits matter more than the facts: convert affinity to energy, ask what was
  there before, separate thermodynamics from kinetics, check the compartment,
  notice what is missing, and verify numbers that look too clean.
- The overlap with the other track is deliberately one module wide. Everything
  else is either upstream of it or outside it.
