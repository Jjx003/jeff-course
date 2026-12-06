# Four problems, one data type

Structural biology asks what biomolecules look like in three dimensions and how
that shape produces function. Machine learning entered the field seriously
around 2018 and by 2024 had rewritten the methods sections of all four of its
core problems. This track walks through those four problems in the order a
seminar would, anchored to the papers that moved each one.

**History:** The field's arrival was marked publicly in October 2024, when the
Nobel Prize in Chemistry went half to David Baker "for computational protein
design" and half jointly to Demis Hassabis and John Jumper "for protein structure
prediction" — two of the four problems below, recognised in the same year.

The problems are easier to keep apart if you sort them by what is given and what
is unknown.

![Map of four problems in machine learning for structural biology, showing what is given and what is unknown in each](/courses/ml-structural-biology/01-field-map.svg)

*Prediction and determination both output a structure but start from completely
different data. Design inverts prediction. Simulation refuses to accept a single
structure as the answer.*

| Problem | Given | Unknown | Representative work |
|---|---|---|---|
| **Prediction** | An amino-acid sequence, plus its evolutionary relatives | The 3-D coordinates | AlphaFold2, AlphaFold3, ESMFold |
| **Determination** | Noisy experimental measurements of real molecules | The 3-D density, and often the pose of every measurement | cryoDRGN, cryoDRGN-AI, ModelAngelo |
| **Design** | A desired structure or function | A sequence that achieves it | ProteinMPNN, Chroma, BindCraft |
| **Simulation** | A sequence, and a temperature | The *distribution* over structures | Boltzmann generators, BioEmu, AlphaFlow |

The connective tissue is that all four share one underlying object — a
configuration of atoms in $\mathbb{R}^3$ — and therefore share a set of
technical concerns: how to represent 3-D geometry so a network can learn from
it, how to respect rotational and translational symmetry, how to model a
distribution rather than a point estimate, and how to evaluate a prediction
against experimental ground truth that is itself a model fitted to noisy data.

That last point deserves emphasis early, because it changes how you read
benchmark numbers for the rest of the track.

**Key idea:** A PDB entry is not an observation. It is a model that a human
refined against a diffraction pattern or a density map until it fit well enough.
Every "ground truth" in this field is a previous inference — module 3 makes this
concrete.

## Learning objectives

By the end of this module you should be able to:

- state the four problems and identify which one a given paper is attacking;
- explain why the same architectural ideas — pair representations, equivariance,
  denoising — recur across all four;
- apply the three-lens reading method to a paper you have not seen before;
- name the question you should always ask about a reported benchmark number.

## Why the same ideas keep appearing

Four apparently distinct problems keep producing the same architectural moves.
It is worth knowing why before you meet them individually.

**Pairwise representations.** Structure is fundamentally about relationships
between parts, not about absolute positions. A tensor indexed by *pairs* of
residues — $\mathbf{z} \in \mathbb{R}^{L \times L \times c}$ — is naturally
invariant to how you place the molecule in space, and it is where distance,
orientation, and contact information can live. The Evoformer, the Pairformer,
inverse-folding graph encoders, and cofolding models all build one.

**Symmetry.** A protein rotated 30° about an arbitrary axis is the same protein.
Any model that has to relearn this from data wastes capacity, so architectures
either build in equivariance (invariant point attention, SE(3)-equivariant
layers), sidestep it with invariant features (distances and angles instead of
coordinates), or brute-force it with augmentation (AlphaFold3's choice — an
important data point about when structure-in-the-architecture stops paying).

**Denoising as a generative interface.** Diffusion and flow matching turn "sample
from a complicated distribution over structures" into "learn to regress a
direction". This turned out to be the right interface for design (Chroma,
RFdiffusion), for cofolding (AlphaFold3), for ensembles (AlphaFlow), and for
guided reconstruction (CryoBoltz).

**The evolutionary record as a free label.** UniProtKB holds on the order of
$1.5 \times 10^8$ protein sequences against roughly $2.6 \times 10^5$
experimentally determined structures — a gap of several hundredfold, and four to
five orders of magnitude if you count metagenomic collections instead. Name the
database when you quote a ratio here; the "thousandfold gap" is a slogan that
happens to sit between two defensible numbers.

**Key idea:** Nearly every advance in this field is, at bottom, a new way to
convert cheap sequence data into constraints on expensive structure. Coevolution
analysis did it explicitly; language models do it implicitly; self-distillation
does it by turning confident predictions into training data.

## The three lenses

Every paper in this track gets read three times, quickly, with a different
question each time. This is the seminar's actual method, and it is what makes
the difference between "I read the paper" and "I can argue about the paper".

```mermaid
flowchart LR
  P["A paper"] --> H["Lens 1: History<br/>What was the state<br/>of the art, and what<br/>did it fail at?"]
  P --> T["Lens 2: Technique<br/>What is the one new<br/>idea, and what would<br/>break without it?"]
  P --> I["Lens 3: Implication<br/>What becomes possible?<br/>What claim is<br/>stronger than its evidence?"]
  H --> A["An argument<br/>you can defend"]
  T --> A
  I --> A
```

### Lens 1 — history

*What was the state of the art immediately before this, and what specifically
could it not do?*

Papers are written to look inevitable. They are not. AlphaFold2 reads as a clean
design, but almost every component was a response to a specific failure of
AlphaFold1 and its contemporaries. If you cannot state the prior baseline and
its failure mode in one sentence each, you do not yet know what the paper
contributed.

A useful discipline: before reading the results, write down what number you would
have expected the previous method to achieve. Then look.

### Lens 2 — technique

*What is the single load-bearing idea, and what would happen if you removed it?*

Most papers have one. The rest is engineering, which matters enormously for
whether the thing works but is not what you argue about in a seminar. Find the
ablation table; if there is none, that absence is itself a finding. Ask:

- What is the input representation, precisely, including shapes?
- What is the loss, and what does it *not* penalise?
- What symmetry or invariance is assumed, and is it enforced or learned?
- What is the compute cost, and how does it scale with sequence length or
  dataset size?

### Lens 3 — implication

*What does this make possible, and where is the claim wider than the evidence?*

This is where seminar discussions actually live. Typical gaps to look for:

- A benchmark that shares homologs with the training set, so the reported
  generalisation is partly memorisation (module 8).
- An *in silico* success metric standing in for a wet-lab outcome — a predicted
  interface score reported as though it were a measured binding affinity
  (module 16).
- A method demonstrated on the systems where it works, with the selection
  criterion for those systems left unstated.
- A comparison against a baseline that was not given the same compute budget.

None of these make a paper bad. They make it a paper, and naming them precisely
is the skill this track is trying to build.

## What the seminar covers, section by section

| Section | Modules | The question |
|---|---|---|
| Foundations | 1–4 | What is the object, and where does the data come from? |
| Structure Prediction | 5–10 | How do you get coordinates from a sequence? |
| Generative Models | 11–14 | How do you sample from a distribution over structures? |
| Protein Design | 15–17 | How do you invert prediction into creation? |
| Structure Determination | 18–21 | How do you get a structure out of a million noisy images? |
| Sequence Models and Physics | 22–25 | What do sequence models know, and what does physics still own? |
| Applications and Frontier | 26–30 | Where does this land in drug discovery and in how science gets done? |

The order is deliberate. Generative modelling sits before design because
RFdiffusion and Chroma are unreadable without diffusion. Cryo-EM sits after
design because cryoDRGN's decoder is easier to see once you have met neural
fields and VAEs in a friendlier setting. Language models sit late because their
interesting claim — that scale can replace explicit evolutionary search — is
only startling once you have seen how much machinery AlphaFold2 needed.

## A caution about numbers in this field

Structural biology benchmark numbers are unusually easy to misread, for three
reasons that recur in almost every module:

1. **Difficulty is not uniform.** A median GDT_TS of 92 across CASP14 targets and
   a median of 92 across a set of single-domain globular proteins with deep MSAs
   mean very different things. Always ask what the target distribution was.
2. **Metrics saturate.** Above roughly 90 lDDT, further improvement is within the
   uncertainty of the experimental structure being compared against. Papers
   reporting gains in that regime are competing partly against measurement error.
3. **The training set is the internet of proteins.** Any sequence with a close
   homolog in the PDB is, in effect, partly memorised. Temporal splits help and
   do not solve it, because a protein deposited in 2024 may be 60% identical to
   one deposited in 2004.

**Pitfall:** Quoting one headline number for a whole assessment. The CASP16
assessors (2024 round, published 2025) called single-domain fold prediction
nearly solved, while reporting that even the leading groups predicted only
slightly more than half of the protein-complex targets to high accuracy. Same
round, same methods, two very different sentences — which one you quote is a
choice about the target distribution.

## Recap

- The field has four problems — prediction, determination, design, simulation —
  distinguished by what is given and what is unknown.
- They share a common object and therefore a common toolkit: pair
  representations, symmetry handling, denoising generative models, and ways of
  converting abundant sequence data into structural constraints.
- Read every paper three times: what came before, what is technically new, what
  it implies and overclaims.
- Ground truth in structural biology is itself a fitted model. Treat every
  benchmark number as a claim about a specific target distribution, not a
  property of the method.

Next module: the physical problem underneath all of this — why a sequence folds
to one structure at all, and which of the three classical folding questions a
structure predictor actually answers.
