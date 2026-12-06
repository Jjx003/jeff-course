# AlphaFold3 and the cofolding era

AlphaFold2 predicts an apo protein chain. Biology is not made of apo protein
chains. It is made of complexes: proteins bound to other proteins, to DNA and
RNA, to metal ions, to small-molecule ligands, decorated with glycans and
phosphates and dozens of other modifications.

![Ribbon rendering of the SARS-CoV-2 spike glycoprotein trimer, with three protein chains in blue, green and pale blue and glycan chains drawn as coloured blocks projecting from the surface](/courses/ml-structural-biology/struct-spike-6vxx.png)

*A representative real target: three identical protein chains plus dozens of
N-linked glycans. AlphaFold2's representation cannot express the coloured blocks.
Structure image from PDBe/RCSB PDB, PDB ID `6VXX`.*

Abramson et al. (Nature 2024) rebuilt the system to handle all of it. The central
architectural move is that **the structure module is gone**, replaced by a
diffusion model that generates raw atom coordinates. This module is about why
that change was necessary, what it cost, and what it says about inductive bias.

## Learning objectives

By the end of this module you should be able to:

- explain why the frame-based representation blocks generalisation to ligands;
- describe the Pairformer and how it differs from the Evoformer;
- describe the diffusion decoder and the role of data augmentation in replacing
  equivariance;
- explain the hallucination problem in disordered regions and what
  cross-distillation does about it;
- interpret the AF3 confidence outputs and their limitations;
- place the open AF3-class models (Boltz, Chai) in context.

## Why the frame representation had to go

Module 6's frames work because a protein backbone has near-fixed local geometry:
every residue has the same $N$–$C_\alpha$–$C$ skeleton, so a rotation plus a
translation plus a few torsions specifies it completely.

A small-molecule ligand has none of this. Caffeine, ATP, and a covalent
inhibitor share no common skeleton, no canonical frame, no fixed torsion
template. Nucleic acids have their own backbone with different geometry. Metal
ions are single atoms with no orientation at all. There is no way to express
these in a representation designed around amino-acid frames.

So AlphaFold3 moves to **all-atom**: the model reasons about atoms, with tokens
that are residues for standard polymers and individual atoms for everything else.
This is more general, more expensive, and gives up the guarantee that bond
geometry is correct by construction — a guarantee whose loss shows up immediately
as a new failure mode.

## Pairformer: the Evoformer, slimmed

The trunk is recognisable but reduced.

| | AlphaFold2 Evoformer | AlphaFold3 Pairformer |
|---|---|---|
| Blocks | 48 | 48 |
| MSA processing | Full MSA representation through the whole stack | Small MSA module (4 blocks) up front only |
| Column attention | Yes | Removed |
| MSA → pair | Outer product mean, every block | Only in the early MSA module |
| Pair representation | Yes, with triangle updates | Yes, with triangle updates — retained in full |
| Single representation | Derived from MSA row 1 | Carried explicitly alongside the pair |

The MSA is demoted from a first-class representation processed through 48 blocks
to a lightweight front-end that summarises alignment information into the pair
and single representations. Everything after that operates on pair and single
tensors only.

Read this as an efficiency argument and a bet: the alignment's value can be
extracted early and compressed, and the expensive capacity is better spent on the
pair representation.

**Key idea:** Note carefully what was **not** removed. The triangle updates
survive intact — the geometric prior DeepMind judged worth its cubic cost.

![The Pairformer module from the AlphaFold3 paper: a pair representation and a single representation passing through 48 blocks containing triangle updates using outgoing and incoming edges, triangle self-attention around starting and ending nodes, a transition, and single attention with pair bias](/courses/ml-structural-biology/af3-fig2a-pairformer.png)

*Abramson et al. 2024, Figure 2a (CC BY 4.0). Put this beside AlphaFold2's
Evoformer block: the four triangle operations are identical. What changed is
that the single representation now runs alongside the pair representation
through every block, rather than being extracted from the MSA at the end.*

The whole inference pipeline makes the demotion of the MSA visible:

![The AlphaFold3 inference architecture: template, genetic and conformer searches feeding an input embedder, then a template module, a small MSA module and the Pairformer, with a recycling loop, followed by a diffusion module run over multiple iterations and a confidence module](/courses/ml-structural-biology/af3-fig1d-architecture.png)

*Abramson et al. 2024, Figure 1d (CC BY 4.0). The MSA module is four blocks
against the Pairformer's 48. Note also that conformer generation is an input:
the model is given plausible internal geometry for ligands rather than being
asked to learn it.*

## The diffusion decoder

Instead of frames and IPA, AlphaFold3 generates coordinates with a diffusion
model conditioned on the trunk's pair and single representations. If you have not
met diffusion yet, module 12 develops it properly; the summary version is that
the model learns to iteratively denoise a cloud of random atom positions into a
structure, taking many small steps.

![Side-by-side comparison of the AlphaFold2 pipeline with Evoformer and an equivariant structure module against the AlphaFold3 pipeline with a Pairformer and a diffusion decoder](/courses/ml-structural-biology/07-af2-vs-af3.svg)

*The trunk keeps the pair representation and its triangle updates. The decoder
changes completely: a hand-built equivariant module gives way to a generative
denoiser trained with random rotations.*

Three things follow from this choice.

**It is generative, not deterministic.** AlphaFold2 with a fixed seed gives one
answer; the diffusion decoder samples. Multiple samples give genuinely different
structures. This is closer to right for a molecule with real conformational
freedom, and it is what enables the ranking-over-samples workflow AF3 uses.

**Equivariance is dropped.** The denoiser is not an equivariant architecture. Its
invariance to rotation comes from **data augmentation**: training examples are
randomly rotated and translated, and additionally each diffusion step operates on
randomly augmented coordinates. This is the field's most-cited example of the
bitter lesson — a hand-designed geometric prior replaced by augmentation and
compute, with accuracy improving.

The seminar-worthy caveat: AF3 did not abandon inductive bias, it *relocated*
it. The triangle updates stayed. What was dropped was equivariance in the
decoder, where the model has abundant supervision and can afford to learn the
symmetry.

**Key idea:** Inductive bias helps in the data-poor part of a model and costs
you in the data-rich part. That is a better summary of AlphaFold3 than "priors
lose".

**Local structure must now be learned.** A diffusion decoder over free atoms can
place a peptide bond at 1.7 Å, invent a *cis*-peptide, or produce a stereocentre
with the wrong chirality. AF2's frames made these impossible. AF3 must learn all
of it from data, which is why validation suites that check chemistry separately
from accuracy (module 26) became important exactly when cofolding models arrived.

## The hallucination problem

The most interesting failure AF3 reports is one that AlphaFold2 structurally
could not have.

A diffusion model trained on the PDB learns to produce *plausible protein-like
structure*. In a genuinely disordered region there is no correct structure, but
the decoder still produces something — and what it produces looks like ordered
protein, because that is what the training distribution contains. The model
hallucinates spurious secondary structure in regions that should be shown as
disordered.

AlphaFold2 did not do this, because its confidence head was trained alongside a
deterministic decoder and low-confidence regions came out as extended,
unstructured ribbon. Low pLDDT became a useful disorder predictor. A generative
decoder loses that property.

**Definition (cross-distillation):** Training AF3 partly on structures
predicted by AlphaFold-Multimer, which renders disordered regions in the
characteristic extended, ribbon-like way, so that AF3 learns to reproduce that
appearance where disorder is expected.

This is a candid and slightly unsatisfying solution — a generative model
taught to mimic another model's visual convention for "I don't know" — and it is
a good seminar topic. What *should* a generative structure model output for a
disordered region? Arguably a diverse ensemble across samples, which is what the
physics says. Producing a single ribbon is a presentational fix for a
representational problem.

The training diagram is worth reading closely, because the machinery around the
diffusion module is where several of these design decisions are visible at once:

![The AlphaFold3 training set-up: the network trunk feeding a diffusion module run for twenty iterations as a mini rollout, a permute-ground-truth step, a separate training-time diffusion module over forty-eight samples, and stop-gradient markers on the paths into the confidence module and the metrics](/courses/ml-structural-biology/af3-fig2c-training-setup.png)

*Abramson et al. 2024, Figure 2c (CC BY 4.0). Two details repay attention. The
**mini rollout** runs the diffusion module for 20 inference-style iterations
during training purely so the confidence head has a realistic structure to score;
the stop signs show that no gradient flows back from it. And **permute ground
truth** is where chain and atom symmetry is resolved — an unavoidable
consequence of predicting complexes with identical chains.*

## Results and the ligand claim

AF3 reports substantial improvements over specialised tools across interaction
types: protein–ligand pose prediction better than conventional docking on the
PoseBusters set, improved protein–nucleic-acid and antibody–antigen prediction,
and better handling of covalent modifications.

![Grouped bar charts of success rate by category: AlphaFold3 against AutoDock Vina and RoseTTAFold All-Atom on the PoseBusters ligand set; against RoseTTAFold2NA and Alchemy_RNA2 on nucleic acids; across bonded ligands, glycosylation and modified residues; and against AlphaFold-Multimer 2.3 on protein–protein, protein–antibody and monomer targets](/courses/ml-structural-biology/af3-fig1c-accuracy-by-complex.png)

*Abramson et al. 2024, Figure 1c (CC BY 4.0). Read the sample sizes along the
bottom before the bar heights: several of these categories rest on 8 to 40
targets, and the error bars are correspondingly wide. The antibody bar — where
AF3 clears AlphaFold-Multimer but sits near 60% — is the honest headline.*

Two qualifications belong in any honest summary.

**Antibody–antigen accuracy improves with more samples**, which tells you the
model does not reliably identify the right answer on the first try — success
depends on generating many candidates and ranking. Ranking is done with the
model's own confidence, so the workflow is "sample widely and trust the
confidence head", which inherits whatever calibration errors that head has.

**Pitfall:** Ligand results depend heavily on the evaluation set. PoseBusters was
constructed to be post-training-cutoff, but ligand binding sites are extremely
conserved across homologs; a novel complex of a known protein family with a known
chemotype is not a hard generalisation test. Module 26 develops this properly.
The finding is not that AF3's ligand results are wrong — it is that
"beats docking on benchmark X" is a claim about benchmark X.

The blind test came later. In CASP16 (2024), most leading groups built on
AlphaFold-Multimer or AlphaFold3, and the assessors' overview judged AF3 a
*modest* improvement over AlphaFold2-based pipelines; the DeepMind-independent
"AlphaFold3 at CASP16" analysis found it slightly better on protein complexes.
Real, incremental, and smaller than the gap between AF2 and everything before it.

## Confidence in AF3

The confidence outputs are extended for the multi-entity setting:

- **pLDDT** — per-atom now, rather than per-residue.
- **PAE** — as before, and now defined across chains and entity types.
- **pTM and ipTM** — predicted TM-score for the whole complex and for the
  interface. ipTM is the number people actually use for triage; the convention
  that has emerged is that ipTM above ~0.8 is a confident interface and below
  ~0.6 is unreliable.

The same warning as module 6 applies with more force: these are predictions of
the model's own accuracy against the training distribution. On a designed binder
or a novel chemotype, they are extrapolating, and they are what optimisation
methods (module 16) push against.

## The open AF3-class models

AlphaFold3 was published in May 2024 without code or weights, which drew
significant criticism about reproducibility. In November 2024 DeepMind released
the **inference code** under CC BY-NC-SA 4.0. The trained **parameters** are a
separate matter: they are granted on request, at Google DeepMind's discretion,
for non-commercial use by non-commercial organisations, under terms that forbid
sharing them outside your organisation.

**Pitfall:** "AlphaFold3 is open source now" is true of the code and misleading
about the model. An academic lab can apply for the weights and run it locally; a
company cannot, and nobody may redistribute them.

Meanwhile several independent AF3-class models appeared. They follow the AF3
recipe — Pairformer-style trunk, diffusion decoder, all-atom tokens — with their
own training data, engineering and licences. As of late 2026:

| Model | Origin and date | Terms (check the repository before relying on this) |
|---|---|---|
| **Chai-1** | Chai Discovery, Sept 2024 | Code and weights Apache 2.0 (first released for non-commercial use, relicensed later) |
| **Boltz-1**, **Boltz-2** | MIT; Boltz-2 with Recursion, June 2025 | MIT licence, code and weights; Boltz-2 adds binding-affinity prediction |
| **Protenix** | ByteDance; v1 released Feb 2026 | v1 code and parameters Apache 2.0; the later Protenix-v2 weights are proprietary |
| **OpenFold3** | OpenFold consortium; preview Oct 2025 | Apache 2.0; the project describes the final model as still in development |

Licences in this space have changed after release more than once, so read the
current licence file rather than a summary like this one.

This matters beyond open science:

- It made AF3-class models available for downstream research, including as the
  base model that CryoBoltz guides with cryo-EM density (module 20).
- Boltz-2 added affinity prediction alongside structure, moving toward the
  quantity drug discovery actually needs (module 26).
- Independent reimplementation is the field's replication mechanism. That several
  groups reproduced the qualitative results is stronger evidence than the
  original paper alone.

## Recap

- Frames are an excellent representation for protein backbones and a useless one
  for ligands, ions and nucleic acids; all-atom generation is the price of
  generality.
- The Pairformer keeps the pair representation and triangle updates and demotes
  the MSA to a small front-end module; column attention is gone.
- The diffusion decoder is generative, non-equivariant, and made invariant by
  augmentation — inductive bias relocated to the trunk rather than abandoned.
- A generative decoder hallucinates ordered structure in disordered regions;
  cross-distillation from AlphaFold-Multimer is the patch, and it is a
  presentational fix for a representational problem.
- Reported gains over specialised tools are real but benchmark-dependent, and
  antibody–antigen performance improves with sample count, which reveals a
  ranking-dependent workflow.
- Open AF3-class models — Boltz, Chai, Protenix, OpenFold3 — provide
  replication and a base for downstream methods; AF3's own weights remain
  non-commercial and by request.

Next: how any of these numbers should be read at all.
