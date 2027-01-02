This is a survey, not a list of names to memorize. For each headline result ask: **what was measured, on how many cases, and compared with what?**

For example, 4 successes in 5 attempts and 80 in 100 are both 80%. One changed outcome moves the first result by 20 percentage points but the second by only one. Even a large sample can mislead if the cases were easier, or if test examples were already familiar from training. This is why a **blind evaluation** such as CASP (Critical Assessment of protein Structure Prediction) withholds the reference answers until predictions are in.

This module is both halves. What the frontier looks like in 2026, and what
CASP16 and the 2025–26 benchmark literature say about how much of it to
believe. The second half is the part worth reading twice.

## AlphaFold3 (Nature, May 2024)

AlphaFold3 (Abramson et al, 2024) is the canonical "everything biology"
successor to AlphaFold2. Two architectural changes drove most of its
gains over AF2:

- **Evoformer → MSA module + Pairformer.** AF2's Evoformer ran row attention,
  column attention, outer product mean and triangle updates over a 512-row MSA
  stack (modules 16–17). AF3 splits that in two. A shallow **4-block MSA
  module** runs the outer product mean plus a cheaper operation called
  *pair-weighted averaging* — no column attention, no gated row attention — and
  then **discards the MSA representation entirely**. Everything after that is
  the **Pairformer**: 48 blocks of triangle updates, triangle attention and
  single-attention-with-pair-bias, over the single and pair representations
  only, with no MSA present at all.

  **Pitfall:** the Pairformer is the *same depth* as the Evoformer — 48 blocks.
  It is a simpler block, not a shallower stack, and it does not contain a
  shallow MSA stack. Descriptions saying otherwise are common.
- **Structure module → Diffusion module.** AF2's structure module
  produced atom coordinates via SE(3)-equivariant frame updates with
  explicit torsion angles. AF3 replaces this with a **diffusion model**
  over raw atom coordinates, conditioned on the pair representation.
  The diffusion module denoises a Gaussian sample into a structure in
  a few steps; the same mechanism handles amino acids, nucleic acids,
  ligands, ions, and modified residues uniformly.

Together these changes unlock AF3's headline capability: predicting
complexes that include DNA, RNA, small molecules, ions, and PTMs in one
pass, without bolting on chemistry-specific heads. AF3 also drops the
hard distinction between protein-only and protein-complex prediction
modes.

![SARS-CoV-2 main protease with inhibitor, PDB ID 6LU7](/courses/protein-folding/sars-cov-2-main-protease-6lu7.png)

*Modern structure models aim at mixed biological scenes: protein chains,
small molecules, ions, and interfaces in one coordinate system. Structure
image from PDBe/RCSB PDB, PDB ID `6LU7`.*

### Licensing: the code and the weights are different things

The inference code was open-sourced in November 2024 and has been under
**Apache 2.0** since v3.0.3 in **June 2026**. It is the **weights** that stay
restricted: available on request to non-commercial organisations only, not
redistributable outside your organisation, no clinical use, and explicitly no
using AF3 output to train competing structure-prediction models.

**Pitfall:** "AlphaFold3 is non-commercial" is now only half true, and which
half matters depends on what you are doing. If you are reading or modifying the
architecture, it is Apache 2.0. If you want to run it, you need the weights and
the restrictions bite.

### What AF3 still gets wrong

The module used to present AF3's capabilities with no failure modes, which is
not a favour to anyone. Two worth naming from the paper itself: a **4.4 %
chirality-violation rate on PoseBusters**, and a tendency to hallucinate
confident structure in genuinely disordered regions. Both are exactly the kind
of thing that will silently poison a downstream pipeline.

This architecture does move past the column-attention machinery of modules
16–17. Those modules remain worth reading for how MSAs and pair representations
interact — and the pair side, the triangle updates, is precisely the part AF3
kept and doubled down on.

## Open AF3-class models

Because the AF3 weights are gated, the open community converged on a
few independent re-implementations:

- **Boltz-2** (MIT, June 2025). The easiest to install, and the only one with a
  binding-affinity head — it approaches **physics-based free-energy-perturbation
  accuracy at roughly 1000× the speed**. Available as `boltz` on PyPI.
- **Protenix-v1** (ByteDance, February 2026). **Apache 2.0**, 368 M parameters,
  and reported as the first open structure predictor to outperform AlphaFold3
  across diverse benchmarks — PoseBusters V2, low-homology PDB sets, CASP15
  RNA — at matched training-data cutoff and inference budget.
- **OpenFold3** (AlQuraishi lab / OpenFold consortium). **Apache 2.0**, and the
  only genuinely open member of the family: weights, training code, inference
  code, evaluation scripts **and the training datasets**, the last of these via
  the AWS Registry of Open Data. This is the one to use if you need to retrain
  or audit rather than just run.
- **Chai-1** (Chai Discovery, 2024). Strong on protein–protein complexes, and
  the predecessor to Chai-2 below.
- **ABCFold**. A wrapper that now runs **AlphaFold3, Boltz-2, Chai-1,
  OpenFold3, Protenix and RoseTTAFold3** behind one interface, with MMseqs2
  MSAs and custom templates. The right tool for comparing them without
  rewriting six parsers.

**Key idea:** there is no single default any more. **Boltz-2** for ease and for
affinity. **Protenix-v1** for the strongest reported accuracy of the open
models. **OpenFold3** if you need to see inside. Reach for AlphaFold3 itself
only if you specifically need DeepMind's weights and qualify for them.

ESMFold (module 19) is now pedagogical rather than production — still the
cleanest example of "PLM as implicit MSA database", and superseded twice over,
by ESMFold2 for its own lineage and by this family for general use.

## Chai-2 and the antibody-design result

Chai-1's successor deserves its own section, because it is the most important
number in this module for anyone who read module 26.

**Chai-2** (July 2025), given only an epitope and a target structure, designs
fully de novo antibody CDRs with a **16 % experimental hit rate** — roughly
100× the previous state of the art. It reached at least one binder for **half
of 52 targets that had no known binder in the PDB**, at **≤20 designs per
target**. Miniprotein binders hit 68 %.

Twenty designs per target is the part to sit with. Module 26's whole campaign
structure exists because wet-lab throughput is the binding constraint; a hit
rate that high changes what the loop is even for.

## ProteinMPNN successors (Nature Methods, 2025)

Module 23's ProteinMPNN got two important successors from the same
Dauparas / Baker lab, published together in Nature Methods in 2025:

- **LigandMPNN** extends ProteinMPNN with non-protein context: small
  molecules, nucleotides, and metal ions. The sequence-recovery jumps
  are substantial at ligand interfaces — **63 % vs 50 % for small
  molecules, 50 % vs 35 % for nucleotides, and 77 % vs 36 % for
  metals**. LigandMPNN has been used to design over 100 experimentally
  validated binding proteins.
- **SolubleMPNN** is the same architecture retrained with annotated
  transmembrane PDB entries **removed**.

  **Pitfall:** the usual explanation — "the PDB is biased toward membrane
  proteins" — is backwards; membrane proteins are a small minority of entries.
  The real mechanism is that ProteinMPNN's training set *includes* them, and
  their surfaces genuinely are hydrophobic, so the model learns to place
  hydrophobic residues on exposed faces. That is correct for a membrane protein
  and wrong for a cytosolic design. Removing them removes the lesson.

The practical takeaway for module 23's stub-style inverse folding:
**use LigandMPNN whenever there is a ligand, cofactor, or metal in the
binding site**; use plain ProteinMPNN otherwise; and pick SolubleMPNN
if you specifically need a soluble cytosolic protein.

## RFdiffusion → RFdiffusion3 (December 2025)

RFdiffusion (Watson et al, 2023) was a flagship de novo design tool:
diffuse a backbone from noise conditioned on a target spec, then run
ProteinMPNN to assign a sequence. The 2024-2025 successors are:

- **RFdiffusion All-Atom** (Krishna et al., *Science*, March 2024) came first
  and is usually skipped: it had already extended diffusion to explicit
  small-molecule atoms.
- **RFdiffusion2** (April 2025). Atom-level enzyme active-site scaffolding
  **without pre-specified motif residue indices** — that, not atom-level
  diffusion, is its advance over RFdiffusionAA.
- **RFdiffusion3** (preprint 19 November 2025; IPD announcement 3 December).
  **10× faster than RFdiffusion2**, atom-level throughout — it removes
  RFdiffusion2's hybrid residue/atom representation entirely — and one general
  tool spanning binder, enzyme, protein–DNA and protein–small-molecule design.
  It beats prior tools on **37 of 41** enzyme-scaffold benchmarks. The
  experimental result usually left out: of 190 cysteine-hydrolase designs
  screened, **35 were multi-turnover catalysts**, the best at
  $k_{cat}/K_m = 3557\ \mathrm{M^{-1}s^{-1}}$. Weights via Rosetta Commons
  Foundry.

The Baker lab's framing of RFdiffusion3 is that it is "conceptually
inverting AF3's prediction framework into a generative model" — the
same diffusion-over-atom-coordinates machinery that AF3 uses for
prediction, run in reverse to *generate* structures. So
**AF3 → RFdiffusion3** is the dominant architectural lineage of
late-2025 protein design.

```mermaid
flowchart TB
    af3["AlphaFold3<br/>(Pairformer + diffusion)"]
    boltz["Boltz-2<br/>(open AF3-class)"]
    ligand["LigandMPNN<br/>(ligand-aware inverse folding)"]
    rfd["RFdiffusion3<br/>(atom-level generative diffusion)"]
    loop["Design loop:<br/>RFdiffusion3 -> LigandMPNN -> Boltz-2"]
    af3 --> boltz
    af3 --> rfd
    rfd --> loop
    ligand --> loop
    boltz --> loop
```

## What CASP16 actually showed

It is tempting to read the above as AlphaFold3 having won everything. CASP16 —
targets released May–August 2024, assessed that autumn, conference December
2024, assessment papers published in *Proteins* vol. 94 issue 1 in 2026 — says
otherwise, and it is the most useful corrective in this module. (The 2026 issue
date on those papers is not the date of the experiment; that catches people.)

- **Monomers.** The Yang lab swept first, second and third. "No target folds
  were incorrectly predicted" — single-domain prediction is near-solved — but
  progress over CASP15 was **subtle and not statistically significant** once
  difficulty was controlled for.
- **Complexes.** Best average DockQ 0.59, against 0.55 in CASP15. Only about
  half of targets reached DockQ ≥ 0.5. The assessors called complex prediction
  "an unsolved challenge" and described the field as **"shifting from method
  innovation toward a competition of scale"**.
- **Antibody–antigen was won by classical docking.** One group exceeded 60 %
  success with traditional docking plus extensive sampling, while **AF3 with
  1,000 seeds produced only two high-quality predictions across eight
  antibody–antigen targets**.
- **Protein–ligand, a new category: AF3 beat every human group**, mean
  LDDT-PLI 0.80 against 0.69 for the best CASP16 predictor, and 0.93 on the
  novel WDR55 target. But affinity prediction was poor — best Kendall's
  τ = 0.42 against a ~0.73 ceiling — and **giving predictors the experimental
  structures did not improve it**. Scoring functions are the bottleneck, not
  structures.
- **Nucleic acids: humans beat AF3 badly.** The AF3 server was outperformed by
  eight groups, and **no previously unseen natural RNA was predicted to
  TM-score > 0.8**.
- **Overall placement, and read this one carefully.** The official assessors
  place the AF3 server near the top on protein domains — second, and
  statistically indistinguishable from the other leaders — while noting that
  specialised pipelines (Yang, MULTICOM, MIEnsembles) showed a small but real
  improvement over it on assemblies. A separate independent re-ranking by
  Elofsson's group, scoring differently, puts AF3 much further down: 13th of
  110 on domains and 10th of 81 on multimers. Both are in the literature and
  they are not measuring the same thing. The defensible summary is not "AF3 was
  mid-field" — it is **AF3 is at or near the top almost everywhere and clearly
  first only on ligands, and where it is beaten it is beaten by pipelines that
  wrap it, or wrap AF2, in far more sampling**. AF3 did beat AF2 on complexes
  (average DockQ 0.53 against 0.46) and **massive AF2 sampling erased that
  advantage**.

CASP17 is under way: the prediction season ran from April 2026 through the late
summer, and the conference is in Rome, 1–5 December 2026. There are no CASP17
outcomes yet, so anything claiming them is wrong.

## The caveat that matters most: co-folding models memorise

This is the single most important conceptual update in the field since AF3, and
it directly contradicts how the design loop below is usually described.

> **Warning:** the standard 2026 design recipe ends with "fold the designed
> sequence with Boltz-2 to validate that it makes the intended structure".
> Treat that step with much more suspicion than its ubiquity suggests.

- **Runs N' Poses** (Škrinjar et al., *Nature Structural & Molecular Biology*
  33:782–794, May 2026) assembled 2,600+ high-resolution systems released after
  the training cutoff, stratified by ligand and pocket novelty. Their
  conclusion: current co-folding approaches **largely memorise ligand poses
  from their training data**, and **physics-based docking outperforms
  co-folding on novel ligands and novel pockets**.
- **The number worth holding on to: AF3 scores 76.4 % on PoseBusters V1** —
  ligand RMSD under 2 Å — and markedly worse on post-cutoff, novelty-stratified
  sets like Runs N' Poses, with the drop steepest on the ligand-novelty split.
  Same model; the difference is how much of the benchmark it had already seen.
  (You will also see "~40 % on live CAMEO drug-like ligands" quoted against the
  76 %. It is a plausible figure and the contrast is real, but we could not
  trace it to a primary source — treat the specific 40 % as uncited.)
- **FoldBench** (*Nature Communications*, December 2025) — 1,522 assemblies,
  nine tasks, all post-cutoff. AF3 leads throughout, and antibody–antigen is
  only **47.9 %** success, with ligand accuracy degrading as similarity to the
  training set falls.
- **Induced fit.** KinConfBench (*npj Drug Discovery*, September 2026) over
  2,225 kinase chains: top-1 conformational-state accuracy of 67.9 % for
  Boltz-2, 67.8 % Protenix, 60.3 % Chai-1 — with severe mode collapse and
  **"apo-drift", where over 40 % of predictions revert to the ligand-free state
  despite a ligand being present**.
- **Allosteric sites.** NeuralPLexer, RFAA and Boltz-1 do fine on orthosteric
  ligands and fail on allosteric ones, frequently forcing them into the
  orthosteric pocket.

**Key idea:** a co-folding model's benchmark score tells you how well it does on
things resembling its training data. For *de novo* design — where the whole
point is that the thing is new — that is the least relevant regime. Use the
refold check as a cheap necessary filter, and never as evidence.

Also worth knowing for module 20: AlphaFold2's fold-switching predictions have
been shown to be driven by structure memorisation from training data too. This
is not a co-folding-specific pathology.

## Binder design: what the numbers actually are

Module 26's campaign loop and this module's design pipeline both circle around
binder design, and the results that define its 2025–26 state of the art are
worth stating together.

- **BindCraft** (Pacesa et al., **Nature 2025**) — **10–100 % experimental
  success rates**, nanomolar binders, **with no high-throughput screening and
  no experimental optimisation**, including where the binding site is unknown.
  It works by **backpropagating through AlphaFold2's weights**, not by
  diffusion. This is the highest-confidence number in the area and the only
  one of these that is peer-reviewed in a top journal.
- **Chai-2** — 16 % de novo antibody hit rate; see above.
- **BoltzGen** (November 2025, MIT, with weights, data, training and inference
  code) — one all-atom generative model for design *and* folding. Across eight
  wet-lab campaigns on 26 targets: **nanomolar binders for 6 of 9 novel targets
  testing ≤15 designs each**.
- Worth a sentence each: **AlphaProteo** (DeepMind, 3–300× better affinities,
  not released), **Latent-X**, **PXDesign**, **SeedProteo**.

**Pitfall (these numbers are not comparable):** they differ in target
difficulty, in how many designs were tested, in what counts as a hit, and in
how much in-silico pre-filtering happened before anything reached a bench. A
"16 % hit rate" and a "10–100 % success rate" are not measuring the same thing.
**ProtDBench** (2026) is the first unified binder-design benchmark and is the
right thing to look at before believing any ordering.

## CRADLE-1 is now published (bioRxiv, March 2026)

When module 26 was first written it leaned on Magnus Ross's blog as the
clearest public description of Cradle's lead-optimisation pipeline. The
Cradle team's own preprint, **CRADLE-1**, appeared on bioRxiv in March
2026. The headline numbers from that paper:

- **90-95 % target-product-profile success rate** across dozens of
  commercial campaigns, vs roughly 85 % for traditional rational
  design.
- **4-7× faster than rational design**, measured in wet-lab rounds to
  hit a project's target profile.
- Validated on **VHHs, scFvs, IgGs, peptides, enzymes, CRISPR
  components, and vaccine antigens**, optimising 2-6+ properties
  simultaneously.

There is also a separate **g-DPO paper** on OpenReview that formalises
the grouped-DPO objective from module 26. It documents the cluster-
based pair construction and shows that g-DPO preserves DPO's final
performance while converging **1.8-3.7× faster** than vanilla DPO on
sequence-space tasks.

For module 26, this means the pipeline now has both a company-level
description (Magnus Ross's blog) and a peer-review-track preprint. The
underlying ideas are unchanged; the evidence base is stronger.

## What this all means

The 2024-2026 frontier in structure prediction and design has converged
on a few clear patterns:

- **Diffusion over atom coordinates** is the dominant generative
  primitive, both for prediction (AF3, Boltz-2) and for design
  (RFdiffusion3).
- **Multi-modality is the default**: structure prediction now means
  "predict a complex of proteins, DNA, RNA, and small molecules" rather
  than "predict one protein's fold".
- **Smaller, specialised models** like LigandMPNN beat larger general-
  purpose models when the task has known structural priors. This
  rhymes with module 28's scaling-wall story on the PLM side.
- **Open weights + open code** is now a real option for most of the
  stack. Boltz-2 (MIT), LigandMPNN (Rosetta Commons), and RFdiffusion3
  (Rosetta Commons) cover the bulk of a modern design pipeline without
  a single license-gated dependency.

A typical 2026 de novo-design pipeline looks like: **RFdiffusion3** (generate a
backbone) → **LigandMPNN** (assign a sequence that respects the binding site) →
**Boltz-2 or Protenix** (check the sequence refolds to the intended structure)
→ **Cradle-style g-DPO** (iterate against assay data). Every step has an open,
well-licensed option, which was not true two years ago.

Read the third arrow with the memorisation section above in mind. It is a
filter, not a verdict.

## Recap

- **AlphaFold3** splits the trunk into a 4-block MSA module that discards the
  MSA and a 48-block Pairformer over single and pair representations, and
  replaces the structure module with a **200-step diffusion** over atom
  coordinates. The **code is Apache 2.0**; the **weights** are the restricted
  part.
- **There is no single open default.** Boltz-2 (MIT, affinity head),
  Protenix-v1 (Apache 2.0, strongest reported accuracy) and OpenFold3
  (Apache 2.0, fully open including training data) each win on a different
  axis; ABCFold runs all of them.
- **CASP16 contradicts the "AF3 took over" framing.** It dominated exactly one
  category — protein–ligand — and placed 13th of 110 on domains, lost
  antibody–antigen to classical docking, and was beaten by eight groups on
  nucleic acids.
- **Co-folding models largely memorise.** AF3 scores 76.4 % on PoseBusters V1
  and much worse on post-cutoff sets stratified by ligand and pocket novelty.
  The refold check at the end of a design pipeline
  is a filter, not evidence.
- **Binder design's headline result is BindCraft** — 10–100 % experimental
  success, no screening, peer-reviewed in *Nature* — with Chai-2's 16 % de novo
  antibody hit rate the most striking, and the numbers across methods not
  mutually comparable.
- **LigandMPNN** extends ProteinMPNN to ligands and metals with large
  recovery gains; **SolubleMPNN** fixes the surface-hydrophobic bias
  for cytosolic designs.
- **RFdiffusion3** unifies binder, enzyme, protein-DNA and protein-
  small-molecule design into one atom-level diffusion model, 10×
  faster than RFdiffusion2 and SOTA on most enzyme-scaffold benchmarks.
- **CRADLE-1** is now a published preprint with 90-95 % campaign
  success rate; **g-DPO** has its own paper documenting 1.8-3.7× faster
  convergence than vanilla DPO.

This is the end of the course. You now have a complete pass through
protein folding and design from amino-acid chemistry to the 2026
frontier of multimodal models, open AF3-class predictors, and validated
lead-optimisation pipelines. The conceptual ladder you've built is
exactly what you need to read this year's papers as they appear.

## Cross-course application: structural immunology

The immunology course's [Structural Immunology module](/tracks/immunology/problems/structural-immunology)
uses this toolkit on antibody-antigen, peptide-MHC, TCR-peptide-MHC, and
engineered-receptor problems. Its central transfer question is where model
confidence ends: a predicted fold or interface can prioritize a mutation, but
expression, binding kinetics, cellular function, tissue context, and rescue are
separate evidence steps.

Take one complex or designed binder from this course into that module. State
which structural metric you trust, which immune claim it cannot establish, and
the smallest assay chain that could close the gap.
