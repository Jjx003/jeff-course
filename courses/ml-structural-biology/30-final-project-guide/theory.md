## Datasets and resources you can actually get

A project is much easier when the expensive data already exists. What is
publicly available and directly usable:

**Structures**
- **RCSB PDB / PDBe** — all experimental structures, with an API for programmatic
  queries by resolution, method, date, ligand, and organism.
- **AlphaFold DB** — over 200 million predicted structures with per-residue pLDDT.
- **ESM Metagenomic Atlas** — hundreds of millions of predicted metagenomic
  structures.
- **CATH / SCOP** — fold classification, essential for any similarity control.

**Sequences**
- **UniProt / UniRef** — sequences at various clustering thresholds. Swiss-Prot is
  the curated subset with residue-level annotations, and it is what interpretability
  evaluations use.
- **BFD, MGnify** — the large metagenomic databases AlphaFold2's MSA pipeline
  searches.

**Cryo-EM**
- **EMDB** — deposited density maps.
- **EMPIAR** — raw and processed particle data. This is what you need for any
  reconstruction project, and datasets are large (hundreds of GB), so check disk
  before planning.

**Dynamics**
- **ATLAS** — all-atom molecular dynamics trajectories for a large set of protein
  domains, the training set AlphaFlow used.
- **mdCATH** and similar collections — additional trajectory sets.

**Function and variants**
- **ProteinGym** — a standardised collection of deep mutational scanning datasets
  with an evaluation protocol. This is the right benchmark for any variant-effect
  project, and using it saves you from building your own and getting it wrong.
- **ClinVar** — clinically classified human variants.
- **BindingDB / ChEMBL** — measured binding affinities.

**Benchmarks**
- **CASP** target lists and results, going back decades.
- **CAMEO** — continuous weekly evaluation.
- **PoseBusters** — the curated ligand pose set.

**Runnable models**, with the licence terms that decide whether a project is
feasible — check these before committing to one, because "open" covers three
different things here:

- **Open weights, permissive.** ESM-2, ESMFold, ProteinMPNN, RFdiffusion,
  cryoDRGN, Evo, Boltz. Run and modify freely; Evo's weights come with usage
  terms attached to the biosecurity commitments in module 24.
- **Weights available, non-commercial or gated.** Chroma's weights require
  agreeing to a licence, and Chai-1's are for non-commercial use. Fine for a
  course project, not for anything you plan to commercialise.
- **Source without weights.** AlphaFold3's model code was released in November
  2024 under CC BY-NC-SA, but the trained parameters are available only on
  request to academic users under separate terms. "AlphaFold3 is open source" is
  true and does not mean you can run it.

Nearly everything in this track can be run in some form; nearly nothing can be
run without reading a licence first.

## Similarity control, practically

Almost every project in this area needs to control for similarity to a training
set, and it is worth knowing how to do it rather than gesturing at it.

**Sequence level.** MMseqs2 for fast clustering and search; a 30% identity
threshold is the conventional line for "possibly homologous", and 25% is where
detection by sequence alone becomes unreliable.

**Structure level.** Foldseek for fast structural search — it is fast enough to
search the whole PDB in seconds, which removed the main practical excuse for not
doing structural similarity control. A TM-score above 0.5 to any training
structure means the fold was seen.

**Binding site level.** For ligand work, compare pocket residues rather than whole
proteins, since a novel protein with a familiar pocket is an easy case in
disguise.

**Ligand level.** Tanimoto similarity on molecular fingerprints; scaffold splits
are stronger than random splits.

**Key idea:** The reporting standard worth adopting is a table of test-set size
at each similarity threshold, with your metric reported within each stratum. It
takes an extra hour and it is the difference between a result and a claim — and
note that it is also the single intervention that would have prevented the two
largest benchmark failures in this track, PDBBind's leakage (module 26) and the
post-cutoff-is-not-clean problem (module 8).

## Statistical practice in this field

A few conventions that are frequently violated and easy to get right.

**Sample sizes are small.** CASP has tens of targets per category; a design
campaign tests tens of molecules. Differences that look large are often not
significant. Report confidence intervals — bootstrap over targets is simple and
appropriate.

**Paired comparisons are much more powerful.** Running two methods on the same
targets and comparing per-target differences removes target difficulty as a
variance source. A paired test on 30 targets can detect what an unpaired
comparison on 200 cannot.

**Multiple comparisons accumulate.** Trying twelve variants and reporting the
best one, without correction, is a familiar way to produce a result that will not
replicate. Hold out a final evaluation set you look at once.

**Pitfall:** Distributions, not means. Structure prediction accuracy is strongly
bimodal — targets are usually either essentially solved or badly wrong — so a
mean sits between the two modes and describes neither, and a difference of means
between two methods can reflect a change in the *proportion* solved rather than
any change in quality. Show the distribution; it is the same amount of work and a
different claim.

## What makes a good seminar presentation

Twenty minutes, and the structure that works:

1. **The question, in one slide.** What did you want to know, and why is it not
   already known?
2. **The setup**, briefly. Data, method, baseline, metric. Do not spend a third of
   your time on background the audience shares.
3. **One main result**, with the baseline on the same axes and error bars on
   both.
4. **The stratification** — where it works and where it does not. This is usually
   the most interesting slide and it is usually rushed.
5. **Failure cases**, shown honestly. Pick the worst one and explain what
   happened.
6. **What you would do next**, and what result would change your conclusion.

The common mistakes: too much background, a result with no baseline, no
uncertainty, and no failures shown. The last one is the most damaging, because an
audience of researchers will assume the failures exist and were hidden.

## Reading list for going further

If a section of this track is where you want to work, the natural next steps:

- **Structure prediction** — the AlphaFold2 and AlphaFold3 supplements in full;
  they are long and they are where the actual method lives. Elana Simon's
  *Illustrated AlphaFold* as a companion.
- **Generative modelling** — Lipman et al. on flow matching, Song et al. on the
  SDE formulation unifying score-based and diffusion models.
- **Design** — the RFdiffusion and Chroma papers together, then follow the
  experimental validation literature, which is where the field's real feedback
  loop is.
- **Cryo-EM** — Singer and Sigworth's review for the classical foundations, then
  the cryoDRGN line in order.
- **Language models** — the ESM scaling papers, then ESM-3 for where the
  multimodal direction is going.
- **Physics** — Noé et al. on Boltzmann generators, then the enhanced-sampling
  literature, which learned methods still have not displaced.

And the general advice from module 1: read the ablation tables, read the
evaluation sections, and read the supplements. The abstract tells you what the
authors want you to remember; the supplement tells you what they found.
