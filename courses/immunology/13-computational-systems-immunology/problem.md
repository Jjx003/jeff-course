# Computational immunology: from cells to decisions

High-dimensional assays do not automatically create systems understanding. A
useful workflow preserves the patient, sample, time, tissue, receptor, and batch
links needed to test a decision outside the discovery dataset.

Every earlier module made claims about hidden states: specificity, presentation,
cell state, location, clonality, memory, or regulation. This module asks what each
assay actually observes and whether combined measurements can distinguish those
states without losing the patient-level experimental design.

![A row of five gates from discovery through split, validation and use to perturbation testing, with dashed arrows dropping to the three claims those gates license: association, prediction, and mechanism](/courses/immunology/im13-validation-pipeline.svg)

*Each gate licenses one more word. A locked patient-level split buys
"associated", an external site buys "predicts", and only perturbation with
rescue buys "causes". Thousands of cells improve measurement precision; they do
not replace independent patients.*

## Learning objectives

- match repertoire, single-cell, spatial, and immunopeptidomic assays to questions;
- recognize compositionality, pseudoreplication, batch effects, and leakage;
- select splits and metrics that reflect deployment;
- distinguish a predictive signature from a causal mechanism;
- design a minimal multimodal study whose added assay changes a decision.

## What each assay actually observes

| Assay | Preserves | Loses or distorts | Good question |
|---|---|---|---|
| bulk TCR/BCR sequencing | deep clonotype counts | cell state and often chain pairing | did a clone expand? |
| single-cell RNA + V(D)J | state and paired receptor | many cells, proteins, spatial context | which state carries the clone? |
| immunopeptidomics | displayed peptides | low-abundance and sampling coverage | what is presented? |
| spatial profiling | neighborhoods and boundaries | molecular depth, area, or resolution | can effector and target meet? |

**Pitfall:** treating an annotation as an observation. Cell labels, inferred
cell-cell interactions, and clonotype assignments are model outputs carrying
uncertainty — a cluster called "exhausted CD8" is a hypothesis with a name, not
a measurement of exhaustion.

## The patient is usually the replicate

**Key idea:** ten thousand cells from three patients are not ten thousand
independent tests. Cells share host genetics, treatment, processing, and tissue
history, so the effective sample size is closer to three — which is why
cell-level p-values in single-cell papers can be astronomically small and
meaningless at the same time.

Aggregate
to patient-level summaries, use hierarchical models, or otherwise preserve the
nested design. For new-patient prediction, all cells and time points from one
patient must stay in one fold; for cross-hospital use, hold out hospitals.

```mermaid
flowchart LR
    A["Define clinical decision"] --> B["Lock patient/site split"]
    B --> C["Fit preprocessing on training data"]
    C --> D["Internal validation"]
    D --> E["External site validation"]
    E --> F["Prospective decision study"]
    F --> G["Perturb top mechanism"]
```

## Worked metric example

Suppose 10% of 1,000 candidate peptide-TCR pairs are true binders, and a model
has 80% sensitivity and 90% specificity. How many of the pairs it flags are
worth testing in the lab?

> **Derivation (precision at a screening base rate):** Of 1,000 candidates,
> 100 are binders and 900 are not. Sensitivity 80% gives 80 true positives;
> specificity 90% means a 10% false-positive rate, giving $0.10\times900=90$
> false positives. Precision (the same quantity as positive predictive value)
> is
>
> $$\frac{80}{80+90}=\frac{80}{170}=47\%.$$
>
> Now push the base rate down to a realistic screening level. At 1% binders,
> the counts become 8 true and 99 false positives, so precision falls to
> $8/107=7.5\%$ — thirteen wet-lab experiments per hit, from a model whose
> sensitivity and specificity never changed. To get back to 47% precision at a
> 1% base rate the specificity would have to reach 99.1%.

This is the same base-rate lesson seen with the autoantibody and allergy tests
in modules 7 and 8. Report precision-recall curves, expected screen yield, and
calibrated probabilities; AUROC alone hides the base-rate problem.

## Compositional and batch traps

**Pitfall:** reading a falling cell fraction as cell loss. Fractions sum to
one, so if one lineage doubles, every other fraction falls without a single cell
being lost. Pair proportions with absolute counts or use an explicit
compositional model. Never regress out a batch perfectly confounded with outcome:
the algorithm cannot know which signal is biology.

Sequence models need family-, antigen-, donor-, or HLA-held-out tests depending
on the claim. Random pair splits can place nearly identical receptors on both
sides and measure memorization rather than generalization.

## Multimodal value must be incremental

Ask whether spatial data improve a decision beyond pathology and clinical
variables, whether the improvement transports, and whether it justifies another
biopsy. Compare a prespecified base model with the multimodal model using
calibration and decision utility, not only a p-value for improvement.

A "digital immune twin" would need longitudinal state updating, intervention
effects, uncertainty, and prospective comparison with standard decisions. A
baseline classifier with a personalized dashboard is not a twin.

## Prediction audit

Design a checkpoint-response model with 120 patients across three sites. Reserve
one site for external testing, use baseline-only features, predefine one primary
metric, and budget one discovery biopsy plus routine blood. State the treatment
decision the score changes. Then choose one spatial feature for protein-level
localization, perturbation, rescue, and an outcome readout.

## Recap

- Match the split to the promised deployment setting.
- Base rates and calibration determine experimental usefulness.
- Patients, not profiled cells, usually define replication.
- Added modalities earn their cost by changing a validated decision.
- A mechanism requires perturbation and rescue, not coexpression alone.
- A dataset is coherent only when recognition, context, compartment, time, and
  control remain linked rather than becoming detached feature columns.

The next module narrows from populations back to molecules. It asks how
AlphaFold-style structures and protein-design models can support immune mechanisms
without collapsing predicted geometry into binding or function.
