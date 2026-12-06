# Deeper theory: traffic, residence, and sampling

## Encounter models are useful when they stay humble

The main article estimated how likely a dendritic cell is to meet a rare
matching T cell. For match frequency $f$ (the fraction of cells that match) and
$n$ effective samples (distinct cells actually checked),

$$P(\text{encounter})=1-(1-f)^n \approx 1-e^{-fn}.$$

Why does the approximation hold, and when does it stop holding?

> **Derivation (the Poisson limit):** Take logs: $n\ln(1-f)$. The Taylor series
> $\ln(1-f) = -f - f^2/2 - \cdots$ means $n\ln(1-f) \approx -fn$ whenever
> $f \ll 1$, with relative error about $f/2$ (here $5\times10^{-6}$). So
> $(1-f)^n \approx e^{-fn}$. This is the Poisson probability of zero events when
> the expected count is $\lambda = fn$. The approximation is excellent for rare
> clones; it fails only when a single sample has a sizeable chance of matching.

The model is not a literal
description of a node: cells revisit partners, dwell times vary, chemokines bias
movement, and peptide-MHC density changes. It does isolate the design variable
that anatomy controls: effective sampling.

## Traffic is actively gated

Leukocyte movement is not passive circulation. Chemokines activate integrins;
selectins support rolling; integrin-ligand binding creates firm arrest; cells
then cross endothelium. Naive lymphocytes use homing programs that favor lymph
nodes. Inflammation induces a different vascular address in tissue. Activated
cells rewrite their own adhesion and chemokine-receptor repertoire.

A useful abstraction for entry into a compartment is an AND gate:

```mermaid
flowchart LR
  A[Appropriate adhesion molecules] --> G{Entry permitted?}
  B[Matching chemokine cues] --> G
  C[Cell in a permissive state] --> G
  G -->|all sufficient| D[Transmigration]
  G -->|one missing| E[Remain in circulation]
```

## Three information channels

Immune decisions integrate:

- **identity:** molecular structure recognized by PRR, BCR, TCR, or antibody;
- **context:** damage, cytokines, costimulation, inhibitory signals;
- **position:** tissue, vessel, lymphoid zone, and reachable partners.

Receptor binding alone is therefore rarely a complete causal explanation.
Strong TCR binding without costimulation can produce nonresponse; antibody
binding can neutralize, opsonize, activate complement, or do little depending
on epitope and Fc context.

## Vocabulary worth keeping exact

> **Definition (core vocabulary):**
>
> - An **antigen** is specifically recognized by antibody/BCR or by a TCR as a
>   peptide-MHC complex.
> - An **immunogen** induces a response in a particular context.
> - An **epitope** is the recognized molecular feature.
> - A **clone** is a lineage sharing a rearranged antigen receptor.
> - An **effector** is a functional state, not an ancestry label.

**Pitfall:** every immunogen is an antigen, but not every antigen is an
immunogen. A small hapten or a self-protein can be bound perfectly well and
still induce nothing without the right carrier or context.
