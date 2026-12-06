# Cell therapy: designing a living drug

A cell product senses, moves, expands, changes state, and may persist after the
infusion bag is empty. Its effective dose is a trajectory shaped by product
composition, antigen burden, conditioning, tissue access, and host immunity.

Checkpoint therapy adjusts the thresholds of endogenous clones. Cell therapy
goes further by selecting or engineering the receptor, signaling program, and
starting population. The old constraints still apply: target presentation,
trafficking, expansion, inhibitory context, escape, tolerance, and memory.

![Antigen-density distributions for healthy and disease cells on a log axis, overlaid with two Hill activation curves: a shallow one that rises across both populations and a steep one that separates them](/courses/immunology/im12-target-density-window.svg)

*CAR activity depends on target density, and both cell populations are
distributions rather than labels. Receptor affinity slides the activation curve
along the axis; its steepness decides whether the two populations can be
separated at all.*

## Learning objectives

- connect each CAR module to a controllable behavior;
- treat manufacturing and conditioning as mechanism variables;
- distinguish activation toxicity, target toxicity, and prolonged depletion;
- evaluate autoimmune "reset" with longitudinal evidence;
- choose between cytotoxic, regulatory, autologous, and allogeneic strategies.

## Receptor architecture is product behavior

A chimeric antigen receptor (CAR) is a synthetic receptor that fuses an
antibody-derived binding domain to T-cell signaling machinery: binding domain,
hinge/spacer, transmembrane region, activation domain, and costimulation.
Geometry determines whether the epitope can be reached; affinity and receptor
density affect low-density recognition; signaling changes expansion,
persistence, exhaustion, and cytokine output.

**Pitfall:** assuming stronger signaling is better. High-affinity binding and
powerful costimulation raise potency *and* on-target/off-tumour toxicity,
cytokine release, and exhaustion — which is why some clinical designs
deliberately use lower-affinity binders.

```mermaid
flowchart LR
    A["Binding domain"] --> B["Hinge and membrane"] --> C["Costimulation"] --> D["CD3-zeta activation"]
    A -. "specificity and affinity" .-> E["Target-density threshold"]
    B -. "epitope geometry" .-> E
    C -. "persistence and state" .-> F["Expansion trajectory"]
    D -. "killing and cytokines" .-> F
```

## Target choice writes the toxicity forecast

CD19 enables deep B-lineage depletion, useful in B-cell malignancy and potentially
in autoantibody-organizing disease, but predicts B-cell aplasia and infection
risk. BCMA reaches antibody-secreting lineages more directly but still affects
protective humoral immunity. A tissue-address antigen for CAR-Tregs need not cause
disease; it must localize stable suppression without dangerous expression elsewhere.

## Manufacturing is part of the drug

![NCI workflow showing leukapheresis, CAR gene insertion, ex vivo expansion, reinfusion, and target-cell killing](/courses/immunology/cell-therapy-car-t-workflow.jpg)

*Autologous CAR-T workflow: collect T cells, add the CAR gene, expand and test the
product, then reinfuse it. Manufacturing time, cell quality, sterility, and
potency are part of the treatment, not just logistics.*

Autologous products reduce alloreactivity but begin with variable patient cells
and require vein-to-vein time. Allogeneic products support inventory and lot
standardization but face graft-versus-host risk, host rejection, and additional
editing. Release testing should cover identity, viability, potency, sterility,
vector/editing attributes, and unwanted populations, not cell count alone.

**Concrete release decision.** Two lots each contain $2\times10^8$ viable cells.
Lot A is 80% CAR-positive with 5% naive/stem-like cells; lot B is 45%
CAR-positive with 35% naive/stem-like cells. Which should be released?

> **Derivation (two lots, two dose definitions):** Count CAR-positive cells:
> lot A delivers $0.80\times2\times10^8=1.6\times10^8$ and lot B
> $0.45\times2\times10^8=0.9\times10^8$ — A wins by 1.8-fold on the dose that
> appears on the label. Now count stem-like CAR cells, the subset that does most
> of the expanding: A delivers $0.80\times0.05\times2\times10^8=8\times10^{6}$
> and B $0.45\times0.35\times2\times10^8=3.15\times10^{7}$, so B wins by
> 3.9-fold. Because expansion is exponential, the smaller lot can reach the
> larger peak: at a doubling time of 1 day, B's advantage of 3.9-fold is worth
> about $\log_2 3.9 \approx 2$ days of head start, while A's 1.8-fold initial
> edge is erased in under one day.
>
> Neither lot is therefore automatically superior; the comparison depends
> entirely on which quantity you call the dose.

The product specification must state whether immediate cytotoxic dose or
proliferative fitness predicts the intended use, and the potency assay must test
that claim.

## Living-drug kinetics and toxicity

$$\frac{dC}{dt}=\big[r(A,t)-d(t)\big]C.$$

This is the same growth-minus-loss equation used for natural clonal responses.
$C$ is the CAR-cell population, $A$ is antigen burden or density, $r(A,t)$ is the
effective expansion rate, and $d(t)$ is the loss rate.

**Key idea:** the dependence of $r$ on $A$ is what makes a living drug unlike
a small molecule. The target drives the dose: high antigen burden raises the
peak $C$, improving clearance *and* increasing cytokine-release risk, and the
peak then falls as the antigen it fed on disappears. No infused amount sets that
trajectory by itself. Neurotoxicity overlaps with, but is not simply
the same as, systemic cytokine release. On-target/off-tissue injury follows
healthy target expression; prolonged lineage depletion creates a later infection
and vaccine-response problem.

Controls include fractionated dosing, lower-affinity receptors, transient
expression, drug-gated switches, suicide systems, AND/OR/NOT logic, and rapid
toxicity treatment. Each control has latency and failure modes.

## What would prove autoimmune reset?

**Pitfall:** reading deep remission after CD19-directed therapy as restored
tolerance. It is a signal, and by module 6's standard it is at best depletion
until drug-free durability and intact unrelated immunity are shown.

A convincing reset study needs remission off background
therapy, durable organ outcomes, B-cell and plasma-cell reconstitution, repertoire
turnover, autoantibodies, vaccine responses, tissue measurements where feasible,
infection surveillance, and a comparator.

| Observation | What it supports | What it does not prove |
|---|---|---|
| B-cell aplasia | target engagement | durable tolerance |
| falling autoantibody | removal of an effector source | elimination of tissue memory |
| drug-free remission | clinically meaningful control | mechanism of control |
| diverse repopulating BCRs | repertoire renewal | absence of autoreactive clones |

## Product-design exercise

Design a phase 1/2 product for severe refractory systemic lupus erythematosus.
Specify eligibility, target, cell source, conditioning, dose-escalation rule,
primary safety endpoint, steroid-free disease endpoint, infection prophylaxis,
immune-reconstitution panel, comparator strategy, and a 24-month stopping rule.
Keep the sample and assays feasible: one blood panel at repeated time points plus
one optional tissue substudy is more credible than an unlimited omics wish list.

## Recap

- The infused count is only the starting condition of a living drug.
- Target density and healthy-tissue expression define a therapeutic window.
- Manufacturing covariates can change potency and toxicity.
- Clinical remission, depletion, and restored tolerance are distinct claims.
- Engineering changes selected terms in the immune circuit; it does not repeal
  anatomy, evolution, or host regulation.
