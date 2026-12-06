# B cells and antibodies: one binding site, several jobs

An antibody can bind a virus tightly and still fail as a drug. It may recognize
an irrelevant surface, fall off too quickly in the airway, or carry an Fc region
that recruits the wrong biology. "High affinity" is one measurement, not a
complete product specification.

Innate immunity now becomes part of the antibody story. B cells provide
specific recognition, while the antibody Fc region recruits complement,
phagocytes, NK cells, and tissue-specific transport systems introduced in the
previous module.

![Schematic of an immunoglobulin: two heavy chains forming a Y with two light chains alongside the arms, the paired variable tips marked as binding sites, interchain disulfides at the hinge, and the constant Fc stem below, with each region labelled by the job it does](/courses/immunology/foundations-03-antibody-architecture.svg)

*One molecule, two jobs. V(D)J recombination and somatic hypermutation shape the
variable tips and so decide what is recognized; class switching replaces the
constant stem and so decides what happens next, leaving the binding site
untouched.*

## Learning objectives

- map antibody domains to binding and effector recruitment;
- separate V(D)J recombination, somatic hypermutation, and class switching by
  timing, enzyme, and DNA target;
- calculate occupancy from $K_D$ and interpret association/dissociation data;
- distinguish affinity from avidity;
- design evidence for neutralization rather than binding alone.

## The molecular division of labor

Two heavy chains and two light chains form an immunoglobulin. Paired variable
domains create two antigen-binding sites. Heavy-chain constant domains define
isotype and interact with Fc receptors, complement, and transport systems.

Membrane immunoglobulin plus signaling proteins forms the B-cell receptor. A
plasma cell can secrete an antibody with the same rearranged variable region.
The physical format changes while target recognition can remain continuous.

## Three DNA-editing events that students often blur

| Process | When | Main DNA change | Changes antigen specificity? |
|---|---|---|---|
| V(D)J recombination | developing B cell, before antigen | joins inherited V, D, J segments; junctions vary | creates it |
| Somatic hypermutation | activated B cell, germinal center | point mutations in variable region | often |
| Class-switch recombination | activated B cell | replaces heavy-chain constant region | no, if variable region is unchanged |

RAG proteins (the recombination-activating gene enzymes) initiate V(D)J
recombination. AID (activation-induced cytidine deaminase) supports both
somatic hypermutation and class switching, but the outcomes differ because the
target regions and repair processes differ.

**Pitfall:** class switching is not a second round of specificity editing.
An IgM-to-IgG switch swaps the constant region and leaves the variable region,
and so the epitope, unchanged; any change in binding comes from hypermutation.

## Linked recognition: why B and T cells can cooperate safely

A B cell binds an intact protein through its BCR, internalizes it, and presents
derived peptides on MHC class II. A helper T cell recognizes one of those
peptide-MHC complexes and provides CD40 and cytokine signals. The BCR epitope
and T-cell peptide need not be identical; they must come from the same captured
molecular complex.

```mermaid
flowchart LR
  A[Intact protein antigen] --> B[BCR captures one surface epitope]
  B --> C[Internalization and proteolysis]
  C --> D[Peptide displayed on MHC II]
  D --> E[Helper T cell recognizes linked peptide]
  E --> F[CD40 and cytokine help]
```

## Read the binding data

Three monoclonal antibodies bind the same viral protein:

| Antibody | $k_{on}$ ($M^{-1}s^{-1}$) | $k_{off}$ ($s^{-1}$) | $K_D=k_{off}/k_{on}$ | Neutralization IC50 |
|---|---:|---:|---:|---:|
| A | $1\times10^5$ | $1\times10^{-3}$ | 10 nM | 0.2 nM |
| B | $1\times10^6$ | $1\times10^{-2}$ | 10 nM | 80 nM |
| C | $2\times10^5$ | $2\times10^{-4}$ | 1 nM | no neutralization |

![Two panels: a semi-log occupancy curve showing that antibodies A and B reach half occupancy at 10 nM while antibody C reaches it at 1 nM, and a decay curve showing that after antigen is removed antibody A loses half its bound fraction in about 12 minutes while antibody B takes about 1 minute](/courses/immunology/im03-affinity-kinetics.svg)

*The same equilibrium affinity can hide a tenfold difference in how long a
complex survives. Occupancy depends only on $K_D$; complex lifetime depends only
on $k_{off}$.*

Antibodies A and B have the same equilibrium affinity but different kinetics.
C binds most tightly yet does not neutralize, strongly suggesting that its
epitope does not control entry or another essential viral step. A's potency may
reflect epitope, geometry, or kinetic fit; the table alone cannot isolate which.

How much of the antibody is actually bound at a given antigen concentration?
Here $\theta$ is the fraction of binding sites occupied and $[L]$ is the free
ligand concentration.

> **Derivation (occupancy from $K_D$):** For a single site with
> $A + L \rightleftharpoons AL$, equilibrium gives
> $K_D = [A][L]/[AL]$, so $[AL] = [A][L]/K_D$. Occupancy is the bound fraction
> of all sites:
>
> $$\theta = \frac{[AL]}{[A]+[AL]} = \frac{[A][L]/K_D}{[A] + [A][L]/K_D} = \frac{[L]}{[L]+K_D}.$$
>
> So $K_D$ is exactly the ligand concentration giving half occupancy, and the
> curve is shallow: going from $\theta=0.1$ to $\theta=0.9$ takes an 81-fold
> change in $[L]$, because $\theta/(1-\theta) = [L]/K_D$.

At $[L]=10$ nM, both A and B have $\theta=0.5$. That equal
occupancy still does not imply equal performance in a dynamic infection assay.

## Affinity is not avidity

**Definition (affinity vs avidity):** affinity is the strength of one
antibody-site/epitope interaction, summarized by $K_D$. Avidity is the combined
stability of all the contacts a whole antibody makes with one target.

Pentameric IgM can grip a repetitive surface through many modest-affinity
sites; losing one contact need not release the whole complex. Geometry
determines whether multivalency is possible. How large can that effect be?

> **Derivation (why multivalency wins):** Suppose each of $v$ identical sites
> dissociates independently with off-rate $k_{off}$, and the complex is only
> released when all $v$ are simultaneously free. For a single site, the fraction
> of time it is free at ligand concentration $[L]$ is $K_D/([L]+K_D)$. All $v$
> free at once has probability $(K_D/([L]+K_D))^v$, so the apparent dissociation
> constant behaves like $K_D^{\text{app}} \sim K_D^{\,v}$ in dimensionless terms:
> two sites of $K_D = 10^{-6}$ M can give an apparent $10^{-10}$-ish grip, and
> ten IgM sites far more. The bound is never reached in practice, because strain,
> spacing, and the entropic cost of aligning rigid arms all reduce $v$ to the
> number of sites that can engage at once. This is why avidity needs a
> *repetitive, correctly spaced* surface: on a monomeric antigen $v = 1$ and
> avidity is just affinity.

## Class switching changes deployment

| Isotype | Useful first-pass role | A question to ask |
|---|---|---|
| IgM | early secretion, high valency, complement | is target geometry repetitive? |
| IgG | systemic neutralization and Fc functions | which subclass and Fc receptor? |
| IgA | mucosal transport and barrier protection | monomeric or secretory form? |
| IgE | mast cells, eosinophils, helminths, allergy | is Fc-bound antibody triggering tissue cells? |

These are not rigid job titles. Glycosylation, concentration, subclass, tissue,
and epitope geometry all modify function.

## Germinal centers run an evolutionary experiment

![H&E histology of a secondary lymphoid follicle labeled with dark, light, mantle, and marginal zones](/courses/immunology/b-cell-germinal-center-histology.png)

*H&E of a secondary follicle. The germinal center contains a dense dark zone
for B-cell proliferation and a paler light zone for selection, surrounded by a
mantle of small naive B cells.*

Activated B cells mutate variable regions, compete for antigen displayed in
follicles, present captured antigen to T follicular helper cells, and receive
unequal survival and proliferation signals. Selection does not directly "read"
$K_D$. It rewards the cellular consequences of capture and presentation in a
competitive environment.

**Key idea:** germinal-center selection reads *cellular performance* — how
much antigen a B cell captures, presents, and converts into T-cell help — not
affinity directly. That is why it can improve affinity while narrowing breadth:
a lineage optimized for one viral strain may lose binding to a future variant.

## Experimental design: choose a respiratory-virus antibody

Your team must advance one candidate. Require at least:

1. binding kinetics to the native viral surface protein;
2. a cell-entry neutralization assay;
3. escape mapping across variant residues;
4. an Fc-function assay appropriate to the intended isotype;
5. a mucosal or airway-relevant exposure model.

Explain what failure mode each assay catches. A large ELISA signal alone cannot
distinguish neutralizing from decorative binding.

## Recap

- V(D)J recombination creates specificity before exposure.
- Hypermutation can alter specificity; class switching changes effector context.
- Equal $K_D$ can hide different kinetics, and tight binding can be nonfunctional.
- Avidity depends on valency and geometry.
- Germinal-center selection acts on cellular performance, not an affinity meter.
