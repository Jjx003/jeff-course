# Deeper theory: causal graphs and mixed diseases

Let genotype $G$, exposure $E$, immune state $I$, tissue damage $T$, treatment $D$,
and measured biomarker $B$ contribute to outcome $Y$. Several graphs can produce
the same correlation between $B$ and $Y$:

```mermaid
flowchart LR
    I --> B
    I --> Y
    T --> B
    T --> Y
    D --> B
    D --> Y
```

**Pitfall:** if both biomarker and symptoms fall after treatment, the
biomarker may be a mediator, a downstream consequence, or simply another
treatment-responsive readout. All three graphs above predict the same
correlation, so the correlation cannot choose between them.

A
mechanistic trial should predefine target engagement, pathway response, tissue
effect, clinical effect, and an infection or toxicity measure.

## Average benefit can hide opposite effects

Suppose a trial mixes 60 interferon-high patients and 40 fibrosis-dominant
patients, and a drug improves a 10-point activity score by 6 points in the first
group but worsens it by 3 in the second. What does the trial report?

> **Derivation (the average of opposite effects):** The trial's primary
> endpoint is the mean change over everyone, which is the subgroup means
> weighted by subgroup fractions. Writing improvement as negative on this
> hypothetical scale,
>
> $$\Delta_{\text{average}} = 0.6\,(-6) + 0.4\,(+3) = -3.6 + 1.2 = -2.4.$$
>
> A 2.4-point average improvement is the kind of result that gets called modest
> and underpowered. Yet the 60% subgroup gained 6 points — a 60% improvement on
> a 10-point score — and the other 40% were actively harmed. Note also that the
> average alone cannot be inverted: $-2.4$ is equally consistent with everyone
> improving slightly by 2.4 points.

An endotype is
valuable only if defined reproducibly before outcome inspection and validated in a
new cohort. Post hoc subgroup carving can manufacture apparently precise stories.

## Three meanings of "autoantibody positive"

> **Definition (what a positive autoantibody can mean):** it may be
> **pathogenic** (the antibody itself causes injury), **amplifying** (it
> increases antigen uptake and inflammation driven by other effectors), or a
> **witness** (it records a breached tolerance checkpoint without participating
> in injury). These demand different therapeutic conclusions.

Ask whether
purified antibody transfers function, whether removing antibody changes disease,
whether the target is accessible in vivo, and whether titer tracks the relevant
tissue process.
