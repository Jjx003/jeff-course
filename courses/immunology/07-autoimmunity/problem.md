# Autoimmunity is a loop, not a switch

A 24-year-old arrives with pleuritic chest pain, swollen fingers, proteinuria,
and fatigue. Her antinuclear antibody is positive, anti-double-stranded DNA is
high, and serum C3 is low. A positive antibody does not yet explain nephritis.
The mechanistic story must connect failed clearance, adaptive recognition,
immune complexes, complement activation, and a kidney that filters plasma.

This is peripheral tolerance failure viewed as a time-dependent tissue loop.
Module 6 supplied the missing brakes; modules 2 through 5 supply the complement,
antibody, T-cell, trafficking, and memory mechanisms that can keep injury going
after an initiating trigger disappears.

## What you should be able to explain

- separate susceptibility, initiation, amplification, and organ injury;
- distinguish mimicry, epitope spreading, bystander activation, and neoepitopes;
- use treatment perturbations as evidence without confusing response with proof;
- interpret an autoantibody as cause, participant, predictor, or witness;
- explain why patients with the same diagnosis can require different therapies.

## Follow the causal loop

```mermaid
flowchart TD
    G[Susceptibility: HLA and regulatory variants] --> B[Altered immune threshold]
    E[Infection, smoke, UV, barrier injury] --> D[Cell damage or modified antigen]
    B --> T[Autoreactive T- and B-cell survival]
    D --> T
    T --> F[Autoantibody, cytokine, cytotoxicity]
    F --> O[Organ injury]
    O --> R[More self antigen and innate danger]
    R --> T
    M[Regulation and tissue repair] -. restrain .-> T
    M -. restrain .-> O
```

**Key idea:** a trigger can disappear while the loop continues. Injury
releases more self antigen and more innate danger signals, which feed the
autoreactive cells that caused the injury. That is why proving an infection
preceded disease is not the same as proving persistent infection now drives it —
and why therapy aimed at the original trigger can be useless.

## Four routes that should not be collapsed

| Mechanism | Defining claim | Strong evidence | Weak shortcut |
|---|---|---|---|
| molecular mimicry | one receptor recognizes microbial and self epitopes | cloned receptor binds both and transfers relevant function | sequence resemblance |
| epitope spreading | the response broadens after tissue damage | longitudinal appearance of new specificities after initial injury | many antibodies at one late time point |
| bystander activation | inflammatory context activates nearby autoreactive cells | activation without cross-reactive antigen recognition | inflammation happened nearby |
| neoepitope formation | modification creates a newly recognized self determinant | modification-dependent binding and presentation | modified protein exists in diseased tissue |

In rheumatoid arthritis, citrullination — the post-translational conversion of
arginine to citrulline, which removes a positive charge — is mechanistically
interesting because it changes peptide chemistry, and so changes both MHC
binding and receptor recognition.

**Pitfall:** finding the modified protein in diseased tissue proves only that
the modification happens there. The chain must also include presentation,
receptor recognition, and pathogenic consequence; each of the four mechanisms
above has a "weak shortcut" column for exactly this reason.

## Four patients, four network architectures

| Disease | Early clue | Major adaptive role | Amplifier | Organ bottleneck |
|---|---|---|---|---|
| lupus | nuclear autoantibodies, photosensitivity | B-cell antibody and presentation; T-cell help | nucleic-acid sensing, type I interferon, immune complexes | glomerular deposition and local inflammation |
| rheumatoid arthritis | inflammatory small-joint synovitis | T cells and B cells recognizing modified self | macrophage cytokines, fibroblast persistence | pannus, cartilage loss, osteoclast activation |
| multiple sclerosis | neurologic episodes separated in time or space | T-cell entry and B-cell antigen presentation/organization | CNS-compartmentalized inflammation | demyelination plus irreversible axonal injury |
| type 1 diabetes | multiple islet autoantibodies before hyperglycemia | T-cell-mediated beta-cell attack with B-cell participation | epitope spreading and local inflammation | finite beta-cell reserve |

### Lupus: why complement can be low

Immune complexes containing nuclear antigen and antibody circulate and lodge in
vascular beds. Complement activation recruits inflammation and consumes
components, so low C3/C4 can accompany active immune-complex disease. Yet inherited
deficiency of early classical components can itself predispose to lupus by
impairing debris clearance.

**Pitfall:** "low complement" is not one finding. In active disease it is a
*consequence* (consumption by complexes); in C1q, C2, or C4 deficiency it is a
*cause* (failed clearance of nuclear debris). Timing and genotype, not the
number, tell you which you are looking at.

![Direct immunofluorescence of skin from a patient with lupus showing a bright band at the epidermal basement membrane and nuclear staining](/courses/immunology/autoimmunity-lupus-band.jpg)

*Direct immunofluorescence of skin showing IgG along the dermal-epidermal
junction: a positive lupus band. The result supports immune-complex deposition,
but depends on the biopsy site and does not diagnose lupus nephritis.*

### Rheumatoid arthritis: the target tissue becomes an organ

The inflamed synovium contains macrophages, lymphocytes, endothelial changes, and
fibroblast states that can persistently produce cytokines and matrix-degrading
enzymes. Anti-TNF success demonstrates that TNF is an important amplifier in many
patients. Nonresponse demonstrates that it is not the sole architecture.

### Multiple sclerosis: what B-cell depletion taught us

Anti-CD20 therapy can markedly reduce new inflammatory lesions even though it
does not directly remove most long-lived plasma cells. This result weakens a story
in which soluble antibody is the only B-cell contribution and supports roles in
antigen presentation, cytokine production, and lymphoid organization.

![Axial double-inversion-recovery brain MRI showing cortical and juxtacortical multiple-sclerosis lesions marked by circles and arrows](/courses/immunology/autoimmunity-ms-dir-mri.jpg)

*Axial double-inversion-recovery MRI in multiple sclerosis. Circles mark cortical
and juxtacortical lesions; arrows indicate additional lesions found on a companion
sequence. MRI distribution supports the diagnosis but must be combined with time
course and exclusion of mimics.*

### Type 1 diabetes: two clocks are running

**Key idea:** immune activity and beta-cell reserve are different state
variables, and clinical benefit needs both. A therapy can slow the attack yet
fail if too little functional mass remains; cell replacement without immune
control places new beta cells into the same hostile environment. This is why
trial timing — screening on autoantibodies before hyperglycemia — matters as
much as the drug.

## A biomarker is not a mechanism

Imagine an autoantibody assay with 90% sensitivity (the fraction of true cases
it calls positive) and 90% specificity (the fraction of healthy people it calls
negative), used in a population where disease prevalence is 1%. A patient tests
positive. How likely is disease?

> **Derivation (positive predictive value):** Take 10,000 tested people. At 1%
> prevalence, 100 have the disease and 9,900 do not. Sensitivity 90% gives
> $0.90 \times 100 = 90$ true positives. Specificity 90% means a 10%
> false-positive rate, giving $0.10 \times 9{,}900 = 990$ false positives. The
> positive predictive value is the fraction of positives that are true:
>
> $$\text{PPV} = \frac{90}{90+990} = \frac{90}{1080} \approx 8.3\%.$$
>
> In general, with sensitivity $s$, specificity $p$, and prevalence $\pi$,
>
> $$\text{PPV}=\frac{s\pi}{s\pi+(1-p)(1-\pi)}.$$
>
> Move the same test into a clinic where 30% of those tested have the disease
> and the arithmetic changes completely:
> $0.9\times0.3 = 0.27$ against $0.1\times0.7 = 0.07$, so
> $\text{PPV} = 0.27/0.34 \approx 79\%$. Nothing about the assay changed; only
> the population did.

Pretest probability changes interpretation even when assay performance does not.

This begins a diagnostic thread that continues in allergy and immunodeficiency:
sensitivity and specificity describe a test, but positive and negative predictive
values also depend on how common the condition is in the tested population.

## Audit the mimicry claim

Claim: "Virus X causes disease Y through molecular mimicry." Build an evidence
ladder:

1. exposure precedes disease more often than expected;
2. a receptor cloned from the patient binds both viral and self antigen;
3. structural or mutational work maps the shared recognition features;
4. perturbing that receptor or epitope changes disease in a relevant model;
5. the mechanism is detectable before extensive tissue damage.

At every rung, test alternatives: shared genetics, surveillance bias, tissue
damage exposing antigens, nonspecific cytokine activation, or treatment effects.

## Treatment as a perturbation experiment

| Intervention | Immediate mechanistic prediction | Result that challenges the story |
|---|---|---|
| B-cell depletion | fewer antigen-presenting/cytokine-organizing B cells | disease persists despite deep tissue depletion |
| cytokine blockade | downstream inflammatory program falls quickly | target engagement occurs but tissue program is unchanged |
| lymphocyte trafficking block | fewer new cells enter target organ | progression continues from compartmentalized resident cells |
| immune reset | pathogenic repertoire contracts and rebuilds differently | relapse returns with the same clones and state |

**Key idea:** clinical response says the perturbed node mattered *in the
current loop*. It does not say that node initiated disease, and it does not say
the node is the only amplifier — anti-TNF nonresponse in rheumatoid arthritis
makes both points at once.

## Case conference

Return to the patient with nephritis. Draw three arrows linking anti-DNA antibodies
to kidney injury, then name a test at each arrow: antibody specificity/affinity,
complex formation and complement activation, and renal biopsy localization. Finally,
identify which evidence would change treatment today and which would mainly improve
the causal model.

## Carry forward

Do not use "immune overreaction" as the explanation. Name the recognized target,
dominant effector, injured compartment, feedback that sustains disease, and
control that failed. The hypersensitivity module keeps this discipline but
organizes injury by effector mechanism and timing.
