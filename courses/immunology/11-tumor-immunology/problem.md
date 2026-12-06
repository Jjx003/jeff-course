# Tumor immunology: locate the broken step

Cancer immunotherapy works when a recognizable target, a competent immune clone,
and physical access coincide. Tumors can defeat any of those conditions, and
treatment applies selection pressure to a heterogeneous population.

This module reuses the vaccine design chain under adversarial conditions. Antigen
must be generated and presented, clones must be primed and reach tissue, and
recognition must produce killing. Unlike a vaccine target, however, the tumor is
heterogeneous, evolving, and partly protected by normal tolerance mechanisms.

![Tumor resistance mechanisms occupy different stages of the cancer-immunity cycle](/courses/immunology/im11-resistance-map.svg)

*Tumor resistance can occur at antigen generation, presentation, T-cell priming,
trafficking, entry, recognition, or killing. Locate the failed step before adding
therapy; extra activation cannot repair complete target or HLA loss.*

## Learning objectives

- localize resistance to antigen, presentation, priming, trafficking, or killing;
- distinguish primary, adaptive, and acquired resistance;
- compare CTLA-4 and PD-1/PD-L1 blockade by biological context;
- interpret clonality, spatial biomarkers, and survival endpoints;
- connect immune-related adverse events to the intended mechanism.

## A cycle with testable breakpoints

```mermaid
flowchart LR
    A["Tumor-cell death"] --> B["Antigen capture"] --> C["T-cell priming"]
    C --> D["Trafficking"] --> E["Tumor entry"] --> F["Recognition and killing"]
    F --> A
```

**Key idea:** a high mutation count helps only if a mutation is clonal,
expressed, processed, bound by the patient's HLA, displayed, and recognized by an
available TCR. Each verb is a distinct assay and a distinct failure mode, and
the chain is conjunctive — the weakest link sets the result, so a tumour with
thousands of mutations and no functioning presentation machinery is invisible.

## Immunoediting as evolution

During elimination, susceptible cells are removed. During equilibrium, immune
pressure constrains growth while variants compete. Escape occurs when variants
with antigen loss, presentation defects, interferon-pathway changes, suppressive
ecology, or inaccessible geography expand.

This is the expansion-and-contraction model from immune memory applied to tumor
subclones. Treatment changes the net growth rate of each population rather than
changing every cell equally.

Suppose clone A begins at 99% of the tumour and grows by a factor of 0.7 per
generation under therapy, while resistant clone B begins at 1% and grows by 1.1.
How fast does the composition flip?

> **Derivation (selection on two subclones):** Track the ratio
> $r_g = N_B/N_A$ after $g$ generations. Each generation multiplies $N_B$ by 1.1
> and $N_A$ by 0.7, so the ratio is multiplied by the *relative* fitness
>
> $$\frac{1.1}{0.7}=1.571 \quad\text{per generation},\qquad r_g = r_0\,(1.571)^g.$$
>
> Starting composition 1% against 99% means $r_0 = 1/99 = 0.0101$. After ten
> generations $(1.571)^{10} = 91.8$, so $r_{10} = 0.0101 \times 91.8 = 0.927$ —
> clone B is now $0.927/(1+0.927) = 48\%$ of the tumour, from 1%. Meanwhile the
> tumour as a whole has *shrunk* for most of that period, because A still
> dominates and A is dying: the patient's scan improves while the composition
> silently inverts.

A rare pre-existing clone can therefore look like a new resistance mechanism
unless pretreatment sampling is deep enough to have seen it at 1%.

## Checkpoints act in different contexts

CTLA-4 regulates costimulatory competition and priming, including regulatory
circuits. PD-1 restrains chronically stimulated cells in tissues. Blocking either
does not invent a useful clone or restore missing HLA. It changes thresholds in
the activation-balance model introduced in innate immunity and revisited in
tolerance.

**Pitfall:** treating exhaustion as fatigue. It is a structured
differentiation program: progenitor-like exhausted cells retain proliferative
potential and are the ones checkpoint blockade can recruit, while terminal
states may be unrescuable. A bulk "exhaustion score" averages the two and so
cannot predict response.

![H&E histology of colorectal carcinoma with small dark lymphocytes positioned between larger tumor cells](/courses/immunology/tumor-til-histology.jpg)

*H&E of colorectal adenocarcinoma with small dark lymphocytes among malignant
glands. H&E shows the density and location of tumor-infiltrating lymphocytes,
but not their CD4/CD8 phenotype, specificity, or function.*

## Spatial phenotype changes the combination

| Phenotype | Observation | First question | Plausible intervention logic |
|---|---|---|---|
| inflamed | T cells contact tumor cells | are they restrained or target-blind? | checkpoint release or target restoration |
| excluded | T cells stop at stroma/margin | vessel, fibroblast, chemokine, or matrix barrier? | normalize access plus immune activation |
| desert | few relevant T cells | absent antigen, priming, or recruitment? | vaccination, innate priming, or cell therapy |

**Key idea:** combination logic must name the bottleneck the second drug
repairs. Adding another activating drug to an antigen-presentation-null tumour
raises toxicity without repairing recognition — the three rows above are three
different broken steps, and only the first is a threshold problem.

## Biomarkers and trial reading

PD-L1 staining, mismatch-repair status, mutation burden, interferon signatures,
T-cell infiltration, and clonal neoantigens can enrich response in particular
settings. Every claim needs the assay, threshold, tumor type, therapy, sampling
time, and validation cohort.

Overall response rate, duration of response, progression-free survival, overall
survival, and quality of life are not interchangeable. Immunotherapy curves can
show delayed separation or a long-responder tail, so a single hazard ratio may
hide clinically important non-proportional effects.

## Mechanism-linked toxicity

Checkpoint blockade can lower tolerance thresholds in gut, skin, endocrine
organs, liver, lung, heart, and other tissues.

**Key idea:** efficacy and toxicity come from the same biology. Checkpoint
blockade lowers an activation threshold everywhere, not only at the tumour, so
immune-related adverse events are the mechanism working in the wrong tissue
rather than an unrelated side effect. That does not license the converse
inference: more toxicity does not reliably mean more antitumor benefit.

## Tumor board exercise

A patient has a mixed response: lung lesions shrink, one liver lesion grows.
Build a biopsy plan that can distinguish antigen loss, beta-2-microglobulin or
HLA loss, interferon defects, clonal replacement, T-cell exclusion, and myeloid
suppression. For each proposed combination, state the repaired step, required
biomarker, and added toxicity. A defensible answer may recommend local treatment
for one resistant site rather than systemic escalation.

## Recap

- Resistance must be localized before a combination is chosen.
- Clonality and space can matter more than a bulk average.
- Checkpoint blockade changes thresholds; it cannot replace absent recognition.
- Toxicity and efficacy arise from the same regulatory biology.
- Tumor escape can be read as failure of a familiar immune step rather than as
  one undifferentiated state called immunosuppression.
