# Deeper theory: causal estimands and transport

Before collecting data, define the estimand. For a randomized intervention $A$,
the average treatment effect is

$$ATE=\mathbb{E}[Y(1)-Y(0)].$$

$Y(1)$ is the outcome the same study unit would have under intervention and
$Y(0)$ is its outcome under control; only one can be observed for a unit. The
expectation $\mathbb{E}$ averages that contrast over the target population.
That quantity differs from effect among treated patients, per-protocol effect,
or effect in a biomarker-positive subgroup.

**Key idea:** naming the estimand before collecting data prevents a mechanistic
substudy from quietly replacing the clinical question. The subgroup where the
mechanism is cleanest is rarely the population the decision concerns.

## A compact causal diagram

```mermaid
flowchart LR
    U["Host history U"] --> X["Immune state X"]
    U --> Y["Outcome Y"]
    A["Intervention A"] --> X --> Y
    A --> Y
    S["Sampling process S"] --> X
    U --> S
```

**Pitfall:** promoting a mediator. An association between measured state $X$
and outcome $Y$ may reflect host history $U$ (a common cause of both) or
selective sampling $S$ (who ends up with a measurable $X$ at all). Randomizing
$A$ identifies the intervention effect on $Y$, and still does not license "$A$
works *through* $X$": mediation needs stronger assumptions and time-aware
measurement, because $U$ remains unrandomized.

## Transportability

An effect can change with age, prior exposure, HLA, microbiota, disease stage,
site practice, or assay implementation. Report who was studied and test effect
modification prospectively.

**Pitfall:** treating a diverse test set as transportability. Adding one after
model development does nothing if the intervention pathway itself differs between
settings — a vaccine schedule, an assay cutoff, or a standard of care can change
the estimand rather than just the sample.

## Design discipline

Choose one primary endpoint, justify its time, predefine exclusions and missing
data handling, and identify the result that would change the program. Add omics
only when they discriminate competing mechanisms or improve a decision.
