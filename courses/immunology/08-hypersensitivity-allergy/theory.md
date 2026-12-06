# Deeper theory: thresholds, complexes, and desensitization

## Immune-complex disease has a concentration window

Large complexes formed near antibody excess are often cleared efficiently. Very
small complexes formed in antigen excess can persist and deposit.

**Key idea:** the dangerous region is a *window*, not a direction. "More
antibody means more disease" fails at both ends: too little antibody makes no
complexes, too much makes large ones that the liver and spleen strip out.
Stoichiometry, clearance, complement, vascular permeability, and local
filtration decide where the window sits.

```mermaid
flowchart LR
    A[Soluble antigen] --> C[Circulating complexes]
    B[IgG or IgM] --> C
    C --> S{Size and clearance}
    S -->|rapidly cleared| L[Liver and spleen removal]
    S -->|persistent| D[Deposition in vessel, glomerulus, joint]
    D --> K[Complement activation]
    K --> N[Neutrophil recruitment]
    N --> I[Collateral tissue injury]
```

## Desensitization and durable tolerance are not synonyms

Rapid drug desensitization can create a temporary hyporesponsive state that
requires uninterrupted exposure; stopping the drug may allow reactivity to return.
Allergen immunotherapy unfolds over longer periods and may change blocking IgG,
mast-cell thresholds, T-cell programs, and regulatory responses. Outcomes vary by
allergen, route, duration, and patient.

**Pitfall:** reading a raised challenge threshold as tolerance. An experiment
showing a higher threshold next week demonstrates desensitization only. Durable
tolerance requires persistence after a substantial period with no exposure and
no treatment — the same drug-free-interval standard as the transplant evidence
in module 6.

## Diagnostic likelihood ratios

For sensitivity $Se$ and specificity $Sp$:

$$LR^+ = \frac{Se}{1-Sp}, \qquad LR^- = \frac{1-Se}{Sp}.$$

Sensitivity $Se$ is the probability of a positive result among affected people;
specificity $Sp$ is the probability of a negative result among unaffected people.
$LR^+$ describes how much a positive result changes the odds, and $LR^-$ does the
same for a negative result. Why is multiplying *odds* the natural operation?

> **Derivation (odds form of Bayes's rule):** For disease $D$ and a positive
> test $+$, Bayes's rule applied to both hypotheses and divided gives
>
> $$\frac{P(D\mid+)}{P(\bar D\mid+)} = \frac{P(+\mid D)}{P(+\mid \bar D)} \times \frac{P(D)}{P(\bar D)},$$
>
> because the shared $P(+)$ cancels. The first factor is exactly
> $Se/(1-Sp) = LR^+$. So posterior odds = $LR^+ \times$ prior odds.
>
> Run the food-IgE numbers from the main article: $Se=0.90$, $Sp=0.80$, so
> $LR^+ = 0.90/0.20 = 4.5$ and $LR^- = 0.10/0.80 = 0.125$. A 5% pretest
> probability is prior odds $0.05/0.95 = 0.0526$; a positive test gives
> posterior odds $4.5\times0.0526 = 0.237$, which is a probability of
> $0.237/1.237 = 19\%$ — the PPV computed by counting. A negative test gives
> odds $0.125\times0.0526 = 0.00658$, or 0.65%. And the same $LR^+=4.5$ applied
> to a 50% pretest probability (odds 1) yields odds 4.5, or 82%: one number
> describes the test, and the history supplies the rest.

This forces the test result to modify a clinical history rather than replace it.
