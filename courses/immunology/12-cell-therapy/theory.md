# Deeper theory: activation windows and logic gates

A simple Hill model describes activation versus antigen density $A$:

$$R(A)=R_{max}\frac{A^n}{K_A^n+A^n}.$$

$R(A)$ is the measured response at antigen density $A$, $R_{max}$ is the response
ceiling in that assay, $K_A$ is the density producing half-maximal response, and
$n$ controls steepness. This has the same saturating shape as antibody occupancy,
but it summarizes a whole-cell response rather than a single binding equilibrium.
What does changing $K_A$ or $n$ do to the safety window?

> **Derivation (why steepness buys the window):** Invert the Hill function to
> find the fold-change in antigen density between two response levels. From
> $R/R_{max}=A^n/(K_A^n+A^n)$,
>
> $$\frac{A_{90}}{A_{10}} = \left(\frac{0.9/0.1}{0.1/0.9}\right)^{1/n} = 81^{1/n}.$$
>
> With $n=1$ the response needs an 81-fold density difference to go from 10% to
> 90% — far wider than the gap between dim tumour and dim healthy tissue. With
> $n=2$ it is $\sqrt{81}=9$-fold, and with $n=4$ only $81^{1/4}=3$-fold. So
> lowering $K_A$ slides the window along the density axis, while raising $n$
> narrows it, and only the second can separate two populations that differ by a
> few fold.

**Key idea:** the useful window lies between the healthy-cell and disease-cell
antigen *distributions*, not between "negative" and "positive."

## Logic is analog in cells

An AND gate may require signals $S_1$ and $S_2$, but leak, unequal expression,
and tissue-dependent density blur Boolean behavior. Test a matrix of both antigen
densities, including primary healthy cells. An OR gate reduces single-antigen
escape but broadens collateral-target possibilities.

## Expansion is a confounded biomarker

**Pitfall:** reading peak CAR copy number as product potency. Antigen burden
drives both expansion and clinical risk, so burden is a common cause of the
biomarker and the outcome; the association survives even if the two products
being compared are identical.

To infer product potency, adjust for
baseline burden and conditioning, and compare functional state, not copies alone.

## Evidence progression

Case series can reveal large effects and uncommon hazards, but comparative claims
need prospective enrollment, standardized remission definitions, controls, long
follow-up, and registries capable of finding late malignancy, infection, and
reproductive outcomes.
