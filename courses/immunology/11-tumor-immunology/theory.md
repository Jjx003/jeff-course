# Deeper theory: competing clones and survival curves

For sensitive and resistant populations,

$$N_s(t)=N_s(0)e^{r_s t},\qquad N_r(t)=N_r(0)e^{r_r t}.$$

$N_s(t)$ and $N_r(t)$ are the sensitive and resistant cell counts at time $t$;
$N_s(0)$ and $N_r(0)$ are their starting counts; and $r_s$ and $r_r$ are their
net per-capita growth rates under the current treatment. Under treatment, $r_s$
may become negative while $r_r$ remains positive, so the measured tumour first
shrinks and then regrows. When?

> **Derivation (time to regrowth):** The total is $N(t)=N_s(0)e^{r_st}+N_r(0)e^{r_rt}$,
> and the nadir occurs where $dN/dt=0$:
>
> $$r_sN_s(0)e^{r_st} + r_rN_r(0)e^{r_rt}=0 \implies t^{*}=\frac{1}{r_r-r_s}\ln\!\left(\frac{-r_sN_s(0)}{r_rN_r(0)}\right).$$
>
> Take $r_s=-0.35$ and $r_r=+0.10$ per week with the resistant clone at 1% of
> the tumour, so $N_s(0)/N_r(0)=99$. Then
> $t^{*} = \ln(0.35\times99/0.10)/0.45 = \ln(346.5)/0.45 = 5.85/0.45 \approx 13$
> weeks. Drop the resistant clone to 0.1% and $t^{*}$ rises only to
> $\ln(3496)/0.45 = 8.16/0.45 \approx 18$ weeks: a tenfold rarer clone buys about five extra
> weeks, because the delay grows with the *logarithm* of the frequency while the
> regrowth rate sets the slope.

Longitudinal tissue or circulating-DNA measurements can help distinguish
selection of a pre-existing branch from a newly acquired alteration.

## Clonal neoantigens

**Key idea:** a useful target must be expressed and presented across *most*
malignant cells. A subclonal target can produce a dramatic initial response
while leaving a ready reservoir, so clonality is a property of the target, not
of the immune response. "Neoantigen quality" is a chain of uncertain
probabilities, not an HLA-binding score alone.

## Why medians can mislead

**Pitfall:** judging immunotherapy by the median. If a minority has durable
benefit, the median survival can move barely at all while the tail changes
substantially — and a single hazard ratio assumes proportional hazards, which a
delayed-separation or long-tail curve violates.

Inspect numbers at risk, landmark survival,
restricted mean survival time, subsequent therapies, and whether proportional
hazards is plausible.
