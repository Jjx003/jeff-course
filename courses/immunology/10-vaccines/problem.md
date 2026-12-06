# Vaccines: engineering protection in time and space

A vaccine is a product specification for an immune response. It chooses what is
shown, where it is shown, how long it persists, which innate sensors see it, and
when the learner encounters it again.

**Key idea:** the useful question is therefore not "which platform is best?"
but "best for which pathogen, endpoint, population, and delivery system?" Every
section below is a different column of that specification.

Vaccination is the constructive use of the first half of the course. It chooses
the antigen and innate context, routes material through the right compartment,
recruits B- and T-cell help, and leaves durable products. Immunodeficiency and
immune aging define populations in which one or more of those handoffs may fail.

![Vaccine design connects product choices to distinct clinical endpoints](/courses/immunology/im10-vaccine-design-map.svg)

*Vaccine design starts with the pathogen and the outcome to prevent. Infection,
symptomatic disease, severe disease, and transmission are different endpoints
and may require different immune responses.*

## Learning objectives

- turn pathogen biology into a target product profile;
- compare platforms using expression, localization, manufacturability, and risk;
- distinguish a correlate from a validated surrogate endpoint;
- interpret efficacy, absolute risk reduction, waning, and indirect protection;
- choose assays that match the intended site and timing of protection.

## Start with the failure you must prevent

Sterilizing immunity, prevention of symptomatic disease, prevention of severe
disease, and reduction of transmission are different endpoints. A fast
respiratory infection may require antibody already present at a mucosal surface;
memory recalled over several days may still protect the lung from severe disease
without preventing an upper-airway infection. A toxin-mediated disease can be
prevented by circulating neutralizing antibody even if bacterial colonization
still occurs.

| Design decision | Respiratory virus with antigenic drift | Stable bacterial toxin |
|---|---|---|
| principal target | conserved and circulating surface epitopes | toxin neutralization epitopes |
| desired location | nasal mucosa plus systemic backup | serum and interstitial fluid |
| update pressure | high | low |
| useful primary endpoint | symptomatic, strain-confirmed disease | clinical disease |
| likely correlate candidate | variant-specific neutralization plus mucosal IgA | serum antitoxin concentration |

![Negative-stain transmission electron micrograph of influenza A virions with variable rounded and elongated shapes](/courses/immunology/vaccines-influenza-tem.jpg)

*Negative-stain electron micrograph of influenza A. The enveloped virions vary
in shape and carry surface glycoproteins targeted by neutralizing antibodies;
the image does not show antigenic drift or vaccine strain match.*

## Platform is a bundle of constraints

Live attenuated products can reproduce infection-like localization and antigen
persistence, but raise stability and immunocompromised-host concerns. Protein
subunits give tight compositional control but depend heavily on antigen
conformation, delivery, and adjuvant. Viral vectors express antigen inside cells
but can be limited by anti-vector immunity. mRNA supports rapid sequence changes
and transient in-situ expression, while formulation, cold chain, dose, and innate
reactogenicity remain part of the product.

**Key idea:** conjugate vaccines show what mechanism-led design buys. Coupling
a polysaccharide to a carrier protein gives the B cell a peptide it can present
on MHC II, which converts a largely T-independent response into one with T-cell
help, class switching, affinity maturation, and memory — exactly the linked
recognition of module 3, used deliberately.

## Adjuvants are instructions, not volume knobs

An adjuvant claim should name a causal chain: sensor or tissue perturbation,
antigen-presenting-cell state, helper program, and desired effector output.

**Pitfall:** treating an adjuvant as a volume knob. More inflammation can
increase reactogenicity or disrupt germinal-center quality, so the design
problem is signal *selection* and dose, not maximal activation.

```mermaid
flowchart LR
    A["Formulation and route"] --> B["Innate sensing and antigen persistence"]
    B --> C["APC migration and T-cell help"]
    C --> D["Germinal-center selection"]
    D --> E["Plasma cells, memory B cells, T cells"]
    E --> F["Protection at a named tissue and time"]
    F -. "breakthrough data" .-> A
```

## Correlates: prediction is not substitution

A correlate of risk is associated with outcome. A mechanistic correlate lies on
a protective pathway. A surrogate endpoint is strong enough that changing it
can substitute for a clinical endpoint in a defined use. Portability must be
earned across variants, ages, platforms, and time since vaccination.

**Worked interpretation.** In a trial, disease occurs in 20 of 10,000 vaccine
recipients and 100 of 10,000 controls. What is the efficacy, and what does it
leave out?

> **Derivation (efficacy, absolute benefit, and number needed to vaccinate):**
> Vaccine efficacy against the named endpoint over the trial's follow-up is one
> minus the risk ratio:
>
> $$VE = 1 - \frac{20/10{,}000}{100/10{,}000} = 1 - \frac{0.002}{0.010} = 0.80.$$
>
> The absolute risk reduction is the difference, not the ratio:
> $0.010-0.002=0.008$, or 0.8 percentage points. Its reciprocal is the number
> needed to vaccinate, $1/0.008=125$ people to prevent one case over this
> follow-up.
>
> Now hold $VE$ fixed and move the baseline risk. In a population with a risk of
> 0.1% instead of 1%, the same 80% efficacy gives
> $ARR = 0.0010-0.0002 = 0.0008$ and $1/0.0008 = 1{,}250$ people per case
> prevented — a tenfold worse deal from an identical vaccine. All three numbers
> are correct; $VE$ travels between populations, absolute benefit does not.

## Population protection is conditional

For homogeneous mixing and durable, complete immunity, the immune fraction at
which transmission stops growing is

$$p_c=1-\frac{1}{R_0}.$$

Here $R_0$ is the average number of secondary infections caused by one infected
person in a fully susceptible population under the model's conditions, and $p_c$
is the immune fraction at that simple transmission threshold. (This $R_0$ is
unrelated to the complement branching ratio used in module 2.) Where does the
threshold come from, and what coverage does it demand of an imperfect vaccine?

> **Derivation (herd-immunity threshold and required coverage):** If a fraction
> $p$ of contacts are immune, only $1-p$ of an infected person's $R_0$ contacts
> can be infected, so the effective reproduction number is
> $R_e = R_0(1-p)$. Transmission stops growing when $R_e \le 1$:
>
> $$R_0(1-p)\le 1 \iff p \ge 1-\frac{1}{R_0} \equiv p_c.$$
>
> For $R_0=4$, $p_c = 1-0.25 = 0.75$. But vaccinating someone does not reliably
> make them immune: if effectiveness against acquisition or onward transmission
> is $VE_T = 0.80$, then coverage $c$ produces an immune fraction $c \times VE_T$,
> so the crude requirement is
>
> $$c \ge \frac{p_c}{VE_T} = \frac{0.75}{0.80} = 93.75\%.$$
>
> The arithmetic is unforgiving at high $R_0$. Measles is the standard example:
> at the frequently quoted $R_0$ of 15 (a 2017 systematic review found published
> estimates far more variable than the often-cited 12-18 range, and
> setting-dependent), $p_c = 1-1/15 = 93.3\%$, which at $VE_T = 0.95$ demands
> $0.933/0.95 = 98.2\%$ coverage. Had $VE_T$ been 0.90 instead, the quotient
> would be 1.04: above 100%, meaning vaccination alone could not reach the
> threshold at all.

![Two panels: the herd-immunity threshold rising steeply with R0 and flattening near 90 percent, with R0 of 4 marked at 75 percent and R0 of 15 at 93 percent; and the coverage required once vaccine effectiveness is imperfect, where the 80 percent and 60 percent effectiveness curves cross 100 percent coverage at modest R0](/courses/immunology/im10-herd-coverage.svg)

*The threshold is only half the calculation. Dividing it by what the vaccine
delivers against transmission is what turns it into a coverage target, and that
target can exceed 100%.*

Clustering, waning, age structure, dose delays, and immune escape can all make
this calculation optimistic.

## Product decision: a practical target profile

For a next-generation respiratory vaccine, specify before choosing a platform:

1. population and contraindications;
2. primary endpoint and follow-up window;
3. antigen breadth and update rule;
4. route, dose count, storage, and cost ceiling;
5. systemic and mucosal immune readouts;
6. common-reactogenicity and rare-safety surveillance;
7. a result that would stop development.

The frontier is not simply newer delivery. It includes conserved-epitope and
mosaic antigens, mucosal delivery, longer-lived germinal-center support, better
vaccines for older or immunocompromised people, and trial designs that measure
transmission and durability rather than peak serum titer alone.

## Recap

- Begin with the clinical failure and anatomical site, not the platform.
- Relative efficacy and absolute benefit must be interpreted together.
- A biomarker becomes a surrogate only in a defined context with validation.
- Route, schedule, storage, and population are biological design variables.
- A vaccine succeeds by coordinating recognition, context, compartment, time,
  and control, not by maximizing one assay value.
