## Deriving the occupancy curve

Where does the hyperbola come from, and what does it assume?

> **Derivation (the occupancy curve):** Start from the equilibrium and the definition of $K_D$:
>
> $$
> K_D = \frac{[\mathrm{P}][\mathrm{L}]}{[\mathrm{PL}]}
> $$
>
> The fraction of protein that is bound is
>
> $$
> \theta = \frac{[\mathrm{PL}]}{[\mathrm{P}] + [\mathrm{PL}]}
> $$
>
> Substitute $[\mathrm{PL}] = [\mathrm{P}][\mathrm{L}]/K_D$ and cancel
> $[\mathrm{P}]$:
>
> $$
> \theta = \frac{[\mathrm{L}]/K_D}{1 + [\mathrm{L}]/K_D} = \frac{[\mathrm{L}]}{K_D + [\mathrm{L}]}
> $$

**Pitfall:** note the assumption hiding in this: $[\mathrm{L}]$ is **free** ligand, not total
ligand. When the target concentration is comparable to $K_D$ — which happens
routinely in tight-binding assays — a substantial fraction of the ligand is
sequestered by the target, free and total diverge, and the naive fit returns a
$K_D$ that is wrong in a systematic direction. The standard fix is the quadratic
"tight binding" equation. The rule of thumb: if your target concentration is not
well below the $K_D$ you are trying to measure, you cannot measure that $K_D$
that way.

## The same hyperbola, three times

Put the occupancy curve next to the Michaelis–Menten rate and the oxygen
saturation $Y$ of a single-site carrier such as myoglobin, where
$p\mathrm{O}_2$ is the oxygen partial pressure and $P_{50}$ the partial
pressure at half saturation:

$$
\theta = \frac{[\mathrm{L}]}{K_D + [\mathrm{L}]}, \qquad
\frac{v}{V_{\max}} = \frac{[\mathrm{S}]}{K_M + [\mathrm{S}]}, \qquad
Y = \frac{p\mathrm{O}_2}{P_{50} + p\mathrm{O}_2}
$$

Binding occupancy, Michaelis–Menten kinetics, and single-site oxygen binding are
the same function. In each case one site is filling up, and the constant in the
denominator is the input value at which it is half full.

They are not, however, the same *quantity*. $K_M$ equals $K_D$ only when
$k_{\text{cat}} \ll k_{\text{off}}$; in general

$$
K_M = \frac{k_{\text{off}} + k_{\text{cat}}}{k_{\text{on}}} \ge K_D
$$

so a fast enzyme has a $K_M$ larger than its true binding constant. Treating
$K_M$ as an affinity is a common and usually harmless approximation that
occasionally matters a great deal.

## When the curve is not a hyperbola

Haemoglobin's oxygen binding is sigmoidal, not hyperbolic, and the Hill equation
describes it:

$$
Y = \frac{[\mathrm{L}]^n}{K^n + [\mathrm{L}]^n}
$$

where $Y$ is the fraction of sites occupied, $K$ the ligand concentration at
half saturation, and $n$ the **Hill coefficient**, with $n \approx 2.8$ for
haemoglobin.

> **Derivation (the Hill equation):** Imagine the extreme of cooperativity: a
> protein with $n$ sites that is either empty or completely full, with nothing
> in between, $\mathrm{P} + n\mathrm{L} \rightleftharpoons \mathrm{PL}_n$. Its
> dissociation constant is $K^n = [\mathrm{P}][\mathrm{L}]^n/[\mathrm{PL}_n]$
> (written as a power so that $K$ has concentration units). The saturated
> fraction is then the occupancy derivation with $[\mathrm{L}]$ replaced by
> $[\mathrm{L}]^n$:
>
> $$
> Y = \frac{[\mathrm{PL}_n]}{[\mathrm{P}] + [\mathrm{PL}_n]} = \frac{[\mathrm{L}]^n/K^n}{1 + [\mathrm{L}]^n/K^n} = \frac{[\mathrm{L}]^n}{K^n + [\mathrm{L}]^n}.
> $$
>
> Real proteins do populate partly filled states, so measured $n$ falls short
> of the number of sites; that is why the equation is used as an empirical fit.

**Pitfall:** the Hill coefficient is not a count of sites — haemoglobin has
four and $n \approx 2.8$ — it is an empirical measure of cooperativity.
$n = 1$ is independent sites; $n > 1$ means binding at one site raises the
affinity of the others; $n < 1$ means the opposite.

The functional point of cooperativity is **switching**. How much must the
ligand concentration rise to take occupancy from 10% to 90%? Solving
$Y = [\mathrm{L}]^n/(K^n + [\mathrm{L}]^n)$ for the ligand gives
$[\mathrm{L}] = K\,(Y/(1-Y))^{1/n}$, so the ratio between 90% and 10% is
$(9/(1/9))^{1/n} = 81^{1/n}$. A hyperbolic binder ($n = 1$) needs an 81-fold
concentration change. At $n = 3$ it needs only $81^{1/3} \approx 4.3$-fold. Biology uses cooperativity wherever a
graded input must produce a near-binary output, which includes most allosteric
regulation and most transcriptional switching.

## Enthalpy and entropy separately

$$
\Delta G = \Delta H - T\Delta S
$$

Isothermal titration calorimetry measures $\Delta H$ directly and gets $\Delta G$
from the fitted $K_D$, so $\Delta S$ comes out by subtraction. Two binders with
identical $\Delta G$ can decompose completely differently:

- **Enthalpy-driven** binding usually means specific hydrogen bonds and
  electrostatics, and it tends to be more selective, because those contacts have
  geometric requirements.
- **Entropy-driven** binding usually means burial of nonpolar surface releasing
  water, and it tends to be less selective, because greasy surfaces resemble one
  another.

The two also trade off against each other in a frustrating way. **Enthalpy–
entropy compensation** is the empirical observation that a modification
improving $\Delta H$ often worsens $\Delta S$ by a similar amount, leaving
$\Delta G$ nearly unchanged. A tighter hydrogen bond rigidifies the complex; the
rigidity costs entropy. Compensation is not a law, and it is partly an artefact
of correlated fitting errors, but it is real enough that "add a hydrogen bond,
gain affinity" is not a reliable design rule.

## The standard state, and why free energies carry a hidden asterisk

$\Delta G^\circ = RT \ln K_D$ uses a standard state of 1 M. Nothing in a cell is
at 1 M. The conversion is exact and the number is well defined, but statements
like "this hydrogen bond is worth 5 kJ/mol" carry an implicit reference
concentration, and comparisons only mean something when the reference is shared.

This is also where the translational entropy cost of bimolecular association —
the 25–40 kJ/mol quoted in the reading — actually lives. That number is
standard-state dependent, and different papers quote quite different values for
the same physics because they choose different conventions. If two sources
disagree by 15 kJ/mol on the cost of bringing two molecules together, check the
standard state before concluding one of them is wrong.
