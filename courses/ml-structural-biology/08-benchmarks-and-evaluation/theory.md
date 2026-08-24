## Why $d_0$ has that particular form

TM-score's normalisation constant

$$d_0(L) = 1.24 \sqrt[3]{L - 15} - 1.8$$

is not arbitrary. It was fitted so that the expected TM-score between two
*randomly related* structures is approximately constant — about 0.17 — regardless
of length.

The reasoning: a globular protein of $L$ residues has radius of gyration scaling
roughly as $L^{1/3}$, since volume is proportional to mass. So the typical
distance between corresponding residues of two unrelated structures of that
length also scales as $L^{1/3}$. Making the score's decay length scale the same
way makes the random baseline flat.

Two consequences:

- **TM-score thresholds are length-independent.** 0.5 means "same fold" at $L=60$
  and at $L=600$. No other common metric has this property.
- **$d_0$ is small for short proteins.** At $L = 50$, $d_0 \approx 2.3$ Å; at
  $L = 500$, $d_0 \approx 7.9$ Å. Short proteins are graded much more strictly in
  absolute terms, which is correct — being 4 Å off in a 50-residue protein means
  something quite different from being 4 Å off in a 500-residue one.

## lDDT, computed by hand

Worth walking through once, because the definition is easy to misremember.

Take a reference structure and a model. For the reference:

1. Enumerate all atom pairs $(a, b)$ with $d^{\text{ref}}_{ab} < R_0 = 15$ Å,
   excluding pairs within the same residue. Call this set $\mathcal{P}$, with
   $|\mathcal{P}| = M$.
2. For each threshold $t \in \{0.5, 1, 2, 4\}$ Å, count the pairs with
   $\left| d^{\text{model}}_{ab} - d^{\text{ref}}_{ab} \right| < t$. Call the
   count $C_t$.
3. $\mathrm{lDDT} = \frac{100}{4} \sum_t \frac{C_t}{M}$.

Worked example: $M = 10{,}000$ pairs, with $C_{0.5} = 6{,}000$,
$C_1 = 8{,}000$, $C_2 = 9{,}200$, $C_4 = 9{,}800$. Then

$$\mathrm{lDDT} = \frac{100}{4}\left(0.60 + 0.80 + 0.92 + 0.98\right) = \frac{100 \times 3.30}{4} = 82.5.$$

The per-residue version restricts $\mathcal{P}$ to pairs involving atoms of that
residue, which is what pLDDT predicts.

Three properties fall out of the definition:

- The 15 Å inclusion radius makes it local by construction — no pair further
  apart is ever examined, so a hinge error at 40 Å separation is invisible.
- It requires no alignment, so it works when a model has a different number of
  residues or a different chain order.
- It is bounded and interpretable: 100 is exact, and the four-threshold average
  means the difference between 90 and 95 is genuinely small.

## The saturation problem

Above roughly 90 lDDT or 90 GDT_TS, further improvements compete against the
uncertainty of the reference structure itself.

Consider what a crystallographic reference contains at 2 Å: coordinates with
positional uncertainty of a few tenths of an Ångström in the core and more than
1 Å in flexible loops, side-chain rotamers that may be modelled in the wrong
alternate conformation, and a specific conformation shaped by crystal packing.
Two independent determinations of the same protein by different groups do not
agree at 100 lDDT — the folklore figure is somewhere in the 90s, and it is
folklore: it is widely repeated in this field without a primary measurement
behind it. Treat the direction as solid and the number as unsourced, and if you
need it for an argument, measure it yourself on PDB pairs of the same sequence
from different depositors.

So a paper improving median lDDT from 92 to 93 is reporting a real number that
may or may not correspond to a real improvement in physical accuracy. The honest
tests in that regime are: does the gain concentrate on the hard subset, does it
survive on targets with shallow MSAs, and does it change a downstream outcome
that is measured independently.

This is also why the field's attention moved from single-chain accuracy to
complexes, ligands, ensembles and design after 2021. Those are the regimes where
metrics still have headroom.

## Quantifying leakage: a template experiment

Here is a concrete way to measure how much of a reported number is retrieval.

For each test target, compute the maximum TM-score to any structure in the
training set. Bin the test set by that value. Then plot accuracy against bin:

| Max TM-score to training | Interpretation | Typical AF2-class behaviour |
|---|---|---|
| $> 0.9$ | Near-identical structure seen | Very high accuracy |
| 0.7–0.9 | Same fold, clear homolog | High accuracy |
| 0.5–0.7 | Same fold, distant | Good |
| $< 0.5$ | No structural homolog in training | The honest generalisation test |

The bottom row is usually a small fraction of any test set — often under 10% —
and it is where methods separate. When a paper reports a single average across
all bins, that average is dominated by the easy bins.

A related check for cofolding models: compute similarity of the *binding site*
rather than the whole protein, since a novel protein with a familiar pocket is
an easy case dressed up as a hard one.

## What CASP measures that CAMEO does not

Both are useful; they measure different things.

| | CASP | CAMEO |
|---|---|---|
| Blindness | Strong: structures unreleased at prediction time | Weaker: targets are pre-release PDB entries with a short window |
| Cadence | Biennial | Continuous, weekly |
| Sample size | Tens of targets per category | Thousands per year |
| Difficulty | Deliberately includes hard free-modelling targets | Reflects whatever was deposited |
| Human involvement | Human-expert groups compete alongside servers | Servers only |
| Assessment | Independent assessors choose metrics after the fact | Automated, fixed metrics |

CASP's small sample size is a real statistical limitation — differences of a few
GDT points between mid-ranked groups are frequently not significant. Its value is
that the hard cases are deliberately included and the blindness is airtight.
CAMEO's value is the sample size and the ability to see trends over time.

For the seminar, the pairing to remember is that **CASP tells you about the
frontier and CAMEO tells you about the typical case**, and a method can look very
different in the two.

## A note on wet-lab validation as a metric

For design papers (modules 15–17), computational metrics are not the endpoint,
and a distinct set of numbers appears: experimental success rate, measured
binding affinity ($K_D$), expression and solubility yield, thermal stability
($T_m$).

The quantity that matters is the **success rate per designed sequence tested**,
and the trap is that it is reported after an unstated filtering pipeline. "One in
three designs bound" means something entirely different depending on whether
those designs were the top 3 out of $10^6$ generated candidates after in-silico
filtering, or 3 arbitrary outputs. Both are legitimate; only one supports the
claim that the generative model is good.

The number to look for is therefore the full funnel: candidates generated,
candidates passing filters, candidates ordered, candidates tested, candidates
that worked. Papers that give the whole funnel are doing it right, and module 16
returns to this.
