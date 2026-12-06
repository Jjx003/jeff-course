## The budget, line by line

The free energy change on folding is conventionally decomposed by interaction
type:

$$
\Delta G_{\text{fold}} = \Delta G_{\text{hydrophobic}} + \Delta G_{\text{H-bonds}}
+ \Delta G_{\text{electrostatic}} + \Delta G_{\text{van der Waals}}
- T \Delta S_{\text{conformational}}
$$

Rough magnitudes for a ~100-residue globular protein:

| Term | Sign | kcal/mol | Comment |
|---|---|---|---|
| Hydrophobic | favourable | $-50$ to $-100$ | The dominant driver |
| Hydrogen bonds, net | small favourable | $-5$ to $-15$ | Each worth 0.5–1.5, but the unfolded chain was hydrogen-bonded to water already |
| Electrostatics | either way | $\pm 5$ | Salt bridges help a little; like charges repel |
| van der Waals packing | small favourable | $-5$ to $-10$ | Tight core packing |
| Conformational entropy | unfavourable | $+50$ to $+100$ | The folded chain is far more ordered |
| **Total** | **favourable** | **$-5$ to $-15$** | Always close to zero |

> **Key idea:** Nothing in that table is small except the answer. Two quantities
> around $\pm 80\ \text{kcal/mol}$ cancel to leave ten. Every question about
> protein stability — why a point mutation matters, why thermophile proteins are
> only slightly different, why design is hard — is a question about a small
> difference of large numbers.

## Why evolution settled on marginal

Two explanations, and both are probably true.

**Cells need to recycle.** Regulated protein turnover through the proteasome is
how a cell changes what it is doing. A protein stabilised at
$-100\ \text{kcal/mol}$ would be impossible to unfold and degrade on demand.

**Marginal stability is evolvable.** A typical missense mutation shifts
$\Delta G_{\text{fold}}$ by about $\pm 1\ \text{kcal/mol}$. Against a wild type at
$-10$, most mutations leave the protein folded and a minority push it over the
edge. That softness is what lets a protein family wander through sequence space
without losing function — and it is exactly the property the g-DPO method in
module 22 exploits when it assumes most proposed mutants will at least still fold.

## Levinthal, and how the funnel answers him

Cyrus Levinthal's 1968 argument: give each residue roughly three accessible
backbone conformations, and a 100-residue chain has about
$3^{100} \approx 5 \times 10^{47}$ of them. Sampling at $10^{13}$ per second,
exhaustive search takes vastly longer than the age of the universe. Yet the
fastest small proteins fold in a few microseconds and typical ones in
milliseconds.

The resolution is not a smaller number; it is that the chain never samples
independently. It samples in correlated, biased ways:

1. **Hydrophobic collapse** happens first and fast, sub-millisecond. The chain
   coalesces into a "molten globule" with roughly the right overall shape and
   almost none of the right detail.
2. **Local secondary structure** forms next, biased by the local sequence — the
   helix-formers become helix, the strand-formers become strand.
3. The molten globule **tightens** into the native fold.

Each stage prunes most of what remains. By stage 3 a vanishing fraction of the
original $5 \times 10^{47}$ is still on the table. Module 4 does this arithmetic
with a figure.

## Molecular dynamics: the brute-force alternative

If you want folding from first principles, the tool is **molecular dynamics**.
Write a classical force field — bond stretches, angles, torsions, electrostatics,
van der Waals — put the protein in a box of explicit water, and integrate Newton's
equations in ~1 fs steps.

Now count. A *fast-folding* designed protein reaches its native state in about
$1\ \mu\text{s}$ of biological time, which is $10^9$ steps. A modern GPU manages
roughly $1\ \mu\text{s}$ of simulation per day for a small system, so that is
about a day of GPU time — for the easiest case in the field. A typical protein
folds in milliseconds, three orders of magnitude more, which is years of GPU time
and not something anyone does casually.

> **History:** This is what the field did before AlphaFold2. D. E. Shaw Research
> built **Anton**, a supercomputer whose silicon does nothing but MD, to push the
> accessible timescale into milliseconds. **Folding@home** went the other way and
> crowdsourced the compute across hundreds of thousands of volunteer machines,
> briefly becoming the most powerful computing system on Earth during the COVID
> pandemic. The accuracy was respectable. The throughput was hopeless: a structure
> a week against AlphaFold2's structure a second.

ML prediction replaces $10^9$ integration steps with one forward pass. The
trade-off is real and worth stating plainly: **MD gives you a trajectory, ML gives
you a structure.** For questions about dynamics — which fluctuations matter for
catalysis, how a protein responds to a ligand, whether a cryptic pocket opens —
people still run MD, now usually starting from a predicted structure.

## Chaperones, and a bias they leave in the data

A minority of proteins need help:

- **Hsp70 / Hsp90** bind newly synthesised chains and hold them in
  folding-competent conformations. Hsp70 is present in bacteria and eukaryotes
  alike.
- **Chaperonins** — GroEL/GroES in bacteria, CCT/TRiC in eukaryotes — are
  barrel-shaped chambers that sequester a misfolded client away from the cytoplasm
  and give it another attempt in isolation.

Chaperones add no structural information the sequence lacks; they lower kinetic
barriers. Anfinsen still holds thermodynamically. But on the timescale of a cell,
some proteins genuinely require the help.

**Pitfall (a training-data bias worth knowing about):** the PDB is biased toward
proteins that folded well enough to be purified and crystallised. Obligate
chaperone clients, aggregation-prone sequences and membrane proteins are all
under-represented, and models trained on the PDB inherit that. When a prediction
for such a protein looks oddly confident, this is one reason to be suspicious.

## Cold denaturation

Heating a protein unfolds it. So, surprisingly, does cooling it far enough.

The mechanism follows directly from the hydrophobic effect being entropic. At low
temperature the entropic penalty of ordering water around a nonpolar surface
shrinks — there is less disorder to lose — so the driving force to bury greasy
side chains weakens, and the fold loses its main support. Most proteins are most
stable somewhere between 0 °C and 30 °C, with $\Delta G(T)$ tracing a curve that
falls away at both ends.

It is a curiosity, but a useful one: it is the cleanest demonstration that "folded"
is not a binary state, and it is a good check on whether you have internalised
that the hydrophobic effect comes from water rather than from grease.

For prediction, the practical consequence is that training data is almost all
proteins folded at 20–37 °C. Thermophiles and psychrophiles are harder.
