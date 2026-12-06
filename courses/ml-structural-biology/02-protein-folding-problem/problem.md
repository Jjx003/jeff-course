# The problem that had three answers

"The protein folding problem" is a phrase that has meant three different things
for sixty years, and papers routinely claim to have solved one of them while
readers hear a claim about another. Dill, Ozkan, Shell and Weikl's 2008 review
separates them cleanly, and that separation is the most useful thing you can
carry into every structure-prediction paper you will read.

The three questions:

1. **The thermodynamic question.** What is the physical code by which an
   amino-acid sequence determines its native three-dimensional structure?
2. **The kinetic question.** How does a protein fold so fast — microseconds to
   seconds — when the space of conformations is astronomically large?
3. **The computational question.** Can we write a program that predicts the
   native structure from the sequence?

**Key idea:** AlphaFold2 is a decisive answer to question 3 for most
single-chain proteins. It is not an answer to question 1 or question 2, and it
does not claim to be. It learned a mapping; it did not produce a folding code or
a folding pathway.

Keep this distinction sharp — a large fraction of confused discussion about "AI
solved protein folding" collapses these three.

## Learning objectives

By the end of this module you should be able to:

- state the three folding questions and say which one a given method addresses;
- explain Anfinsen's thermodynamic hypothesis and its exceptions;
- set up the Levinthal estimate and explain why it is a paradox only under an
  assumption nobody believes;
- describe the funnel picture and read a free-energy landscape diagram;
- give the free-energy budget of folding and explain why native states are only
  marginally stable.

## Anfinsen: structure is encoded in sequence

Christian Anfinsen's ribonuclease A experiments in the 1950s and 60s established
what the field takes as its founding premise. Denature the enzyme with urea and
a reducing agent, breaking all four disulfide bonds and destroying activity;
then remove the denaturants. The enzyme spontaneously refolds and recovers
essentially full activity, with the correct disulfide pairing restored.

![Ribbon rendering of bovine ribonuclease A, a kidney-shaped domain built from a long twisted beta sheet folded around three short alpha helices, with a small bound solvent molecule drawn as spheres at the lower edge](/courses/ml-structural-biology/struct-ribonuclease-a-7rsa.png)

*The protein the argument was made on: bovine pancreatic ribonuclease A,
PDB `7RSA` at 1.26 Å. 124 residues, four disulfide bonds buried in that fold, and
— Anfinsen's point — the whole arrangement recoverable from the denatured chain
with nothing added but the right solvent. Structure image from PDBe/RCSB PDB.*

**Definition (thermodynamic hypothesis):** For a small globular protein in its
normal solvent, the native state is the global minimum of free energy, and the
information specifying it is contained entirely in the sequence. No external
template, no machine, no memory of how it was synthesised.

This is why structure prediction from sequence is a well-posed problem at all.
It is also, importantly, only approximately true:

- **Chaperones.** Many proteins in a cell fold with assistance. Chaperones such
  as GroEL/GroES do not carry structural information, but they change the kinetics
  and prevent aggregation, so the *in vivo* outcome can depend on more than
  sequence.
- **Co-translational folding.** Proteins emerge from the ribosome N-terminus
  first and begin folding before synthesis completes. For some multidomain
  proteins the vectorial order matters.
- **Kinetic traps that are functional.** Serpins fold to a metastable state and
  spend their functional life there; the true global minimum is an inactive
  conformation. The prion protein has a stable misfolded form.
- **Intrinsically disordered regions.** Roughly a third of eukaryotic *proteins*
  contain a long disordered segment that never adopts a single stable fold.
  (The residue-level figure is lower — most such proteins are mostly ordered —
  so keep the two statistics apart.) For these regions, "the native structure" is
  not the right object; an ensemble is (module 25).

A practical version for this track: *sequence determines structure well enough,
often enough, that a learned sequence-to-structure map is a sensible thing to
fit.* The exceptions are exactly where today's methods still fail.

## Levinthal: the kinetic question

Cyrus Levinthal's argument, made in a 1968 commentary and repeated in a 1969
conference contribution. Worth knowing that Levinthal did not call it a paradox
and did not think it was one — he raised the counting to argue that folding
*must* follow directed pathways, which is close to the modern answer. The
"paradox" framing was attached later by others.

The count itself is worth doing. Take a 100-residue protein. Each residue has
backbone dihedral angles $\phi$ and $\psi$ — the two rotatable bonds either side
of its $C_\alpha$ — and grant each residue a conservative three accessible
states. If the chain tried every conformation without preference, how long would
it take?

> **Derivation (Levinthal's count):** Three states per residue, independently, for
> 100 residues:
>
> $$N \approx 3^{100} \approx 5.2 \times 10^{47}.$$
>
> Suppose the chain samples one conformation every $10^{-13}$ seconds, about the
> timescale of a single bond rotation, i.e. $10^{13}$ conformations per second.
> Visiting them all takes
>
> $$t \approx \frac{5.2 \times 10^{47}}{10^{13}\ \text{s}^{-1}} \approx 5 \times 10^{34}\ \text{s} \approx \frac{5 \times 10^{34}}{3.16\times10^{7}\ \text{s/yr}} \approx 1.6 \times 10^{27}\ \text{years}.$$
>
> The universe is about $1.4\times10^{10}$ years old, so the ratio is
> $1.6\times10^{27}/1.4\times10^{10} \approx 10^{17}$ — seventeen orders of
> magnitude.

Real proteins fold in $10^{-6}$ to $10^{0}$ seconds.

![Timescale ladder from bond vibration to protein folding, contrasted with the Levinthal exhaustive-search estimate](/courses/ml-structural-biology/02-levinthal-timescales.svg)

*The gap Levinthal identified is thirty-five to forty orders of magnitude wide,
depending on whether you compare against a microsecond folder or a one-second
one. It is resolved not by faster search but by rejecting the premise that search
is unbiased.*

The "paradox" dissolves once you notice the hidden assumption: that the energy
landscape is flat, so the chain has no way to prefer one direction over another.
It is not flat. Every partially correct contact lowers the energy, and the
landscape is biased toward the native state from almost everywhere. Folding is
not a search through a list; it is descent on a sloped surface.

This is worth stating carefully because the same error recurs in modern work.

**Pitfall:** Treating a combinatorial count as a difficulty measure. Any time
someone computes the size of a design or search space — $20^{L}$ possible
sequences, $10^{60}$ drug-like molecules — the number is only meaningful if the
objective over that space is uninformative. It rarely is, and the useful
question is always about the shape of the landscape, not its size.

## The funnel

The resolution of Levinthal's paradox is the **folding funnel**, which grew out
of spin-glass treatments of folding in the late 1980s — Bryngelson and Wolynes'
principle of minimal frustration is from 1987 — and was developed through the
1990s by Wolynes, Onuchic, Dill and others. Plot free
energy against conformational entropy, and the accessible landscape is a rough
funnel: wide at the top, where the unfolded ensemble has enormous entropy and
high energy, narrowing toward a unique low-energy native state at the bottom.

![Folding funnel diagram showing free energy against conformational entropy, with the unfolded ensemble at the wide top, kinetic traps as local minima on the rim, and the native state at the bottom](/courses/ml-structural-biology/02-folding-funnel.svg)

*Many downhill routes, not one pathway. Ruggedness on the walls produces
transient traps; the native basin is narrow because the native state has almost
no conformational entropy left.*

The funnel picture makes several things fall out naturally:

- **There is no single folding pathway.** Different molecules take different
  routes to the same bottom. The old debate about "framework versus hydrophobic
  collapse" mechanisms was partly a debate about which route dominates for a
  particular protein.
- **Folding is fast because it is downhill.** Each native-like contact formed
  lowers free energy, so the bias is present from the first steps.
- **Traps are local minima on the walls.** Misfolding and aggregation are
  kinetic phenomena — a chain caught in a side basin deep enough that thermal
  energy cannot easily lift it out.
- **The principle of minimal frustration.** Evolved sequences have landscapes
  that are much smoother than random sequences of the same length. Foldability
  itself is a selected trait. This is a quiet but important point for design:
  a designed sequence must not only make the target structure low-energy, it
  must make it *reachable*.

## The free-energy budget

Folding is a balance between two large, opposing terms:

$$\Delta G_{\text{fold}} = \Delta H - T\Delta S$$

The chain loses an enormous amount of conformational entropy on folding, which
is strongly unfavourable. That is paid for by favourable enthalpic and
solvent-entropic contributions: hydrogen bonding, van der Waals packing, and
above all the **hydrophobic effect** — burying nonpolar side chains releases
ordered water from their surfaces, which is entropically favourable for the
solvent.

The numbers are the surprise. Both terms are on the order of hundreds of
kJ/mol, and they nearly cancel:

| Quantity | Typical magnitude (100-residue protein) |
|---|---|
| Favourable enthalpy plus solvent entropy | order $-400$ kJ/mol |
| Unfavourable chain conformational entropy | order $+380$ kJ/mol |
| **Net stability $\Delta G_{\text{fold}}$** | $\sim -20$ to $-60$ kJ/mol |

**Pitfall:** Only the last row is measured. The net stability comes straight
out of a denaturation experiment; the two terms above it are an illustrative
decomposition, not an experimental result — calorimetry gives $\Delta H$ and
$\Delta S$ for the whole transition, and splitting the entropy into chain and
solvent contributions requires a model. Read the table as "two large numbers of
opposite sign that nearly cancel", and do not quote the individual figures as
though they were measurements.

How stable is $-20$ to $-60$ kJ/mol, in the units thermal energy is measured in?
The natural yardstick is $RT$, the gas constant times temperature.

> **Derivation (stability in units of RT):** At 300 K,
> $RT = 8.314\ \text{J mol}^{-1}\text{K}^{-1} \times 300\ \text{K} \approx 2.5$ kJ/mol.
> So $20/2.5 = 8$ and $60/2.5 = 24$: the native state sits $8$–$24\,RT$ below
> the unfolded state. For a two-state protein the equilibrium constant is
> $K = [\text{U}]/[\text{N}] = e^{\Delta G_{\text{fold}}/RT}$, which gives
> $e^{-8} \approx 3\times10^{-4}$ at the unstable end and
> $e^{-24} \approx 4\times10^{-11}$ at the stable end. Now let a mutation cost
> 10 kJ/mol $= 4\,RT$: the unfolded fraction rises by $e^{4} \approx 55$-fold,
> and a protein that started at $8\,RT$ is left with $4\,RT$, about 2% unfolded
> at any moment.

That is the equivalent of a handful of hydrogen bonds. **Proteins are only
marginally stable.**

Two consequences you will use repeatedly:

1. **Single mutations matter.** A point mutation that costs 10 kJ/mol can
   destabilise a protein enough to unfold it at body temperature. This is the
   physical reason a language model's log-likelihood over sequences carries
   information about variant effects (module 22), and the reason design methods
   are judged on predicted stability at all.
2. **Marginal stability is probably selected for.** Proteins that need to be
   degraded, regulated, or conformationally switchable cannot be maximally
   stable. Designed proteins are frequently *more* stable than natural ones —
   a well-known and slightly embarrassing result for the view that evolution
   optimises stability.

## Which question does a structure predictor answer?

Return to the three questions with AlphaFold2 in hand.

| Question | Status |
|---|---|
| **Thermodynamic** — what is the code? | Open. AF2 contains an implicit representation of it, but nobody has extracted a human-readable folding code from the weights. Interpretability work (module 23) is one attempt. |
| **Kinetic** — how does folding happen in time? | Untouched by AF2. Predicting a native structure says nothing about the trajectory. Physics-based ensemble methods (module 25) address adjacent questions but not full pathways. |
| **Computational** — can we predict structure from sequence? | Largely solved for single chains with detectable homologs; substantially harder for complexes, orphan sequences, designed sequences, and conformational change. |

The honest summary is that the field solved the engineering problem and left the
two scientific ones open. This is not a criticism — the engineering problem was
the one with the applications — but it is why "protein folding is solved" is a
sentence that structural biologists and ML researchers hear differently.

## Recap

- Three distinct questions hide under one name: the thermodynamic code, the
  kinetic mechanism, and the computational prediction task.
- Anfinsen's hypothesis — native state as global free-energy minimum encoded in
  sequence — makes prediction well-posed, with real exceptions in chaperones,
  metastable folds, and disorder.
- Levinthal's paradox depends on the assumption of a flat landscape; the funnel
  picture replaces search with biased descent and explains fast folding, absent
  pathways, and kinetic traps.
- Folding is a near-cancellation of large opposing terms, leaving native states
  stable by only $8$–$24\,RT$. Marginal stability explains why point mutations
  matter and why sequence likelihood tracks fitness.
- Structure predictors answer question 3. Questions 1 and 2 remain open.

Next module: where the structures that train and test these models actually come
from, and what the experimental pipeline injects into the data.
