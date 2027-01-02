A freshly translated polypeptide leaves the ribosome as an extended, floppy chain.
Within milliseconds it collapses into one specific three-dimensional shape and
starts working. Nothing pushes it there. Put the same chain in a test tube of
water, alone, and it finds the same shape again.

That is a strange fact, and everything in this course depends on it.

> **Before you start:** this uses the hydrophobic core and the interaction table
> from *Amino acids: the alphabet of life*, and the helix/sheet/fold vocabulary
> from *Protein structure: primary to quaternary*. No prior thermodynamics: signs
> and units are set up below before any number depends on them.

## Anfinsen's dogma, and why the field exists

> **Claim (Anfinsen's thermodynamic hypothesis):** The amino-acid sequence of a
> protein contains all the information necessary for it to fold into its
> functional three-dimensional structure, under the right physiological
> conditions.

Christian Anfinsen demonstrated this on ribonuclease A in the 1950s and 60s. He
**denatured** the enzyme — urea to disrupt its hydrogen bonding, a reducing agent
to break all four of its disulfide bonds — destroying its activity completely.
Then he removed the denaturants and watched. The chain refolded on its own,
re-formed the correct disulfide pairings out of the 105 possible ones (eight
cysteines: the first can pair with 7 partners, the next unpaired one with 5, then
3, then 1, and $7 \times 5 \times 3 \times 1 = 105$), and
recovered essentially full activity. The Nobel followed in 1972.

**Key idea:** This is the single reason structure prediction from sequence is a
well-posed problem. If folding needed external machinery that varied by context, no
sequence-only model could ever work. AlphaFold2, ESMFold and ESM3 are all, at
bottom, a bet on Anfinsen.

The caveats are real but narrow. Some proteins need **chaperones** to fold on a
useful timescale. Intrinsically disordered proteins have no single fold to find.
Serpins fold to a metastable state and function there, with the true global minimum
being an inactive form. For the large majority of soluble globular proteins, the
dogma holds well enough to predict structure to near-experimental accuracy.

## Free energy: the thing being minimised

**Sign convention:** $\Delta$ always means *after minus before*, and here
"after" is folded:
$\Delta G = G_{\text{folded}} - G_{\text{unfolded}}$. Negative $\Delta G$ means
the folded state is lower, so folding happens on its own. Units are
**kcal/mol** — energy per mole of protein molecules ($1\ \text{kcal} = 4.184\ \text{kJ}$;
$1\ \text{kcal} = 1000\ \text{cal}$).

Folding is downhill in Gibbs free energy:

$$\Delta G = \Delta H - T \Delta S$$

A worked example with made-up but realistic numbers, at $T = 298\ \text{K}$
(25 °C; $T$ is always in kelvin): $\Delta H = -50\ \text{kcal/mol}$ and
$\Delta S = -0.13\ \text{kcal/(mol·K)}$. Then
$-T\Delta S = -298 \times (-0.13) \approx +38.7$, and
$\Delta G \approx -50 + 38.7 = -11.3\ \text{kcal/mol}$: folded wins, narrowly.
Negative $\Delta H$ helps folding; negative $\Delta S$ (more order) hurts it,
because the minus sign in front of $T\Delta S$ turns it into a positive cost.

How big is $-10\ \text{kcal/mol}$? The natural yardstick is thermal energy,
$RT \approx 0.6\ \text{kcal/mol}$ near room temperature. The ratio of folded to
unfolded molecules is $e^{-\Delta G / RT} \approx e^{10/0.6}$, tens of millions
to one. Each extra $1.4\ \text{kcal/mol}$ is another factor of ten.

$\Delta H$ is enthalpy — roughly, how good the bonds and contacts are; forming
good ones releases heat and makes $\Delta H$ negative. Hydrogen bonds, salt
bridges and van der Waals contacts all push it down. $\Delta S$ is entropy, how
many ways the system can arrange itself, and $T$ is absolute temperature.

The entropy term is where the intuition usually goes wrong. Folding makes the
*chain* far more ordered, which costs a great deal of entropy. What pays for it is
the **water**: hydrophobic side chains buried in the core are no longer forcing
the surrounding water into ordered cages, and the released water is free to be
disordered again. Whether the total entropy of chain-plus-water goes up or down on
folding depends on the protein and the temperature — many proteins fold with a
negative overall $\Delta S$ near room temperature. What is reliable is the
*solvent* half of it, and that is the half the hydrophobic effect is about.

## Water hates grease, quantitatively

Water at room temperature is a dense hydrogen-bonded network. Push a greasy side
chain into it and the surrounding molecules cannot keep their usual partners; they
have to arrange themselves into an ordered shell around the intruder. That shell
costs entropy.

Bring two greasy side chains together so they shield each other and the shell is
released. The water goes back to being disordered. Hiding hydrophobic surface from
water is therefore **entropically favoured**, and to a first approximation the
amount of stability you get is proportional to the area you hide:

$$\Delta G_{\text{folding}} \approx -\left(25\ \frac{\text{cal/mol}}{\text{Å}^2}\right) \cdot A_{\text{buried}}$$

The area is in square ångströms of greasy surface hidden from water. Bury
$1000\ \text{Å}^2$ — routine for a small folded protein — and you have bought
$25 \times 1000 = 25{,}000$ cal/mol, about $-25\ \text{kcal/mol}$. Hydrogen bonds, electrostatics and packing move the
total by a few kcal/mol on top of that.

**Pitfall (the hydrophobic effect is not an attraction):** greasy side chains are
not pulled together by any force between them. They are pushed together by water
reorganising around them. Get this backwards and every argument built on it comes
out wrong — including why the effect *weakens* when you cool a protein down.

This is why the core of a folded protein is almost entirely hydrophobic, and why
mutating a core residue to a polar one is the fastest way to destroy a fold.
Protein language models learn this without being told: mask a buried leucine and
the model will overwhelmingly predict another hydrophobe.

## The funnel

Plot free energy against how much of the native structure has formed, and let the
width of the plot stand for how many conformations exist at each level. You get a
funnel.

![Two panels. Left, a funnel whose width is conformational entropy and whose depth is energy, with sixteen simulated trajectories wandering down its rugged interior to a single native state at the bottom. Right, a bar chart of the free-energy budget for a hundred-residue protein: a large favourable hydrophobic term, a smaller favourable bonding term, a large unfavourable chain-entropy term, and a small negative net result.](/courses/protein-folding/03-folding-funnel.svg)

The wide rim is the unfolded ensemble: astronomically many conformations, all at
roughly the same high energy. The point at the bottom is the native fold. What
matters is that from anywhere on the rim there is a downhill path — the chain never
has to search, it only has to descend.

The right-hand panel is the other half of the story, and it is the one people find
hard to believe. A hundred-residue protein's stability is the difference between
numbers around $\pm 80\ \text{kcal/mol}$, and it comes out at roughly
$-10\ \text{kcal/mol}$. Two or three hydrogen bonds' worth. Proteins are
**marginally stable**, and that is not an accident — theory.md argues it is
selected for.

**Pitfall (the funnel is not smooth):** it is rugged, and the ruggedness is the
interesting part. Chains get stuck in local minima — **kinetic traps** — on the way
down. **Chaperones** exist to deal with exactly this: Hsp70 binds nascent chains in
both bacteria and eukaryotes, and the barrel-shaped chaperonins (GroEL/GroES in
bacteria, CCT/TRiC in eukaryotes) sequester a misfolded client and give it another
attempt. When the system fails, the results are Alzheimer's, Parkinson's and the
prion diseases.

Structure prediction quietly assumes the chain reaches the bottom. That is a good
approximation for small globular proteins, a worse one for large multi-domain
proteins, and a bad one for anything that genuinely lives in two conformations.

## What a folding model is actually doing

Read through Anfinsen, the prediction problem becomes:

> Find the $(x, y, z)$ of every atom that minimises $\Delta G$ for this sequence,
> in water, at body temperature.

You could attack that directly. Write down a force field, put the protein in a box
of explicit water, integrate Newton's equations in femtosecond steps, and wait.
People do — it is molecular dynamics, and theory.md does the arithmetic on how long
it takes. The short version is that it is not competitive.

Machine learning sidesteps the physics entirely. Sequence in, coordinates out; the
network has absorbed the shape of the free-energy landscape from a few hundred
thousand solved structures without ever evaluating an energy. That is an
uncomfortable thing to say out loud, and it is why AlphaFold2 was received the way
it was.

**Key idea:** Every ML folding tool bakes Anfinsen's dogma in as its inductive
bias. When the assumption breaks — disorder, multi-state proteins, obligate
chaperone clients — the models break with it, usually by emitting a low-confidence
structure. The **pLDDT** score in module 20 is, read charitably, the model's own
estimate of how far it trusts Anfinsen for the sequence you handed it.

## Recap

- **Anfinsen's dogma**: sequence determines structure for typical small globular
  proteins. It is the inductive bias of every ML folding tool.
- Folding minimises $\Delta G = \Delta H - T\Delta S$, and the dominant favourable
  term is the **hydrophobic effect** — a *solvent* entropy effect, not an
  attraction between side chains.
- The chain descends a **funnel** rather than searching; the funnel is rugged, and
  chaperones exist because of the ruggedness.
- Proteins are **marginally stable**: $\Delta G_{\text{fold}}$ is typically $-5$ to
  $-15\ \text{kcal/mol}$, the small residue of two much larger opposing terms.

Next: fifty years of trying to predict structure from sequence, and what actually
changed in 2020.
