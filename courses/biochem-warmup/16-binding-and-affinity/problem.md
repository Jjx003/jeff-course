## The one number everyone quotes

Two molecules bind:

$$
\mathrm{P} + \mathrm{L} \rightleftharpoons \mathrm{PL}
$$

and the strength of that association is reported as a **dissociation constant**:

$$
K_D = \frac{[\mathrm{P}][\mathrm{L}]}{[\mathrm{PL}]}
$$

It has units of concentration, and smaller means tighter. That inversion trips
people up at first — a 1 nM binder is a thousand times better than a 1 µM
binder — and it is worth building the reflex now, because $K_D$ is the number
attached to essentially every claim about molecular recognition: antibody
affinity, drug potency, transcription factor occupancy, designed binder quality.

$K_D$ has a physical reading that makes the units make sense: **it is the free
ligand concentration at which half the target is occupied.**

## Occupancy is what actually matters

Fraction of target bound, as a function of free ligand concentration:

$$
\theta = \frac{[\mathrm{L}]}{K_D + [\mathrm{L}]}
$$

![Binding curves and the relation between K_D and free energy](/courses/biochem-warmup/binding-curves.svg)

Three things fall out of that hyperbola, and all three matter in practice.

**Half occupancy at the $K_D$, by construction.** Not most, half. This is the
single most common misreading of an affinity number: a compound with a $K_D$
equal to its achievable concentration in tissue is engaging half its target at
best.

**Ninety percent costs nine times the $K_D$.** Solve $\theta = 0.9$ and you get
$[L] = 9 K_D$. Ninety-nine percent costs 99×. The curve is shallow at the top,
so squeezing out the last of the target is expensive in dose, which is a large
part of why potency improvements matter more than they seem to.

**The shape never changes.** Every simple one-site binding curve is the same
hyperbola with the axis relabelled. If you see a binding curve that is *steeper*
than this — a sigmoid on a log axis with a slope greater than one — something
other than simple one-site binding is happening: cooperativity, multiple sites,
or aggregation.

## Affinity and free energy are the same statement

$$
\Delta G_{\text{bind}} = RT \ln K_D
$$

At 310 K, $RT \ln 10 = 5.9$ kJ/mol, so each order of magnitude of affinity is
worth about 5.9 kJ/mol. That single conversion turns every affinity claim into
an energy claim:

| $K_D$ | $\Delta G$ (kJ/mol) | Typical of |
|---|---|---|
| 1 mM | −18 | a weak fragment, a metabolite in a sloppy site |
| 1 µM | −36 | a screening hit, a modest designed binder |
| 1 nM | −53 | a good drug, a decent antibody |
| 1 pM | −71 | a matured antibody, biotin–streptavidin |

Now look at the size of the steps. Going from micromolar to nanomolar — a
thousandfold, the difference between a hit and a drug — is 17 kJ/mol. From the
interaction table in the noncovalent module, that is about one buried salt
bridge, or two or three good hydrogen bonds, or a modest amount of extra buried
nonpolar surface.

This is why affinity optimisation is possible at all, and also why it is
hard: the increments are small enough to be reachable, and small enough that
getting one wrong wipes out the gain.

## Four places affinity numbers decide something

**Carbon monoxide binds haemoglobin about 200–250 times more tightly than
oxygen does.** That is only about 13 kJ/mol — two and a bit orders of
magnitude, less than one buried salt bridge on the scale above. It is enough
that CO at a few hundred parts per million in air will out-compete the 21%
oxygen and displace it, which is why a faulty boiler can kill someone in their
sleep. Treatment is pure oxygen at high pressure: you cannot break the CO
complex chemically, so you shift the competition by mass action.

**Naloxone reverses an opioid overdose in about two minutes** by the same
mechanism, run deliberately. It binds the µ-opioid receptor with higher affinity
than heroin or fentanyl and produces no signal itself, so it displaces the
agonist and switches the receptor off. Every part of that is on the hyperbola in
the figure above — an antagonist works by moving the occupancy curve, not by
removing the drug from the body. This is also why naloxone can wear off before
the opioid does and the overdose can return.

**Biotin and streptavidin sit at about $K_D = 10^{-14}$ M**, roughly −80 kJ/mol,
among the tightest noncovalent interactions known. It is so tight that the pair
is used as if it were a covalent bond: biotinylate anything, and streptavidin
beads will pull it out of a cell lysate. The complex survives boiling in
detergent. Nothing in the interaction is exotic — it is hydrogen bonds, buried
surface, and a flexible loop that closes over the site — there is simply a great
deal of it, and almost nothing left unsatisfied.

**And an antibody's job description is a $K_D$.** Affinity maturation, the
process a B cell runs during an immune response, is literally an optimisation
loop over this number: mutate the binding loops, select the cells that hold on
tightest, repeat. Affinities improve from micromolar to picomolar over a couple
of weeks — six orders of magnitude, about 35 kJ/mol, achieved by an evolutionary
search running inside a lymph node.

## Why affinity is a difference, not a sum

The mistake that costs the most time is counting the contacts in a complex and
predicting affinity from them. It does not work, and the reason is that binding
is a **displacement**, not an addition.

Before binding, the protein's site is solvated and the ligand is solvated. Every
polar atom on both sides is already hydrogen bonded — to water. Binding does not
create those interactions from nothing; it swaps water partners for each other.

$$
\Delta G_{\text{bind}} = \underbrace{\Delta G_{\text{new contacts}}}_{\text{favourable}} + \underbrace{\Delta G_{\text{desolvation}}}_{\text{unfavourable}} + \underbrace{-T\Delta S_{\text{conf}}}_{\text{unfavourable}} + \underbrace{-T\Delta S_{\text{trans,rot}}}_{\text{unfavourable}}
$$

Three of the four terms oppose binding.

- **Desolvation.** Stripping the ordered water off a charged group can cost tens
  of kJ/mol. A new salt bridge across an interface is only a gain if its value
  exceeds what both partners paid to give up their water. This is why surface
  salt bridges are often worth close to nothing — the ones that matter are
  buried, where there is no water to compete.
- **Conformational entropy.** Freezing a rotatable bond costs roughly
  1.5–2 kJ/mol. A flexible ligand with eight rotatable bonds pays something like
  12–16 kJ/mol just to hold still, which is two to three orders of magnitude of
  affinity thrown away before any contact is made. Rigidifying a ligand into its
  bound conformation is one of the most reliable moves in medicinal chemistry
  for exactly this reason.
- **Translational and rotational entropy.** Two particles become one. The cost
  is roughly 25–40 kJ/mol at standard state, and it is why fragments bind so
  weakly and why linking two fragments that each bind at 1 mM can produce
  something far better than 1 mM × 1 mM arithmetic would suggest.

The favourable term has to beat all three. That it usually only just does is the
reason $K_D$ values cluster in the micromolar-to-nanomolar range instead of
spanning the full range the contacts alone would suggest.

## Kinetics: one affinity, two different molecules

$K_D$ is a ratio of rates:

$$
K_D = \frac{k_{\text{off}}}{k_{\text{on}}}
$$

$k_{\text{on}}$ is bounded above by diffusion, around $10^8$–$10^9$ M⁻¹s⁻¹, and
in practice most binders land one to three orders below that because they also
have to arrive in the right orientation. So affinity differences are mostly
$k_{\text{off}}$ differences.

The **residence time** $\tau = 1/k_{\text{off}}$ is often the quantity that
predicts a drug's effect better than $K_D$ does, because a body is not at
equilibrium: concentration rises and falls, and what matters is how long the
target stays engaged after the free drug has washed away. Two compounds with the
same $K_D$ — one fast-on/fast-off, one slow-on/slow-off — behave differently in
an animal and identically in an equilibrium assay.

This distinction is invisible to any method that predicts only a bound pose or
only a score.

## What the numbers cannot tell you

A few honest limits worth carrying:

- **$K_D$ says nothing about specificity.** A binder with a 1 nM $K_D$ for its
  target and 3 nM for four related proteins is not a good binder. Selectivity is
  a ratio of $K_D$ values, and it is a separate measurement.
- **Avidity is not affinity.** An antibody with two arms can look a thousand
  times tighter than either arm alone, because rebinding is local once one arm
  is attached. Reported "affinities" for multivalent molecules are frequently
  avidities, and they do not transfer to a monovalent context.
- **Measured $K_D$ depends on the assay.** Surface plasmon resonance immobilises
  one partner; isothermal titration calorimetry works in solution and also
  returns $\Delta H$ directly; a cell-based assay reports something related but
  not identical. Numbers from different methods on the same pair routinely
  differ by a factor of a few, and comparing across methods without saying so is
  a common sleight of hand.

## Recap

- $K_D$ is the free ligand concentration giving half occupancy. Smaller is
  tighter, and the units are concentration for that reason.
- Occupancy is a hyperbola: 50% at $K_D$, 90% at $9K_D$, 99% at $99K_D$.
- $\Delta G = RT\ln K_D$, and each order of magnitude is 5.9 kJ/mol at 310 K.
  Micromolar is about −36, nanomolar about −53.
- Binding is displacement of water, not creation of contacts. Desolvation,
  conformational entropy, and the loss of translational and rotational freedom
  all oppose it.
- $K_D = k_{\text{off}}/k_{\text{on}}$, and residence time often predicts effect
  better than affinity does.
- Affinity is not specificity, and avidity is not affinity.

Next, the molecules that are not proteins — and the chemistry that makes them
behave differently.
