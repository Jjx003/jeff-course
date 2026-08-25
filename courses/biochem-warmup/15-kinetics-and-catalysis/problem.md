## Two questions: where, and how fast

Thermodynamics asks: where is equilibrium?

Kinetics asks: how fast do we get there?

Those questions often point in different directions. A reaction can be strongly favored but painfully slow. A protein can have a very stable native fold but still get stuck in a misfolded intermediate. Enzymes and catalysts matter because biology cannot wait for every favorable reaction to happen on its own.

![Catalyzed and uncatalyzed activation energy barriers](/courses/biochem-warmup/kinetics-energy-barrier.svg)

## Activation energy

A reaction coordinate diagram has reactants, products, and a high-energy transition state between them:

```mermaid
flowchart LR
  R["Reactants"] --> TS["Transition state"]
  TS --> P["Products"]
```

The activation energy is the uphill climb from the reactants to the transition state:

$$
E_a = G^\ddagger - G_R
$$

where $G^\ddagger$ is the transition-state free energy.

The overall reaction free energy is different:

$$
\Delta G = G_P - G_R
$$

Lowering $\Delta G$ makes products more favored at equilibrium. Lowering $E_a$ makes the reaction faster.

## Transition states are not intermediates

A transition state is a fleeting, highest-energy arrangement along a reaction path. It is not a stable molecule you can usually bottle. An intermediate is a local valley: higher or lower than the starting material, but stable enough to have a finite lifetime.

This distinction matters in biochemistry. Enzymes often bind and stabilize transition-state-like geometries more than they stabilize ordinary substrates. That selective stabilization lowers the barrier.

## Catalysts and enzymes

A catalyst increases reaction rate without being consumed. It does this by offering a lower-barrier path:

$$
E_{a,\text{cat}} < E_{a,\text{uncat}}
$$

An enzyme may lower a barrier by:

- positioning reactive groups close together
- excluding water from a reactive site
- donating or accepting protons
- stabilizing charge buildup in a transition state
- straining a substrate toward a reactive geometry

The catalyst does not change the equilibrium constant for the same net reaction. It accelerates both forward and reverse directions so equilibrium is reached faster.

## Arrhenius intuition

The Arrhenius equation is often written:

$$
k = A e^{-E_a / RT}
$$

The exact prefactor $A$ depends on collision frequency, orientation, and molecular details. The exponential term gives the main intuition: higher barriers sharply reduce rates.

At room temperature, $RT$ is only about $2.5\ \text{kJ/mol}$. A modest barrier change can become a large rate change because it sits in an exponent.

![Reaction rate and half-life against activation barrier height](/courses/biochem-warmup/arrhenius-barriers.svg)

The figure puts numbers on "sharply". Taking $A = 10^{13}\ \mathrm{s^{-1}}$ at
310 K:

- **Every 5.9 kJ/mol of barrier costs a factor of ten in rate.** That is the same
  5.9 kJ/mol that buys an order of magnitude in an equilibrium constant or a
  dissociation constant — one currency, three contexts.
- A 35 kJ/mol barrier runs about a million times per second. A 100 kJ/mol
  barrier takes about a day per event. A 150 kJ/mol barrier takes longer than
  the age of the universe.
- Enzymes routinely achieve rate enhancements of $10^{10}$ or more, which means
  lowering a barrier by about 60 kJ/mol. Orotidine monophosphate decarboxylase,
  the record holder, manages roughly $10^{17}$ — a barrier reduction of about
  100 kJ/mol, and an uncatalysed half-life of 78 million years brought down to
  milliseconds.

The exponential is why small structural changes have such disproportionate
kinetic consequences, and why a mutation that barely moves stability can abolish
activity.

## Saturation: the shape of enzyme kinetics

An enzyme's rate does not rise indefinitely with substrate. It saturates,
because the enzyme has a finite number of active sites:

$$
v = \frac{V_{\max}[\mathrm{S}]}{K_M + [\mathrm{S}]}
$$

![Michaelis-Menten saturation and the catalytic efficiency ladder](/courses/biochem-warmup/michaelis-menten.svg)

This is the same hyperbola as binding occupancy, for the same reason: one site
filling up. $K_M$ is the substrate concentration giving half of $V_{\max}$.

Two cautions that get skipped:

- **$K_M$ is not a dissociation constant.** In general
  $K_M = (k_{\text{off}} + k_{\text{cat}})/k_{\text{on}}$, which reduces to $K_D$
  only when catalysis is slow compared with substrate release. A fast enzyme's
  $K_M$ overstates how weakly it binds.
- **$k_{\text{cat}}/K_M$ is the quantity that ranks enzymes,** not $k_{\text{cat}}$
  alone. It is the effective second-order rate constant at low substrate, and its
  ceiling is the diffusion limit, around $10^8$–$10^9\ \mathrm{M^{-1}s^{-1}}$.
  Enzymes that reach it — triosephosphate isomerase, catalase, acetylcholinesterase
  — are called catalytically perfect, meaning no further improvement in chemistry
  can help because the substrate cannot arrive any faster.

## Folding traps versus thermodynamic stability

Protein folding has the same split between equilibrium and rate. The native state may be the lowest-free-energy state, but the chain still has to find it.

A folding trap is a local minimum: a conformation that is not the most stable final state but is stable enough to slow escape. Examples include:

- a hydrophobic patch packed in the wrong place
- a non-native salt bridge
- a proline in the wrong cis/trans state
- an incorrect disulfide pairing

The native state is thermodynamically stable if it has lower free energy than alternatives. Folding is kinetically efficient if the path to that state has manageable barriers.

The starkest case is **amyloid**. For many proteins the fibril is not merely a
competing state, it is *more* stable than the native fold — the global minimum.
What protects the native state is the barrier to reaching the fibril, not its own
stability. That inverts the usual reasoning completely: here the native fold is
the kinetic trap, and it is the one we want.

![Congo-red-stained amyloid deposits in a section of liver, viewed under crossed polarisers and glowing apple-green against a dark field; scale bar 100 micrometres](/courses/biochem-warmup/amyloid-congo-red.jpg)

That green is the diagnosis. Amyloid fibrils, whatever protein they started as,
all converge on the same architecture: **cross-β**, with β-strands running
perpendicular to the fibril axis and the sheets stacked along it. The dye Congo
red slots into the regular grooves of that structure and aligns with it, and an
aligned dye in an ordered array is birefringent — so under crossed polarisers
the deposits light up apple-green while everything else stays dark.

The clinically important part is that the test does not care which protein it
is. Alzheimer's amyloid-β, the α-synuclein of Parkinson's, transthyretin in
cardiac amyloidosis, the prion protein, and insulin left too long in a vial all
give the same green. Dozens of unrelated sequences, one final structure, because
the cross-β state is built from backbone hydrogen bonds — and every protein has
the same backbone.

> **How long is the barrier?** Long enough that most people never cross it, and
> short enough that a lot of people do. Amyloid formation is nucleation-limited:
> forming the first ordered seed is slow and improbable, but once a seed exists,
> adding to its end is fast. That is why these diseases have decades-long silent
> phases followed by rapid progression, and it is why seeding one animal with
> preformed fibrils accelerates the process dramatically. It is the same shape of
> problem as supersaturated solutions that will not crystallise until you drop a
> crystal in.

> **Diamond, again.** From the bonding module: at room temperature graphite is
> the more stable form of carbon, and every diamond is thermodynamically wrong
> and kinetically safe. A native protein fold is often in exactly that position.
> "Stable" in ordinary speech usually means kinetically stable, and confusing the
> two is the most common error in reading this literature.

The general lesson is worth stating flatly, because it is the single most common
category error in reading computational work:

> "Which state has the lowest free energy" and "which state will the molecule be
> found in" are different questions with different answers.

A method that samples a Boltzmann distribution answers the first. It says nothing
about the second unless the barriers happen to be low. Anything claiming to
predict kinetics from an equilibrium ensemble is making an additional assumption,
and it should say which one.

## Recap

- $\Delta G$ controls equilibrium preference.
- $E_a$ controls rate.
- Transition states are high-energy bottlenecks, not stable resting points.
- Enzymes speed reactions by lowering barriers, not by changing the final equilibrium.
- Proteins can be thermodynamically stable but kinetically trapped.

Next, the course turns back to amino acids and asks how side-chain chemistry creates the interactions that make these landscapes possible.
