## Equilibrium is a population, not a choice

Biochemical systems are noisy, molecular, and reversible. A protein does not "choose" one shape because it wants to; it samples states, and the lower-free-energy states are more populated at equilibrium.

![Two-state folding equilibrium free-energy diagram](/courses/biochem-warmup/folding-equilibrium.svg)

![Boltzmann populations against energy gap, and folded fraction against folding free energy](/courses/biochem-warmup/boltzmann-and-folding.svg)

Two things in that figure are the whole point of the module.

**Populations fall off fast.** At 310 K a state 6 kJ/mol uphill holds about 9%
of the molecules, and one 15 kJ/mol uphill holds well under 1%. The scale is set
by $RT = 2.58$ kJ/mol ($R$ is the gas constant, $T$ the absolute temperature),
and every 5.9 kJ/mol is another factor of ten. This is why a single mutation
worth a few kJ/mol can effectively empty a conformational state, and why
"minor" energetic changes are not minor.

> **Derivation (one factor of ten):** Two states whose free energies differ by
> $\Delta G$ have population ratio $e^{-\Delta G/RT}$ (the Boltzmann factor,
> defined below). Ask what $\Delta G$ makes that ratio exactly $1/10$:
>
> $$
> e^{-\Delta G/RT} = 10^{-1} \;\Longrightarrow\; \Delta G = RT\ln 10 \approx 2.303\,RT.
> $$
>
> With $R = 0.008314$ kJ mol⁻¹ K⁻¹ that is 5.71 kJ/mol (1.36 kcal/mol) at
> 298 K and 5.93 kJ/mol (1.42 kcal/mol) at 310 K. For the two-state examples
> above: $e^{-6/2.58} = 0.098$, so the uphill state holds $0.098/1.098 \approx 9\%$;
> $e^{-15/2.58} = 0.003$, about 0.3%.

**Marginal stability still looks complete.** A protein with only 20 kJ/mol of
folding stability — a few hydrogen bonds' worth, out of thousands of
interactions — is still over 99.9% folded. The sigmoid is steep, so a protein can
be barely stable by any energetic measure and still appear fully folded in every
assay. That gap between "marginal" and "looks fine" is where a lot of confusion
about protein stability lives.

> **You have denatured a protein this week.** Cooking an egg is the unfolding
> reaction, driven past the point of return. Egg white is about 10% protein,
> mostly ovalbumin, and heat pushes the equilibrium toward the unfolded state —
> at which point the exposed hydrophobic cores of neighbouring molecules find
> each other and aggregate irreversibly. The white turns opaque because the
> aggregates are large enough to scatter light. Nothing you can do returns it,
> because the aggregate is a different, deeper minimum than the native fold, and
> that is a distinction the kinetics module takes apart.
>
> **Ceviche is the same reaction run with acid instead of heat.** Lime juice at
> pH 2 protonates every carboxylate in the fish's proteins, the salt bridges
> holding the folds together disappear, the proteins unfold and aggregate, and
> the flesh turns opaque and firm exactly as if it had been cooked. No energy
> input at all — just a shift of the pH far enough that the folded state is no
> longer the favoured one.
>
> **And a fried egg proves the reaction is not reversible.** Nothing in
> $\Delta G^\circ = -RT\ln K$ says a process has to be reversible in practice.
> Equilibrium thermodynamics tells you which state is favoured; it does not
> promise the system can get back.

In this exercise you will implement four small calculations:

1. Convert a standard free energy change into an equilibrium constant.
2. Convert an equilibrium constant back into $\Delta G^\circ$.
3. Compute Boltzmann probabilities for a list of state energies.
4. Predict the folded fraction for a two-state protein.

Use the gas constant in kJ units:

$$
R = 0.008314462618\ \text{kJ mol}^{-1}\text{K}^{-1}
$$

## Tasks

Implement these functions in `starter/python.py`:

- `equilibrium_constant(delta_g_kj, temperature_k=298.15)`
- `delta_g_from_k(k_eq, temperature_k=298.15)`
- `boltzmann_weights(energies_kj, temperature_k=298.15)`
- `folded_fraction(delta_g_unfolded_minus_folded_kj, temperature_k=298.15)`

For a reaction written in the forward direction, the standard free energy
change $\Delta G^\circ$ (every species at 1 M, or 1 bar for gases) and the
equilibrium constant $K$ (the ratio of product to reactant concentrations once
nothing changes any more) are tied by

$$
\Delta G^\circ = -RT \ln K
$$

> **Derivation ($\Delta G^\circ = -RT\ln K$):** Away from standard conditions,
> the free energy change for converting reactants to products is
> $\Delta G = \Delta G^\circ + RT\ln Q$, where $Q$ is the same concentration
> ratio as $K$ but evaluated at the current, not-yet-equilibrium
> concentrations. A reaction runs while $\Delta G < 0$ and stops when
> $\Delta G = 0$; at that point $Q$ has become $K$. Set $\Delta G = 0$ and
> $Q = K$:
>
> $$
> 0 = \Delta G^\circ + RT\ln K \;\Longrightarrow\; \Delta G^\circ = -RT\ln K, \qquad K = e^{-\Delta G^\circ/RT}.
> $$
>
> The first line of the expected output is this formula at 298.15 K:
> $e^{5.7/2.479} = 9.97$.

For discrete molecular states $i$ with free energies $G_i$, the probability
$p_i$ of finding a molecule in state $i$ is the Boltzmann distribution:

$$
p_i = \frac{e^{-G_i/RT}}{\sum_j e^{-G_j/RT}}
$$

where the sum in the denominator runs over every state $j$ and makes the
probabilities add up to 1.

For two-state folding, this module defines:

$$
\Delta G_{U-F} = G_U - G_F
$$

If $\Delta G_{U-F}$ is positive, the folded state is lower in free energy and should be more populated.

## Expected behavior

Your script should run directly and print a short deterministic report. The reference solution rounds output for display, but your internal functions should use floating-point calculations.

Avoid external packages; the Python standard library is enough.
