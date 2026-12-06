## One currency, many names

Free energy, equilibrium constants, populations, dissociation constants, and
rates are the same information in five notations. A paper will state a result in
whichever one suits it and expect you to convert on the fly. This drill makes
that conversion automatic.

**The two constants to carry**

At 310 K (body temperature):

$$
RT = 2.58\ \mathrm{kJ/mol}, \qquad RT\ln 10 = 5.9\ \mathrm{kJ/mol}
$$

Here $R = 8.314$ J mol⁻¹ K⁻¹ is the gas constant and $T$ the absolute
temperature.

**Key idea:** every factor of ten costs 5.9 kJ/mol — in an equilibrium
constant, in a dissociation constant, in a rate. Each of those quantities is
$e^{-(\text{free energy})/RT}$ times a constant, so multiplying it by ten means
shifting the free energy by $RT\ln 10 = 2.58 \times 2.303 = 5.9$ kJ/mol
(1.42 kcal/mol; at 298 K it is 5.7 kJ/mol, 1.36 kcal/mol).

Once that number is memorised, most energetics questions become mental
arithmetic:

- A binder improved by 12 kJ/mol got about two orders of magnitude tighter.
- A barrier 30 kJ/mol high runs about $10^5$ times slower than a barrier-free
  process.
- A conformation 6 kJ/mol uphill is populated at roughly 9%.

**The relations being drilled**

Each row converts one notation into another. $\Delta G^\circ$ is a standard
free energy change, $K$ an equilibrium constant, $K_D$ a dissociation
constant in molar units (divided by the 1 M standard state inside the
logarithm), $E_a$ an activation energy, $A$ the Arrhenius prefactor, $k$ a
rate constant, $[L]$ the free ligand concentration and $\theta$ the fraction
of binding sites occupied. The derivations live in the thermodynamics,
kinetics and binding modules.

| From | To | Relation |
|---|---|---|
| $\Delta G^\circ$ | $K$ | $K = e^{-\Delta G^\circ/RT}$ |
| $\Delta G$ | $K_D$ | $\Delta G = RT\ln K_D$ |
| Energy gap | population | $p = \dfrac{e^{-\Delta G/RT}}{1 + e^{-\Delta G/RT}}$ |
| Barrier | rate | $k = A e^{-E_a/RT}$, $A \approx 10^{13}\ \mathrm{s^{-1}}$ |
| $[L]$ and $K_D$ | occupancy | $\theta = \dfrac{[L]}{K_D + [L]}$ |

> **Why 5.9 kJ/mol is worth memorising.** Carbon monoxide binds haemoglobin
> roughly 200–250 times more tightly than oxygen does — about 14 kJ/mol,
> between two and three orders of magnitude, and enough to kill someone in
> their sleep. An antibody that matures from micromolar to picomolar over the
> weeks of an immune response has gained six orders, about 36 kJ/mol. An
> enzyme that speeds a reaction by 10¹⁰ has lowered a barrier by roughly
> 60 kJ/mol. Every one of those headline numbers is this conversion, and once you
> can do it in your head you can sanity check a claim while you are still reading
> the abstract.

**Answer format**

Whole numbers unless the prompt asks for decimals. Work at 310 K throughout
unless a question names another temperature.

![Boltzmann populations and two-state folding](/courses/biochem-warmup/boltzmann-and-folding.svg)

The left panel is the population question and the right panel is the folding
question, which are the same equation with different labels on the states.
