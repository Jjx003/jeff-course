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

The second one is the useful one. **Every factor of ten costs 5.9 kJ/mol** —
in an equilibrium constant, in a dissociation constant, in a rate. Once that
number is memorised, most energetics questions become mental arithmetic:

- A binder improved by 12 kJ/mol got about two orders of magnitude tighter.
- A barrier 30 kJ/mol high runs about $10^5$ times slower than a barrier-free
  process.
- A conformation 6 kJ/mol uphill is populated at roughly 10%.

**The relations being drilled**

| From | To | Relation |
|---|---|---|
| $\Delta G^\circ$ | $K$ | $K = e^{-\Delta G^\circ/RT}$ |
| $\Delta G$ | $K_D$ | $\Delta G = RT\ln K_D$ |
| Energy gap | population | $p = \dfrac{e^{-\Delta G/RT}}{1 + e^{-\Delta G/RT}}$ |
| Barrier | rate | $k = A e^{-E_a/RT}$, $A \approx 10^{13}\ \mathrm{s^{-1}}$ |
| $[L]$ and $K_D$ | occupancy | $\theta = \dfrac{[L]}{K_D + [L]}$ |

**Answer format**

Whole numbers unless the prompt asks for decimals. Work at 310 K throughout
unless a question names another temperature.

![Boltzmann populations and two-state folding](/courses/biochem-warmup/boltzmann-and-folding.svg)

The left panel is the population question and the right panel is the folding
question, which are the same equation with different labels on the states.
