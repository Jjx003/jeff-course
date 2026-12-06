## Enthalpy, entropy, and water release

The sign of a process is summarized by Gibbs free energy:

$$
\Delta G = \Delta H - T\Delta S
$$

Here $\Delta H$ is the enthalpy change, $\Delta S$ the entropy change and $T$
the absolute temperature. A process is favorable when $\Delta G < 0$. Hydrogen bonds often contribute
favorable enthalpy ($\Delta H < 0$), while releasing constrained water can
contribute favorable entropy ($\Delta S > 0$).

The hydrophobic effect is a useful example because it is often misunderstood.
Two nonpolar surfaces coming together may have weak van der Waals attraction,
but the larger payoff is frequently that water molecules near those surfaces
become less constrained when exposed area decreases.

## Hydrogen bonds must be replaced

A polar group in water can usually hydrogen-bond with water. If that group is
buried inside a protein, those water contacts are lost. For burial to be
favorable, the protein often needs to replace them with internal hydrogen bonds
or electrostatic contacts.

**Key idea:** burial is a trade, not a gift. A buried polar atom whose
hydrogen-bonding partners are not replaced is energetically expensive, so in
structure analysis an unsatisfied buried donor or acceptor is a red flag
unless the environment is unusual.

## Surface area intuition

The hydrophobic contribution is often approximated as scaling with buried
nonpolar surface area:

$$
\Delta G_\mathrm{hydrophobic} \propto -\Delta A_\mathrm{nonpolar}
$$

where $\Delta A_\mathrm{nonpolar}$ is the amount of nonpolar area removed from
contact with water. This is only a model, but it explains why compact packing
matters.

The proportionality constant matters if you want to use this quantitatively. The
commonly quoted value is about **0.1 kJ/mol per Å² of buried nonpolar surface**,
sometimes given as 25 cal/mol/Å². A leucine side chain buries roughly 150 Å², so
it is worth on the order of 15 kJ/mol — comparable to the entire net stability
of a small protein, and a useful check on why hydrophobic core mutations are so
often lethal to a fold.

**Pitfall:** treat this number with two warnings. It is fitted, and different
fits differ by a factor of two. And it silently includes the van der Waals contribution as well
as the solvent term, because both scale with contact area, which is part of why
the enthalpy/entropy decomposition of the hydrophobic effect stayed contested
for so long.

## Numbers to carry

| Quantity | Value |
|---|---|
| Hydrogen bond in water, net | 4–8 kJ/mol |
| Hydrogen bond heavy-atom distance | 2.8–3.2 Å |
| Buried nonpolar surface | ~0.1 kJ/mol per Å² |
| $\Delta H$ of benzene transfer at 295 K | ≈ 0 |
| $\Delta G$ of benzene transfer at 310 K | ~19 kJ/mol |
| Water's own hydrogen bonds per molecule, liquid | ~3.5 on average |
| Lifetime of one water–water hydrogen bond | ~1 ps |

That last row is worth a moment. The network is not a structure; it is a
statistical description of something completely rearranging a trillion times a
second. "Ordered water" means a shifted distribution of orientations, not a
frozen cage.

## Protein-folding preview

Protein folding balances many terms at once:

- backbone conformational entropy resists folding.
- hydrophobic burial favors compact states.
- hydrogen bonds and salt bridges can stabilize specific geometries.
- steric clashes reject impossible arrangements.
- side-chain packing selects among compact alternatives.

Water is involved in every one of those terms because the unfolded and folded
states expose different surfaces to solvent.
