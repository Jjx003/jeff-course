## Predict charge from pH and pKa

Many biomolecules change charge when pH changes. A carboxylic acid can lose a
proton and become negative. An amine can gain a proton and become positive.
Proteins contain many such groups, so even a simple pH shift can change
solubility, binding, and folding stability.

![Amino-acid charge versus pH curve](/courses/biochem-warmup/glycine-titration-curve.svg)

In this exercise, you will implement a small charge calculator using the
Henderson-Hasselbalch relationship.

For an acidic group:

$$
\mathrm{HA \rightleftharpoons H^+ + A^-}
$$

the protonated fraction is:

$$
f_\mathrm{prot} = \frac{1}{1 + 10^{\mathrm{pH} - \mathrm{p}K_a}}
$$

The expected charge of an acidic group is then:

$$
q_\mathrm{acid} = -1 \cdot (1 - f_\mathrm{prot})
$$

For a basic group:

$$
\mathrm{BH^+ \rightleftharpoons B + H^+}
$$

the same protonated fraction gives the positively charged form:

$$
q_\mathrm{base} = +1 \cdot f_\mathrm{prot}
$$

## Net charge and the isoelectric point

Summing those per-group charges over a whole molecule gives a net charge that
varies smoothly with pH. The pH at which the sum crosses zero is the
**isoelectric point**, $\mathrm{p}I$.

![Net charge against pH for four amino acids, with computed isoelectric points](/courses/biochem-warmup/net-charge-and-pi.svg)

Those curves are the function you are about to write, evaluated on four amino
acids with their measured pKa values. Nothing is fitted; the isoelectric points
in the figure are the zero crossings of the computed curve, and they land on the
textbook values — glycine 5.97, glutamate 3.22, histidine 7.58, lysine 9.74 —
because the textbook values are computed the same way.

Two readings worth taking from it:

- **The pI is the average of the two pKa values that bracket the neutral
  species,** not the average of all of them. For glycine that is
  $(2.34 + 9.60)/2$; for glutamate, with a second acidic group, the neutral
  form is bracketed by 2.19 and 4.25.
- **Net charge at pH 7.4 is what determines behaviour,** not the pI itself. A
  protein above its pI carries negative charge and binds an anion exchanger; a
  protein below its pI carries positive charge. This one comparison decides most
  purification strategy.

## Your task

Complete `protonated_fraction`, `group_charge`, and `net_charge`.

The starter file contains a small set of ionizable groups:

- N-terminus: basic, pKa 9.0
- C-terminus: acidic, pKa 2.2
- Asp/Glu: acidic side chains
- Lys/Arg/His: basic side chains
- Cys/Tyr: weak acidic side chains

The script prints charge estimates for short peptide-like collections of
groups at pH 2.0, 7.0, and 12.0. Values are rounded to three decimals so the
expected output is deterministic.

## Constraints

- Use only the Python standard library.
- Treat each group independently.
- Return fractional expected charges, not just integer majority states.
- Do not special-case the sample molecules; implement the general functions.
