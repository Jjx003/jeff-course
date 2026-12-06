## Predict charge from pH and pKa

Many biomolecules change charge when pH changes. A carboxylic acid can lose a
proton and become negative. An amine can gain a proton and become positive.
Proteins contain many such groups, so even a simple pH shift can change
solubility, binding, and folding stability.

![Amino-acid charge versus pH curve](/courses/biochem-warmup/glycine-titration-curve.svg)

In this exercise, you will implement a small charge calculator: given a pH
and a list of ionizable groups, predict the average charge each group carries.
The tool for that is the Henderson-Hasselbalch relationship.

For an acidic group, the proton comes and goes in the equilibrium

$$
\mathrm{HA \rightleftharpoons H^+ + A^-}
$$

**Definition (acid dissociation constant):** $K_a = [\mathrm{H^+}][\mathrm{A^-}]/[\mathrm{HA}]$,
the equilibrium constant for losing the proton, with square brackets meaning
molar concentration. Because $K_a$ spans many powers of ten it is quoted as
$\mathrm{p}K_a = -\log_{10} K_a$, on the same scale as
$\mathrm{pH} = -\log_{10}[\mathrm{H^+}]$.

What fraction $f_\mathrm{prot}$ of the group still holds its proton at a
given pH? The answer is

$$
f_\mathrm{prot} = \frac{1}{1 + 10^{\mathrm{pH} - \mathrm{p}K_a}}
$$

> **Derivation (fraction protonated from $K_a$):** The protonated fraction is
> $f_\mathrm{prot} = [\mathrm{HA}]/([\mathrm{HA}] + [\mathrm{A^-}])$. Divide top
> and bottom by $[\mathrm{HA}]$ and use the definition of $K_a$ to replace the
> ratio $[\mathrm{A^-}]/[\mathrm{HA}]$ by $K_a/[\mathrm{H^+}]$:
>
> $$
> f_\mathrm{prot} = \frac{1}{1 + [\mathrm{A^-}]/[\mathrm{HA}]} = \frac{1}{1 + K_a/[\mathrm{H^+}]}.
> $$
>
> Now write both quantities as powers of ten: $K_a = 10^{-\mathrm{p}K_a}$ and
> $[\mathrm{H^+}] = 10^{-\mathrm{pH}}$, so $K_a/[\mathrm{H^+}] = 10^{\mathrm{pH} - \mathrm{p}K_a}$.
> That is the formula. Taking $\log_{10}$ of the ratio instead gives the
> familiar form $\mathrm{pH} = \mathrm{p}K_a + \log_{10}([\mathrm{A^-}]/[\mathrm{HA}])$.
> Each pH unit above the pKa multiplies $[\mathrm{A^-}]/[\mathrm{HA}]$ by ten:
> at $\mathrm{pH} = \mathrm{p}K_a$ the group is 50% protonated, one unit above
> it 9.1%, two units above it 0.99%.

The expected charge of an acidic group is then:

$$
q_\mathrm{acid} = -1 \cdot (1 - f_\mathrm{prot})
$$

For a basic group, the pKa is quoted for its protonated (conjugate acid)
form:

$$
\mathrm{BH^+ \rightleftharpoons B + H^+}
$$

so the same derivation applies unchanged, and the protonated fraction is now
the positively charged form:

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
- **Net charge at the working pH is what determines behaviour,** not the pI
  itself.

**Key idea:** compare the pH to the pI. A protein at a pH above its pI carries
net negative charge and binds an anion exchanger; at a pH below its pI it
carries net positive charge and binds a cation exchanger. This one comparison
decides most purification strategy.

## Where you have already seen this

![Red cabbage extract in bottles at a range of pH values, running from red through purple and blue to green and yellow](/courses/biochem-warmup/cabbage-ph-indicator.jpg)

Those bottles all contain the same pigment. Red cabbage is full of
anthocyanins, molecules whose conjugated ring system gains and loses protons at
several different pKa values — and because protonation changes where the
electrons are delocalised, it changes which wavelengths the molecule absorbs.
Red in acid, purple near neutral, blue-green in base, yellow when strongly
alkaline. The function you are about to write is what determines the colour.

That is the same chemistry as every pH strip and every indicator dye. It is also
why this shows up constantly outside the lab:

> **Lemon on fish.** Fish goes off by accumulating trimethylamine, a volatile
> base with a pKa near 9.8. Squeeze a lemon on it and the pH drops to about 2;
> Henderson–Hasselbalch then puts essentially all of it in the protonated
> ammonium form, which is charged, non-volatile, and therefore cannot reach your
> nose. The smell does not go away. It stops evaporating.

> **Why aspirin is absorbed in the stomach.** Acetylsalicylic acid has a pKa
> around 3.5. In stomach acid at pH 2 it is mostly neutral, and neutral
> molecules cross membranes; in blood at pH 7.4 it is over 99.9% ionised and
> stays put. The same rule governs which drugs can be taken orally at all, and
> it is why "pKa" appears on the first page of every medicinal-chemistry paper.

> **Your blood is a buffer, and you can move it by breathing.** Blood is held
> between pH 7.35 and 7.45 by the CO₂/bicarbonate couple. Hyperventilating blows
> off CO₂, the equilibrium shifts, and blood pH rises — the tingling and
> light-headedness that follows is respiratory alkalosis, a Henderson–Hasselbalch
> problem happening to you in real time. A shift of 0.4 units in either
> direction is a medical emergency, which is a good sense of how tightly a
> living system has to hold a pH.

> **The ocean is a titration in progress.** Dissolved CO₂ has pushed surface
> ocean pH down by about 0.1 unit since the industrial revolution. That sounds
> small; it is a 26% increase in H⁺ concentration, because the scale is
> logarithmic. It matters chemically because it shifts the carbonate equilibrium
> away from the form that shells and coral skeletons are built from.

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
