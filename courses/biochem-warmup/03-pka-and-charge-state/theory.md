## Henderson-Hasselbalch intuition

The Henderson-Hasselbalch equation is usually written:

$$
\mathrm{pH} = \mathrm{p}K_a + \log_{10}\left(\frac{[\mathrm{A^-}]}{[\mathrm{HA}]}\right)
$$

Here $[\mathrm{A^-}]$ and $[\mathrm{HA}]$ are the concentrations of the
deprotonated and protonated forms, and $\mathrm{p}K_a = -\log_{10} K_a$ is the
pH at which they are equal (the derivation is in the problem tab). It says
that pH compares the solution's proton availability to a group's pKa.

- If $\mathrm{pH} = \mathrm{p}K_a$, the group is 50% protonated.
- If $\mathrm{pH} < \mathrm{p}K_a$, protonated forms are favored.
- If $\mathrm{pH} > \mathrm{p}K_a$, deprotonated forms are favored.

The same fraction formula works for acids and bases:

$$
f_\mathrm{prot} = \frac{1}{1 + 10^{\mathrm{pH} - \mathrm{p}K_a}}
$$

The difference is what protonation means for charge.

## Acids and bases have opposite charge logic

For an acidic group such as a carboxyl:

```text
R-COOH  <->  R-COO^- + H^+
neutral      negative
```

Protonated means neutral; deprotonated means negative.

For a basic group such as an amine:

```text
R-NH3^+  <->  R-NH2 + H^+
positive      neutral
```

Protonated means positive; deprotonated means neutral.

**Pitfall:** "protonated" does not mean "charged". A protonated carboxyl is
neutral; a protonated amine is positive. Decide which kind of group you have
before you turn $f_\mathrm{prot}$ into a charge.

So:

$$
q_\mathrm{acid} = -(1 - f_\mathrm{prot})
$$

$$
q_\mathrm{base} = f_\mathrm{prot}
$$

## Amino acid charge intuition

At about pH 7:

- Asp and Glu are usually negative.
- Lys and Arg are usually positive.
- His is partly protonated and often sensitive to local environment.
- Cys and Tyr are usually neutral, but can lose protons at high pH or in
  special active sites.
- Protein termini matter for short peptides but are a smaller fraction of a
  large protein.

Real proteins are not just sums of isolated pKa values. Burial, nearby charges,
hydrogen bonds, and metal ions can shift pKa dramatically. Still, this isolated
model is the baseline you need before interpreting more complex behavior.

## How far pKa values actually shift

The model you are implementing treats every group as if it were a free amino
acid in water. Inside a protein it is not, and the size of the discrepancy is
worth knowing, because it is the difference between a useful approximation and a
wrong answer.

| Situation | Direction | Typical size |
|---|---|---|
| Acid buried near another negative charge | up | +1 to +2 |
| Acid buried near a positive charge | down | −1 to −2 |
| Base buried in a nonpolar pocket | down | −1 to −3 |
| Group at a helix N-terminus (dipole) | down for acids | −0.5 to −1.5 |
| Fully desolvated with no compensation | strongly toward the uncharged form | 3 or more |

The extremes are startling. The classic engineered case is Lys66 buried in the
core of staphylococcal nuclease, whose pKa drops from 10.4 to about 5.7 — a
shift of nearly five units, which is a factor of $10^5$ in the equilibrium.
Catalytic cysteines are routinely tuned from 8.3 down to 4–5, which is how a
protein makes one cysteine among hundreds thousands of times more reactive than
the rest.

**Key idea:** a protein interior destabilises charge, so burial pushes every
group toward its neutral form. Acids get harder to deprotonate
(pKa up), bases get harder to protonate (pKa down), unless a counter-charge or
hydrogen-bond network pays the bill.

This matters directly for anything computational. A structure prediction gives
you atom positions, not protonation states, and the protonation state has to be
assigned separately — by an empirical solver such as PROPKA or a
Poisson–Boltzmann calculation — before a simulation or a docking run can start.
Histidine is the usual troublemaker: its pKa sits near physiological pH, it has
two possible tautomers when neutral, and getting the choice wrong flips a
hydrogen bond donor into an acceptor.
