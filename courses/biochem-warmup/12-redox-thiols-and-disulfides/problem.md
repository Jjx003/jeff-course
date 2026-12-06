## Cysteine is a chemical switch

Cysteine looks modest: its side chain is a thiol, written $-SH$. But that
thiol can lose a proton, attack electrophiles, coordinate metals, and form
disulfide bonds. Because of that, cysteine often acts as a catalytic residue,
a redox sensor, or a structural staple.

The key pair is:

$$
R-SH \leftrightarrow R-S^- + H^+
$$

**Definition (thiol and thiolate):** the neutral, protonated form $R-SH$ is a
**thiol**; the deprotonated anion $R-S^-$ is a **thiolate**. The thiolate is
much more nucleophilic — more eager to donate its electron pair to an
electron-poor atom — and so much more reactive.

## Cysteine thiolate pKa

A free cysteine side-chain thiol has a pKa around 8.3. At physiological pH,
some fraction is deprotonated, but most is neutral unless the protein
environment shifts the pKa.

Proteins can stabilize the thiolate form by placing cysteine near positive
charges, hydrogen-bond donors, metal ions, or other polar groups. Catalytic
cysteines often have lowered pKa values so that the reactive thiolate is
available near neutral pH.

## Oxidation and reduction

Two cysteine thiols can be oxidized to form a **disulfide bond**:

![Cysteine thiols oxidize to a disulfide and reduce back](/courses/biochem-warmup/disulfide-redox.svg)

$$
2R-SH \rightarrow R-S-S-R + 2H^+ + 2e^-
$$

Reduction reverses the process:

$$
R-S-S-R + 2H^+ + 2e^- \rightarrow 2R-SH
$$

A disulfide is covalent, unlike the noncovalent contacts from the previous
module. It can strongly constrain a protein's fold by tying two parts of the
chain together.

## Where disulfides form

Cell compartments have different redox environments:

- The **cytosol** is generally reducing. Disulfide bonds are usually not
  stable there, and cysteines tend to remain reduced.
- The **secretory pathway** and extracellular space are more oxidizing.
  Disulfide bonds are common in secreted proteins, membrane-protein domains,
  antibodies, and peptide hormones.

This environmental difference is not just trivia. A protein designed to be
secreted may rely on disulfides for stability, while a cytosolic protein may
use cysteine for catalysis or regulation without forming permanent disulfide
bonds.

Two numbers make the compartment difference concrete. The cytosol holds
glutathione at 1–10 mM with a reduced-to-oxidised ratio around 100:1, giving a
redox potential near −230 mV. The endoplasmic reticulum runs the same couple at
roughly 3:1, near −180 mV, and carries dedicated machinery — Ero1 and protein
disulfide isomerase — to install and correct disulfides. Fifty millivolts is the
difference between a compartment where disulfides survive and one where they do
not.

**Key idea:** a predicted cytosolic protein with structural disulfides is a
prediction to question. So is a
designed sequence that puts cysteine pairs into a protein intended for
intracellular expression. This is one of the few places where knowing the
destination compartment lets you rule out a structural model on chemistry alone.

## Disulfides stabilize by reducing freedom

A disulfide bond can stabilize a folded protein by reducing the number of
unfolded conformations available to the chain. If two distant segments are
tethered, the unfolded state has less entropy. That can make the folded state
relatively more favorable.

![C-alpha trace of crambin with its three disulfides measured from coordinates](/courses/biochem-warmup/crambin-disulfides.svg)

Crambin is the cleanest illustration available. It is 46 residues — small enough
that a fold this size would barely hold together on noncovalent interactions
alone — and it carries three disulfides, at Cys3–Cys40, Cys4–Cys32 and
Cys16–Cys26. The measured S–S distances are 2.00, 2.03 and 2.05 Å, which is the
standard disulfide length and a useful sanity check on any structure that claims
to contain one.

Notice what the pairings do. They connect residues 37, 28 and 10 apart in
sequence, stapling together parts of the chain that sequence proximity would
never bring near each other. That is the entropic argument made physical: the
unfolded state of this protein is not a random coil, because three covalent
tethers forbid most of it.

The stabilisation is quantifiable. Closing a loop of $n$ residues lowers the
unfolded chain's entropy by roughly $\frac{3}{2}R\ln n$ (with $R$ the gas
constant, 8.314 J mol⁻¹ K⁻¹), which works out to something like 10–20 kJ/mol
of stabilisation for typical loop sizes — a large fraction of a small
protein's entire stability budget from a single bond.

> **Derivation (where $\frac{3}{2}R\ln n$ comes from):** Model the unfolded
> chain as a random walk of $n$ steps of length $b$. The end-to-end vector is
> then Gaussian with mean-square length $nb^2$, so the probability that the two
> cysteines happen to sit within a small bonding volume $v$ of each other is
>
> $$
> P \approx v\left(\frac{3}{2\pi n b^2}\right)^{3/2} \propto n^{-3/2}.
> $$
>
> Entropy is $R\ln$ of the number of allowed conformations, and the disulfide
> keeps only the fraction $P$ of them, so $\Delta S_\mathrm{unfolded} = R\ln P = \mathrm{const} - \frac{3}{2}R\ln n$.
> The folded state already holds the two cysteines together, so it loses almost
> nothing; the whole loss falls on the unfolded state and makes folding more
> favorable by $T\cdot\frac{3}{2}R\ln n$. At 310 K that term alone is 8.9 kJ/mol
> for $n = 10$ and 14.3 kJ/mol for $n = 40$ — longer loops pay more, but only
> logarithmically.

Disulfides also help maintain specific extracellular structures where the
environment is harsh: variable pH, proteases, dilution, and mechanical stress.
Crambin is a plant seed protein, and secreted proteins are exactly where
disulfides are found, for the compartment reason above.

## You have paid money to have this chemistry done to you

![Scanning electron micrograph comparing a fine merino wool fibre with a thicker human hair, both showing overlapping surface scales](/courses/biochem-warmup/hair-and-wool-sem.jpg)

Both fibres above are keratin, and keratin is the most heavily
disulfide-crosslinked protein most people encounter. Hair is roughly 15–18%
cystine by residue in some fractions; the crosslinks are what make it a fibre
rather than a smear.

A **permanent wave** is the two-step reaction from the top of this module,
performed on a head:

1. **Reduce.** A thiol reagent — historically ammonium thioglycolate, and yes,
   that is what the smell is — breaks the disulfides. The keratin chains can now
   slide past each other.
2. **Reshape.** The hair is held on curlers in the desired geometry.
3. **Oxidise.** Hydrogen peroxide or air re-forms the disulfides, now in *new*
   pairings that lock in the new shape.

It is permanent in the sense that covalent bonds are permanent: the curl grows
out, it does not wash out. Chemical straightening is the identical reaction with
the hair held flat. "Relaxers" based on strong base such as sodium hydroxide
break the disulfides by a harsher route — they convert many of them into
lanthionine crosslinks that cannot be reduced back — which is why they damage
hair more.

> **Why hair smells terrible when it burns.** Cysteine and methionine are the
> only sulfur-containing amino acids among the standard twenty, and heating
> them releases hydrogen
> sulfide, sulfur dioxide, and assorted thiols — the same class of compounds
> from the functional-groups module, detectable at parts per billion.

> **And why old boiled eggs go green.** Heat drives H₂S out of the egg white's
> cysteines; it meets iron from the yolk at the interface and deposits a thin
> ring of iron(II) sulfide. Harmless, and entirely a cysteine phenomenon. Cool
> the egg quickly and the ring does not form.

> **Disulfides are also how you get bitten.** Cone snail conotoxins are tiny
> peptides — often 10 to 40 residues — with two to four disulfides packed into
> them, and many snake venom toxins are small proteins of 60 to 75 residues
> cross-linked just as densely. A peptide that small has almost no
> hydrophobic core to fold around, so the disulfides *are* the fold. That makes
> them extraordinarily stable: resistant to proteases, to heat, and to stomach
> acid. It is also why they are attractive drug scaffolds, and why one of them,
> ziconotide, is an approved analgesic.

## Mispairing

Disulfides are powerful, but they can also go wrong. A protein with several
cysteines may form incorrect pairings. These **mispairings** can trap
misfolded states or slow folding.

Cells use folding helpers such as protein disulfide isomerases to reshuffle
incorrect disulfides until the native pattern is reached.

```mermaid
flowchart LR
    reduced["reduced cysteines"] --> mixed["mixed pairings"]
    mixed --> native["native disulfide pattern"]
    mixed --> wrong["mispairing trap"]
    wrong --> mixed
```

## Recap

- Cysteine can exist as a neutral thiol or reactive thiolate.
- Protein environments can shift cysteine pKa and tune reactivity.
- Oxidation forms disulfides; reduction breaks them.
- The cytosol is generally reducing, while secretory and extracellular spaces
  are more oxidizing.
- Disulfides can stabilize folded proteins but can also mispair during
  folding.

These ideas prepare you for protein folding because disulfides are one of the
few common covalent constraints superimposed on the mostly noncovalent folding
problem.
