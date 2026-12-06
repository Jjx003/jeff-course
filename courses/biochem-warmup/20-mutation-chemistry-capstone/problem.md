## Reason from chemistry to behavior

This capstone quiz asks you to reason from chemistry to protein behavior.

Treat each mutation as a small experiment. Ask:

- Is the residue buried or solvent exposed?
- Does the mutation add or remove charge?
- Does it alter hydrogen bonding, packing, or covalent stabilization?
- Does it change backbone flexibility?
- Could pH or local environment shift the expected protonation state?

These are the habits you will need before the protein-folding track.

## A checklist, in order

The order matters. Location dominates everything else, and answering later
questions before the first one is how people talk themselves into wrong answers.

1. **Where is it?** Buried or exposed. A mutation on the surface is usually worth
   little; the same mutation in a core can be worth 10 kJ/mol or more. If you do
   not know the location, that is the thing to find out first.
2. **How much did the volume change?** Use the property map from the previous
   module. Large increases in a core clash — even G→A, the smallest possible
   increase, can clash at a tightly packed position. Large decreases leave a
   cavity: in the classic T4 lysozyme series, each leucine-to-alanine mutation
   in the core cost about 8 kJ/mol plus 0.10–0.14 kJ/mol per Å³ of cavity
   left behind, 11 to 21 kJ/mol in all.
3. **Did the charge change?** Introducing charge into a core is expensive unless
   something compensates. Removing one partner of a buried salt bridge leaves the
   other unpaired and buried, which is often worse than removing both.
4. **Is a special residue involved?**
   - Losing a **glycine** may forbid a backbone conformation the fold requires,
     because only glycine reaches positive φ comfortably.
   - Gaining a **proline** removes a backbone N–H and locks φ — fatal inside a
     helix or a strand, harmless or helpful in a turn.
   - Losing a **cysteine** may break a disulfide, which costs both the covalent
     link and the unfolded-state entropy it was buying.
   - Losing a **proline** can increase flexibility and speed folding, since
     cis/trans isomerisation is slow.
5. **What about function?** Active sites are frequently *destabilising* by
   design — strained geometry, buried charge, unsatisfied donors — because that
   is what makes them reactive. Stability and function do not move together, and
   a mutation that stabilises a protein can easily kill it.

## One substitution, visible under a microscope

![Blood smear showing crescent-shaped sickled red cells among normal round ones](/courses/biochem-warmup/sickle-cell-smear.jpg)

The crescents in that smear are the result of changing **one residue**.

Position 6 of haemoglobin's β chain is glutamate. In sickle haemoglobin it is
valine. Run the checklist:

1. **Where is it?** On the surface — which by the rule above should make it
   harmless, and for a single molecule it very nearly is. HbS folds normally and
   carries oxygen normally.
2. **Volume?** Barely changed. On the property map from the last module, Glu and
   Val are almost the same size.
3. **Charge?** This is the one. A −1 carboxylate becomes a neutral, nonpolar
   isopropyl group. A hydrophobic patch has appeared on a protein surface where
   there was none.

And that patch happens to match a hydrophobic pocket that already exists on the
surface of a neighbouring deoxygenated haemoglobin. So molecule sticks to
molecule, the chain propagates, and long fibres of polymerised HbS grow inside
the cell and deform it into the shapes above. Deformed cells block capillaries,
which is what causes the pain crises and the organ damage.

Every part of that is chemistry from this course.

**Key idea:** note what the naive reading gets wrong: a *surface* mutation, of
*conservative size*, that is catastrophic — because the property that mattered
was neither location nor bulk but the sudden availability of a nonpolar surface
with a partner waiting for it.

> **And it persists because it is useful.** The sickle allele reaches 10–20%
> frequency in parts of sub-Saharan Africa because a single copy confers
> substantial protection against *Plasmodium falciparum* malaria. Two copies
> cause sickle cell disease. This is textbook heterozygote advantage, and it is
> the reason a demonstrably harmful mutation is common: selection acts on the
> carrier, not on the molecule.

> **Compare ΔF508.** The most common cystic fibrosis mutation deletes a single
> phenylalanine from CFTR. The protein can still function — but it misfolds, is
> caught by cellular quality control, and is degraded before reaching the
> membrane. Same lesson from the other direction: the damage is not in the
> active site, it is in whether the chain reaches its fold at all. The drugs that
> treat it, "correctors" such as lumacaftor and tezacaftor, are small molecules
> that bind the misfolding protein and help it fold. Chaperones you can swallow.

## The trap worth naming

**Pitfall:** the most common mistake is treating a mutation as a change to one
residue. It is a change to an environment.

A large-to-small substitution in a core does not just remove atoms; the
surrounding side chains relax inward, water may enter the cavity, and a
neighbouring hydrogen bond can be lost or gained. This is why single-mutation
stability prediction remains genuinely hard, why measured ΔΔG values scatter, and
why the same substitution can be neutral in one protein and lethal in another.

Answer each question with the mechanism, not just the direction.
