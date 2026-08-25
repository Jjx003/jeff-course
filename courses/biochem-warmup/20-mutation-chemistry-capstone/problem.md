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
   module. Large increases in a core clash; large decreases leave a cavity worth
   roughly 1 kJ/mol per Å³ removed. Cavities are the reason G→A in a tightly
   packed position can be destabilising even though alanine is tiny.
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

## The trap worth naming

The most common mistake is treating a mutation as a change to one residue. It is
a change to an environment.

A large-to-small substitution in a core does not just remove atoms; the
surrounding side chains relax inward, water may enter the cavity, and a
neighbouring hydrogen bond can be lost or gained. This is why single-mutation
stability prediction remains genuinely hard, why measured ΔΔG values scatter, and
why the same substitution can be neutral in one protein and lethal in another.

Answer each question with the mechanism, not just the direction.
