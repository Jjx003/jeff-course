# Study guide

## Open a real entry

Pick any PDB entry with a resolution worse than 3 Å and look at the header before
the coordinates. Find: the method, the resolution, $R$ and $R_{\text{free}}$,
the number of missing residues, and the B-factor range. Then ask yourself which
atoms in that file you would be willing to use as a regression target.

Do it a second time for an NMR entry with 20 models. Compute, informally, how far
apart the models are in a loop versus in the core. That spread is the honest
uncertainty estimate that a single-conformation crystallographic entry does not
give you.

## Retrieval prompts

- What physical quantity does each of the three techniques measure?
- Why does losing phases destroy more information than losing amplitudes?
- Name two ways crystallographers obtain phases, and say which one AlphaFold2
  affected.
- What is the FSC 0.143 criterion measuring, and what can make it lie?
- Why are stereochemical restraints necessary at 3.5 Å but less so at 1.5 Å?
- Give three systematic biases in the PDB and name a downstream consequence of
  each.

## Common traps

- **Resolution as accuracy.** Resolution is about the data's frequency content.
  A well-determined backbone and badly determined side chains coexist in one
  number.
- **Assuming a deposited conformation is *the* conformation.** It is one state,
  under one set of conditions, possibly shaped by crystal packing or by the
  ligand that made the sample behave.
- **Treating missing residues as an error in the file.** They are a measurement:
  that region was disordered.
- **Ignoring B-factors when building training sets.** All atoms are not equally
  well determined, and loss functions that pretend otherwise are fitting noise
  in the flexible regions.
- **Counting redundant PDB entries as independent examples.** Clustering changes
  the effective dataset size by an order of magnitude.
- **Thinking cryo-EM has a phase problem.** It does not; its difficulties are
  pose, noise, and the CTF.

## Numbers worth carrying

| Quantity | Value |
|---|---|
| PDB entries | $\sim 2.6 \times 10^5$ (passed 250,000 in March 2026) |
| Whole archive | mostly crystallographic (roughly four in five); NMR $\sim 6\%$ |
| 2025 depositions: crystallography / 3DEM / NMR | $53\%$ / $45\%$ / $1.3\%$ |
| PDB clustered at 40% identity | a few tens of thousands of clusters |
| Cryo-EM resolution criterion | FSC $=0.143$ between independent half-maps |
| Backbone becomes traceable | around 4 Å |
| Side chains become interpretable | around 3 Å |

## Productive extension

Read the validation report for a structure that was later corrected or retracted
— the crystallography literature has several well-documented cases. Ask what
signal in the deposited data should have flagged the problem, and whether an
automated model-building system (module 20) would have made the same mistake or
a different one. This is the best available preparation for thinking clearly
about what "automated model building" is being trusted to do.
