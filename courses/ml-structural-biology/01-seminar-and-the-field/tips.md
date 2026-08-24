# Study guide

## Build the habit now

Pick any paper from the reading list in the theory notes — one you have not
read. Spend twenty minutes and produce exactly five sentences:

1. Before this paper, the best approach was ___, and it failed at ___.
2. The load-bearing idea is ___.
3. Without that idea, the method would ___.
4. This makes ___ newly possible.
5. The claim I would push back on is ___, because the evidence only shows ___.

If sentence 2 takes more than one sentence, you have probably described the
system rather than the contribution. If sentence 5 is blank, you have not
finished reading.

## Retrieval prompts

- Name the four problems and, for each, what is given and what is unknown.
- Why does a pair representation show up in architectures for all four?
- What is the ratio of known sequences to experimentally determined structures,
  to the nearest order of magnitude?
- Distinguish invariance from equivariance, and give one architecture that
  achieves each.
- Why did AlphaFold3 abandon an equivariant decoder, and what did it keep?
- What does a resolution of 3.5 Å tell you about what is visible in the map?

## Common traps

- **Treating a PDB entry as an observation.** It is a model refined against
  data. Every "ground truth" comparison in this field is model-versus-model.
- **Reading resolution as accuracy.** They are different quantities; a 3 Å map
  can support a well-placed backbone and badly placed side chains at the same
  time.
- **Assuming prediction and determination are the same task with different
  inputs.** Determination has to solve for the pose of every image as well as
  the structure; that joint estimation is the entire difficulty.
- **Believing an architecture's inductive bias is what made it work.** Sometimes
  it is; sometimes ablations show the bias was worth less than the data it was
  compensating for. Look for the ablation table before deciding.
- **Comparing benchmark numbers across papers.** Different target sets,
  different MSA depths, different definitions of the same metric name. Compare
  within a paper, or within a CASP round, and be suspicious otherwise.

## Vocabulary to have ready

*residue, backbone, side chain, MSA, homolog, contact, fold, conformation,
ensemble, apo/holo, pose, density map, resolution, refinement, B-factor, pLDDT,
PAE, GDT_TS, lDDT, TM-score, RMSD.*

Several are defined in later modules, but if more than five are unfamiliar,
module 2 and module 3 are the right places to slow down.

## Productive extension

Take a paper from 2018 and one from 2024 addressing the same problem — for
instance contact prediction versus all-atom cofolding. Line up their evaluation
sections side by side. What changed about which numbers count as evidence? The
answer is usually more interesting than what changed about the architectures,
and it is the part of a field's history that review articles skip.
