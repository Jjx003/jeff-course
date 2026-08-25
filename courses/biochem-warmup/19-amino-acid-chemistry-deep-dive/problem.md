## From names to chemical tools

This quiz checks whether amino-acid names have become chemical tools rather than flashcards.

Focus on side-chain behavior:

- charge near physiological pH
- aromatic and sulfur-containing residues
- hydrogen-bond donors and acceptors
- glycine and proline backbone effects
- phosphorylation and mutation consequences

Some questions ask for the best chemical prediction, not just a category label.

## The two axes that carry most of the answers

![The twenty amino acids plotted by hydropathy against residue volume](/courses/biochem-warmup/amino-acid-property-map.svg)

Two published scales — Kyte–Doolittle hydropathy and Zamyatnin residue volume —
plotted against each other, with nothing fitted. Almost every question about a
substitution can be answered by finding both residues on this plot and asking how
far, and in which direction, the mutation moves.

**Vertically** is chemistry. High on the plot means the residue prefers to be
buried; low means it wants water. Crossing the dashed line is a change of
environment preference, and it is the expensive kind of mutation when the
position is buried.

**Horizontally** is packing. A large move to the right in a core is a steric
clash; a large move to the left leaves a cavity. Both destabilise, and both do
so roughly in proportion to the volume change.

Read the classic substitutions off it directly:

| Substitution | Movement on the plot | Consequence |
|---|---|---|
| I ↔ L ↔ V | almost none | usually tolerated anywhere |
| D ↔ N, E ↔ Q | across the axis at constant volume | charge changes, packing does not |
| G → W | the largest volume jump on the plot | wrecks a core, forbids tight turns |
| K ↔ R | small, both far below the axis | usually conservative; Arg is bulkier and can stack |
| S ↔ A | small, upward | removes a hydrogen bond, keeps the size |
| F ↔ Y | small, downward | adds a hydroxyl and a phosphorylation site |

This is also, in essence, what a substitution matrix such as BLOSUM has learned
from alignments. The difference is that BLOSUM measures what evolution tolerates,
which folds in function and codon structure as well as chemistry. Where the two
disagree — a chemically similar pair that alignments rarely swap, or a chemically
odd pair that they do — the disagreement is usually the interesting part.
