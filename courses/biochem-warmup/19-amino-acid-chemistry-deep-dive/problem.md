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
plotted against each other, with nothing fitted.

**Key idea:** almost every question about a substitution can be answered by
finding both residues on this plot and asking how far, and in which direction,
the mutation moves.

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
| D ↔ N, E ↔ Q | none — identical hydropathy, near-identical volume | charge changes, which neither axis records |
| G → W | the largest volume jump on the plot | wrecks a core, forbids tight turns |
| K ↔ R | small, both far below the axis | usually conservative; Arg is bulkier and can stack |
| S ↔ A | small, upward | removes a hydrogen bond, keeps the size |
| F ↔ Y | large, downward, at constant volume | adds a hydroxyl and a phosphorylation site |

## Side chains you have met without knowing it

Individual amino acids are not abstractions. Several of them are things people
buy.

**Glutamate is a taste.** Monosodium glutamate is the free amino acid with a
sodium counter-ion, and the umami receptor — a G-protein-coupled receptor called
T1R1/T1R3 — binds glutamate's carboxylate directly. Kikunae Ikeda identified it
in 1908 by extracting it from kombu, which is why the taste was named from the
Japanese *umami*. Parmesan, soy sauce, anchovies, ripe tomatoes and cured ham
are all foods where protein has been broken down and free glutamate has
accumulated. Every "why does aged cheese taste like that" answer is proteolysis
releasing side chains you have been drawing.

**Aspartame is two amino acids.** It is aspartate joined to the methyl ester of
phenylalanine, and that is the whole molecule. It is about 200 times sweeter
than sucrose because the sweet receptor happens to bind it very well.

That is also why diet drinks carry the line *"Phenylketonurics: contains
phenylalanine."* People with **PKU** lack phenylalanine hydroxylase, cannot
convert phenylalanine to tyrosine, and accumulate it to neurotoxic levels. For
them, a sweetener that hydrolyses into phenylalanine is a dose. Newborns in most
countries are screened for this within days of birth, by a heel-prick test that
measures one amino acid.

**Tryptophan did not make you sleepy.** The turkey story is folklore — turkey is
not unusually high in tryptophan, and dietary tryptophan competes with other
large neutral amino acids for the same transporter into the brain, so a
protein-rich meal actually *lowers* its relative uptake. Tryptophan is
nonetheless the precursor of serotonin and melatonin, which is where the story
came from.

**Cysteine in your bread.** L-cysteine is added to industrial dough as a
reducing agent: it breaks gluten's disulfides so the dough relaxes and can be
machined faster. Same chemistry as the perm, applied to a loaf.

Reading substitutions off the property map is also, in essence, what a
substitution matrix such as BLOSUM has learned from alignments. The difference is that BLOSUM measures what evolution tolerates,
which folds in function and codon structure as well as chemistry. Where the two
disagree — a chemically similar pair that alignments rarely swap, or a chemically
odd pair that they do — the disagreement is usually the interesting part.
