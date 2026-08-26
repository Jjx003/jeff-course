# Plan — *The Chemistry Structure Papers Assume*

Companion volume to the **Biochem & Org Chem Warm-up** course
(`courses/biochem-warmup`, 23 modules, 6 sections).

## Shape

Five parts, eighteen chapters, plus a Solutions chapter in the back matter.
Reading and coding modules become chapters; quizzes, drills and tests become
end-of-chapter exercises; the two flashcard decks become "Terms to know" lists
closing the parts they cover.

Target: 110–140 pages. Roughly 1.5–2× the course's depth — the book derives what
the course states, adds a second worked example wherever the course shows one,
and carries the history the course had no room for.

## Chapter map

| Ch | Title | From modules | Answers | Hands off to |
|---|---|---|---|---|
| **Part I — What Molecules Are Made Of** |
| 1 | Bonds, Electrons, and Shape | 01 (reading) | Why does connectivity fail to determine behaviour? | The recurring groups that connectivity *does* determine |
| 2 | The Functional Group Alphabet | 02 (quiz) | Which patterns recur, and what does each one do in water? | The one property that varies with the solvent: charge |
| 3 | pKa and Charge State | 03 (coding), 04 (drill) | Given a pH and a pKa, what charge is this group carrying? | The solvent that made charge matter in the first place |
| 4 | Water and the Hydrophobic Effect | 05 (reading), 06 (deck) | Why does burying grease release energy? | Handedness — the other thing water cannot see |
| **Part II — The Backbone** |
| 5 | Handedness | 07 (reading) | Why can a pocket tell two mirror images apart? | The chain those chiral monomers build |
| 6 | The Peptide Unit | 08 (reading) | How many degrees of freedom does a backbone really have? | What the chain does with the freedom it has left |
| 7 | Helices, Sheets, and Turns | 09 (reading), 10 (test) | Which geometries let the backbone satisfy itself? | What holds the finished elements against each other |
| **Part III — Forces and Energetics** |
| 8 | The Noncovalent Ladder | 11 (quiz) | How strong is each weak interaction, and when? | The one interaction strong enough to break the pattern |
| 9 | Cysteine, Redox, and Disulfides | 12 (reading) | When is a covalent crosslink available? | The bookkeeping that decides which state wins |
| 10 | Free Energy and Equilibrium | 13 (coding), 14 (drill) | How do energies become populations? | Why the favoured state is not always the occupied one |
| 11 | Barriers, Rates, and Traps | 15 (reading) | How fast, as opposed to how favoured? | The equilibrium everyone actually reports |
| 12 | Binding and Affinity | 16 (reading) | What does a $K_D$ mean and what does it hide? | The polymers that are not proteins |
| **Part IV — Beyond Proteins** |
| 13 | Nucleic Acids | 17 (reading) | Why is DNA uniform and RNA not? | The environment that inverts every rule so far |
| 14 | Membranes and Membrane Proteins | 18 (reading, first half) | What changes when there is no water? | The part of the molecule that is missing from the file |
| 15 | Glycans | 18 (reading, second half), 21 (deck) | Why is the third biopolymer the one nobody models? | Back to the side chains, with everything in hand |
| **Part V — Putting It Together** |
| 16 | The Twenty Side Chains | 19 (quiz) | What are the axes a substitution moves along? | One substitution at a time |
| 17 | Reading a Mutation | 20 (quiz), 22 (test) | Given a mutation, what happens and why? | Where all of this gets used |
| 18 | What Carries Over | 23 (reading) | Which idea lands where, and what is missing? | — |

Back matter: **Solutions to the Exercises** — every exercise worked, not
answered.

## Where the book goes beyond the course

- **Derivations the course states.** Henderson–Hasselbalch derived from the
  equilibrium rather than quoted (Ch 3); the occupancy hyperbola derived from
  $K_D$ (Ch 12); the $-\tfrac{3}{2}R\ln n$ disulfide loop-entropy estimate
  derived from random-walk end-to-end statistics (Ch 9); $\Delta G^\circ = -RT\ln K$
  derived from the Boltzmann distribution rather than asserted (Ch 10); why
  $i\to i+4$ and not $i\to i+3$ argued from ring geometry (Ch 7).
- **History the course compresses to a sentence.** Pauling's paper strip and the
  non-integer turn; Ramachandran's 1963 hard-sphere calculation; Kauzmann's 1959
  argument for the hydrophobic effect made before any structure existed;
  Watson–Crick's nine hundred words; the 1992 FDA racemate policy.
- **Second examples throughout.** The course gives one; the book gives a
  contrasting case or a non-example — e.g. carbon dioxide as the geometry that
  cancels its dipoles against water that does not; a surface salt bridge worth
  nothing against a buried one worth 87 kJ/mol; $K_M$ as the hyperbola that is
  *not* an affinity.
- **Worked examples with numbers.** At least one per major concept, finished to
  a stated answer: net charge of a real peptide at three pH values; helix
  dimensions from residue count; loop-entropy of a disulfide; occupancy at a
  given dose; melting-temperature reasoning from GC content; ΔΔG of a core
  mutation from volume change.
- **Pitfalls harvested from quiz explanations.** Every `explanation` field in
  the four quizzes, two tests and two drills was read for the misconception it
  records. The load-bearing ones become `pitfall` boxes placed at the point of
  danger, not collected at the end.

## Figures

**Reused from the course** (all 33 SVGs and 12 photographs are copied into
`figures/`; the build converts SVG→PDF). Photographs carry their Commons
attribution at the end of the caption, per
`static/courses/biochem-warmup/ATTRIBUTION.md`.

**Redrawn in TikZ** (the course's Mermaid diagrams do not carry over):

| New figure | Chapter | Replaces / adds |
|---|---|---|
| Three-point attachment | 5 | Mermaid `flowchart LR` in `07/theory.md` |
| The peptide plane, with $\phi$, $\psi$, $\omega$ labelled | 6 | Mermaid backbone sketch in `08/problem.md` |
| Disulfide shuffling and the mispairing trap | 9 | Mermaid `flowchart LR` in `12/problem.md` |
| The folding funnel | 11 | Mermaid `flowchart TD` in `15/theory.md` |
| A phospholipid bilayer in cross-section | 14 | new — the course has a micelle but no bilayer |

**New plots in pgfplots:**

| Plot | Chapter | Why |
|---|---|---|
| Hill curves at $n = 1, 2, 3$ | 12 | The course asserts cooperativity sharpens the switch; the book shows the 81-fold vs 4.3-fold span |

## Deliberate omissions

Carried over from the course's own honest list, and stated in the book's closing
chapter: no machine learning, no experimental methods in depth, no metabolism or
cell biology, no arrow-pushing mechanism, no bioinformatics tooling. The book
adds nothing in those directions — it is the same scope, deeper.
