# Study guide

## Do the arithmetic yourself

Redo the Levinthal estimate for a 300-residue protein with 3 states per residue
and a $10^{-13}$ s sampling time, then again with 2.5 states.

> **Answer (Levinthal at L = 300):** $3^{300} = 10^{143.1}$ conformations, so
> $10^{130}$ s, or about $4\times10^{122}$ years. With 2.5 states,
> $2.5^{300} = 10^{119.4}$, giving about $8\times10^{98}$ years. The answer moved
> by 24 orders of magnitude and the conclusion did not move at all. That
> insensitivity is the actual lesson: the argument is not about the count.

Then do the Boltzmann arithmetic. At 300 K with $RT = 2.5$ kJ/mol, what fraction
of molecules sit in a state $7.5$ kJ/mol above the minimum, relative to the
minimum? What about $15$ kJ/mol?

> **Answer (two Boltzmann factors):** $7.5/2.5 = 3\,RT$, so $e^{-3} \approx 5\%$;
> $15/2.5 = 6\,RT$, so $e^{-6} \approx 0.25\%$. Carry those two numbers; they
> recur every time a paper claims to have found a "hidden" conformational state.

## Retrieval prompts

- State the three folding questions. Which does AlphaFold2 answer?
- What did Anfinsen's refolding experiment show, and name two real exceptions.
- What assumption makes Levinthal's paradox a paradox?
- Why is the native state only marginally stable, given that the individual
  energy terms are large?
- What does the width of a basin in a free-energy landscape represent?
- Why does burying a hydrophobic side chain lower free energy, given that the
  side chain itself loses freedom?

## Common traps

- **"AlphaFold solved protein folding."** It answered the computational
  question. The thermodynamic and kinetic questions are open.
- **Treating the funnel as a literal pathway.** The funnel is a statistical
  picture of an ensemble of routes, not a groove that molecules slide down.
- **Confusing thermodynamic stability with folding speed.** A protein can be very
  stable and fold slowly, or marginally stable and fold in microseconds. These
  are landscape depth and landscape barriers respectively.
- **Reading the hydrophobic effect as "oil and water repel".** Nothing repels;
  the effect is dominated by the entropy of the water reorganising around
  nonpolar surfaces.
- **Forgetting that free-energy landscape figures are projections.** Apparent
  adjacency in two dimensions says little about the full space.

## Connections forward

- **Module 8** — marginal stability is why lDDT saturates: the experimental
  structure itself is an average over a thermally fluctuating ensemble.
- **Module 17** — the principle of minimal frustration is the reason a generative
  design model must produce foldable sequences, not merely sequences compatible
  with the target coordinates.
- **Module 22** — sequence log-likelihood correlates with variant effects
  because destabilising substitutions are depleted by selection, and marginal
  stability makes that depletion strong.
- **Module 25** — Boltzmann weights, barrier heights and the millisecond limit
  of molecular dynamics are the entire framing of the ensemble-generation
  literature.

## Productive extension

Look up a serpin — antithrombin, say — and read about its metastable native
state and the "stressed-to-relaxed" transition. Then ask what a structure
predictor trained on the PDB should output for such a sequence, and what it
actually outputs. Metastable functional folds are a clean case where the
thermodynamic hypothesis and the training objective disagree, and they are a
good source of final-project questions.
