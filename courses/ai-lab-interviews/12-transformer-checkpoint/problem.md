# Checkpoint: The Transformer

Twenty-one questions covering modules 6 through 11. Feedback is immediate, so treat a wrong answer as a pointer back to the relevant reading rather than as a score.

If two answers both look right, do not go by sound. Build the smallest case that separates them. Two to keep on scratch paper:

**Shapes and loss.** For one sequence `[7, 2, 9, 4]` and vocabulary $V$, logits are `(1, 4, V)`. Drop the last position and the first label: three predictions, 7→2, 2→9, 9→4. Flattened, that is logits `(3, V)` against labels `(3,)`.

**Symptom and cause.** "The loss is near zero" fits a correct model, a missing shift, and a leaky mask. Ask what would differ:

| Test | Correct | Missing shift | Leaky mask |
|---|---|---|---|
| Logits that predict the *current* token | large loss | loss near 0 | large loss |
| Change a future token | earlier logits fixed | earlier logits fixed | earlier logits change |

For each question you miss, write down the one test or calculation that would have settled it, then reread that module.
