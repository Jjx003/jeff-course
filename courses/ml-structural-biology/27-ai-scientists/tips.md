# Study guide

## Grade the evidence

For each Kosmos claim, write which category of evidence supports it and how
strong that category is:

| Claim | Evidence type | Strength |
|---|---|---|
| Sustains 200 rollouts per run coherently | System measurement | Strong — it either ran or it did not |
| 79.4% statement accuracy | Statement-level audit by independent scientists, n = 102 | Moderate, and only usable because claims are traceable — and note the 57.9% on synthesis and interpretation hiding inside the aggregate |
| Equivalent to 6 months of research | Unblinded collaborator self-report | Weak |
| 3 findings reproduce inaccessible manuscripts | Retrospective blinded reproduction | Strongest in the paper |
| Findings scale linearly to 20 cycles | Collaborator judgement, same source as the 6-month claim | Weak, and not independent of it |

Being able to produce this table from memory is the module's real test, and it is
the exercise module 1 set on the first page.

## Retrieval prompts

- What is the coherence problem, and what causes it mechanically?
- What does a structured world model store, and what three failure properties of
  summarisation does it fix?
- State Kosmos's numbers: run length, rollouts, code, papers, accuracy.
- Why does traceable citation make a 79.4% accuracy rate usable?
- Why are the three reproduced findings the strongest evidence in the paper?
- What is the cost ratio between generating and testing a hypothesis, and what
  does it imply a system should optimise?

## Common traps

- **Reading 79.4% as bad without a human baseline.** Nobody has measured the
  equivalent rate for human preprints.
- **Quoting the six-month figure as a measurement.** It is an unblinded
  self-report and the paper presents it as such.
- **Treating "linear scaling" as an established law.** Tested to 20 cycles, judged
  by the same people who made the time-equivalence estimate.
- **Ignoring the denominator.** Seven highlighted discoveries out of how many
  candidate findings?
- **Assuming citation implies correctness.** A citation to code that ran correctly
  says nothing about whether the analysis was appropriate.
- **Dismissing the whole thing.** Sustained coherent operation with traceable
  output is a real capability.

## Common ground worth stating

Tractable now: literature synthesis, analysis code, standard statistics,
hypothesis generation, organised prose with citations.

Still hard: choosing the question worth asking, recognising an interesting
anomaly, designing discriminating experiments, noticing a method is inappropriate
in a way that still yields a plausible number, and calibrated self-doubt.

## Productive extension

Give an agent framework a dataset you know well and an open-ended objective, then
audit every statement in its output yourself. Two things will happen: you will
find the error rate is neither zero nor catastrophic, and you will discover that
auditing takes real time.

That second observation is the module's point. Verification is the bottleneck, the
cost of verification is what determines whether cheap generation is useful, and
the skill of verifying quickly is what this entire track has been building.
