# Study guide

## Write the two sentences first

Before starting any project, write:

- "If this works, I will report that ___."
- "If it does not work, I will report that ___."

Both sentences must be interesting. If the second one reads "the experiment
failed", the project is badly scoped and you should change it before spending any
compute. This single check prevents most seminar-project failures.

## A scoping checklist

- Is the question answerable with data that already exists?
- Have I run the baseline myself, rather than quoting its number?
- Do I have a similarity control, and have I said what it is?
- Have I estimated compute, then tripled it?
- Is my metric the one the question needs, or the one that is easy?
- Will I show a stratification, or only an average?
- Can I finish a first end-to-end pass in the first quarter of the time
  available?

That last item is the most useful. Run the whole pipeline badly and quickly
before improving any part of it. It surfaces the blocking problems while there is
still time to change direction.

## Common traps

- **Choosing a baseline nobody can beat.** Beat a slice, match at lower cost, or
  choose a project with no baseline.
- **Quoting published numbers as comparisons.** Different test sets, different
  preprocessing, not like-for-like.
- **Under-budgeting MSA search.** It is CPU- and disk-bound, and it often
  dominates.
- **Reporting means over bimodal distributions.** Structure prediction accuracy is
  usually either near-solved or badly wrong; the mean describes neither.
- **Unpaired comparisons.** Running both methods on the same targets and comparing
  per-target differences is far more powerful at these sample sizes.
- **Looking at the test set more than once.** Hold out a final set and look at it
  at the end.
- **Hiding failure cases in the talk.** The audience assumes they exist. Showing
  them buys credibility for everything else.

## The eight project ideas, restated

From the open questions each module named: ensemble method agreement (6, 13);
confidence calibration on designed sequences (6, 16); SAE feature stability
across seeds (23); genome-model variant scores versus conservation (24); learned
ensembles against relaxation dispersion (25); re-docking versus cross-docking gap
for cofolding models (26); the designability–diversity curve and how much of it
is a filter artefact (17); deliberately introducing a nuisance variable into a
cryo-EM dataset to see when it dominates the latent (19).

Each is a few weeks with modest compute, and each has an interesting negative
result.

## Where to go next

Pick the section you found most interesting and read its primary papers in full,
supplements included. The modules in this track were written to make those papers
readable, not to replace them — and the ablation tables, evaluation sections and
supplementary methods are where the transferable knowledge actually is.
