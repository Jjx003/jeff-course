# Running your own final project

The seminar this track is modelled on ends with a project: a proposal partway
through, a presentation at the end. This appendix is about how to scope one that
you can actually finish, and it is written for the situation most people are
actually in — a few weeks, one GPU, and no wet lab.

It is optional and it does not count toward track progress.

## The failure mode to avoid

Almost every unsuccessful seminar project fails the same way: the scope was set
by ambition rather than by what could be measured in the time available. "Improve
protein structure prediction" is not a project. "Determine whether MSA
subsampling and AlphaFlow recover the same alternative conformations on a set of
twelve transporters, and whether their disagreements correlate with MSA depth" is
a project.

**Key idea:** The difference is that the second question has a result no matter
how it comes out. Scope your project so every outcome is
publishable-in-miniature — the negative result as interesting as the positive
one. If the only good outcome is "my method beat the baseline", you have set
yourself up to either succeed by luck or produce nothing, and which of those
happens is not under your control.

## Five project shapes that work

**1. A careful re-evaluation.** Take a published claim and test it on a harder
benchmark. This is what PoseBusters did to docking (module 26), and it is the
highest value-per-unit-effort project available to someone without much compute.
Candidates: any result reported on a benchmark whose similarity filtering you
suspect, any method whose ablation table is missing, any comparison where the
baseline's budget was not matched.

**2. A stratified analysis.** Take an existing method and characterise *where* it
fails, rather than whether it does. Accuracy against MSA depth, against structural
similarity to training, against secondary-structure composition, against protein
size. Almost every method paper reports averages and almost none report the full
stratification, so this is nearly always novel and nearly always useful.

**3. A method transfer.** Take a technique from one part of this track and apply
it to another. Sparse autoencoders were developed for language models and applied
to protein models (module 23) and then to genome models (module 24); the pattern
has more room in it. Guidance developed for images went to cryo-EM (module 20).
Ask what else has not crossed over.

**4. A small controlled experiment on a mechanism.** Isolate one design decision
and measure its effect. Does the harmonic prior matter, and how much? How does
designability trade against diversity as sampling temperature varies? Does
self-conditioning help outside the setting it was introduced in? These are cheap,
they produce clean plots, and they are the kind of result other people cite.

**5. A dataset or evaluation contribution.** Build the benchmark the field is
missing. This is unglamorous and disproportionately valuable — the PoseBusters
set and the ATLAS MD dataset both changed what their subfields could claim.

Notice that four of the five require no new model. That is deliberate.

## Choosing a baseline you can actually beat

The most common scoping error is picking a baseline that a large team spent a
year tuning. You will not beat AlphaFold3 on structure prediction in six weeks.

Better strategies:

- **Beat a baseline on a specific slice**, not overall. "Better on proteins with
  $N_{\text{eff}} < 100$" is a real result.
- **Match a baseline at much lower cost.** Efficiency results are underrated and
  are easier to establish cleanly.
- **Do not beat anything.** Characterisation and re-evaluation projects have no
  baseline to beat, which removes the risk entirely.

**Pitfall:** Run the baseline yourself rather than quoting its published number.
Published numbers come from different test sets, different preprocessing and
different hardware, and the single most common reviewer objection in this field
is that the comparison was not like-for-like. A table mixing your measurements
with numbers copied from three papers is not a comparison, and in this track you
have seen what that produces: module 26's PDBBind results, and every design
success rate quoted without its funnel.

## Budgeting compute honestly

Work out the cost before committing, in units you can check:

| Task | Rough cost |
|---|---|
| AlphaFold2 inference, 300 residues | minutes of GPU plus MSA search |
| MSA search against standard databases | minutes to an hour per sequence, CPU and disk heavy |
| ESMFold inference | seconds per sequence, no search |
| ProteinMPNN design | ~1 second per sequence for a 100-residue protein on one GPU |
| RFdiffusion or Chroma backbone | seconds to minutes per sample |
| Fine-tuning an AF-class model | days on multiple GPUs — usually out of scope |
| Training a sparse autoencoder on one layer | hours on one GPU |
| cryoDRGN on a real dataset | hours to days on one GPU |
| Molecular dynamics, microsecond, medium protein | days on one GPU |

Then multiply by the number of runs you need, including the ones that will fail.
A realistic rule: whatever you estimate, you will run it three times because the
first two had a bug or the wrong configuration.

Two practical notes. MSA search is often the bottleneck and it is CPU- and
disk-bound rather than GPU-bound, so it is easy to under-budget. And precomputed
resources — the AlphaFold DB, the ESM Atlas, ATLAS trajectories, EMPIAR datasets —
can eliminate the expensive step entirely if your question can be posed against
data someone already generated.

## Writing the proposal

Five paragraphs, and you should be able to write them before you start:

1. **The question**, stated so that it has an answer. Include the specific
   quantity you will measure.
2. **Why it is open.** What does the current literature say, and where exactly is
   the gap? One or two sentences, with the papers named.
3. **The method.** What you will run, on what data, with what baseline.
4. **The evaluation.** The metric, the test set, and the similarity control. If
   your project has no similarity control, say why it does not need one.
5. **What each outcome means.** Write the sentence you will say if the result is
   positive, and the sentence if it is negative. If the negative sentence is
   "the experiment failed", redesign the project.

**Key idea:** Paragraph 5 is the one people skip and the one that determines
whether the project works. Writing both outcome sentences in advance is a test of
the design rather than a writing exercise: if you cannot make the negative
sentence interesting on paper, no amount of good execution will make it
interesting later, and you have found out now rather than in week five.

## Common project ideas from this track

Drawn from the open questions each module named:

- Do MSA-subsampled ensembles and flow-matching ensembles find the same
  alternative states? Where do they disagree, and does it correlate with MSA
  depth? (Modules 6, 13)
- Are AlphaFold-class confidence heads calibrated on de novo designed sequences,
  where they are extrapolating? (Modules 6, 16)
- How stable are sparse autoencoder features across training seeds, and does
  stability predict interpretability? (Module 23)
- Does a genome language model's variant score add anything over conservation for
  non-coding variants, once conservation is controlled for? (Module 24)
- Do learned ensemble methods recover minor states detected by NMR relaxation
  dispersion? (Module 25)
- How large is the re-docking versus cross-docking gap for modern cofolding
  models, on a protein family with many deposited complexes? (Module 26)
- What is the designability–diversity curve for a generative backbone model as a
  function of sampling temperature, and how much of the designability gain is a
  measurement artefact of the structure predictor used as filter? (Module 17)
- Can a cryo-EM latent space be shown to encode a nuisance variable by
  deliberately introducing one, and how large must it be before it dominates?
  (Module 19)

Every one of these is a few weeks of work with modest compute, and every one has
an interesting negative result.

## Presenting

The seminar format is a talk. Three things distinguish a good one:

**Show the failure cases.** An audience of researchers will assume you cherry-
picked unless you show them what did not work. Leading with a limitation buys
credibility for everything else.

**Put the baseline on every plot.** A result without a comparison is a number.

**State what would change your mind.** Ending with the experiment you would run
next, and what result would overturn your conclusion, is the clearest signal that
you understand your own result. It is also, not coincidentally, the third lens
from module 1 applied to your own work.
