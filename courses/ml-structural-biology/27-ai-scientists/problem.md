# AI scientists

The seminar's last topic is not a method for structural biology but a claim about
how the research itself might be done. Mitchener et al.'s Kosmos
(arXiv:2511.02824, November 2025; released by Edison Scientific, the FutureHouse
spinout) is an agent that, given a dataset and an open-ended objective, runs for
up to twelve hours performing cycles of data analysis, literature search and
hypothesis generation, and writes a scientific report.

It belongs at the end of this track for two reasons. It is the natural extension
of everything before it — models that predict, determine, design and simulate,
assembled into something that decides what to do next. And evaluating its claims
requires exactly the skills the previous twenty-six modules were building.

![Diagram of an agent loop with a data analysis agent and a literature search agent sharing a structured world model, cycling through analysis, retrieval and hypothesis generation, and emitting a cited report](/courses/ml-structural-biology/27-agent-loop.svg)

*The architectural claim: a shared structured world model is what lets two
specialised agents stay coherent over hundreds of rollouts.*

## Learning objectives

By the end of this module you should be able to:

- state the coherence problem in long-horizon research agents;
- describe what a structured world model does and why it addresses that problem;
- state Kosmos's quantitative claims precisely;
- evaluate a "did six months of research" claim properly;
- describe what traceable citation buys and what it does not.

## The coherence problem

Research agents built on language models have a characteristic failure: they work
for a while and then lose the plot. Specifically, over a long run an agent tends
to drift from the original objective, repeat analyses it already did, forget
conclusions it already reached, and pursue branches that its own earlier findings
ruled out.

The mechanism is straightforward. An agent's working memory is its context
window, and a long research process generates far more information than fits.
Summarisation loses detail unevenly, and what gets dropped is not chosen by
relevance to the objective. Errors compound: a wrong intermediate conclusion,
once summarised into the running context, becomes an unquestioned premise.

**Key idea:** Agent capability here is bounded by *number of actions before
incoherence*, not by the quality of any single action. That is an unusual place
for a bottleneck to sit, and it means the useful intervention is architectural —
change where the state lives — rather than a better model. Hold on to the
distinction: most claims about agent progress are claims about per-action
quality, and this one is not.

## The structured world model

Kosmos's answer is to move the shared state out of the context window into an
explicit structure that persists across the run and is shared between two
specialised agents:

- a **data analysis agent**, which writes and runs code against the dataset;
- a **literature search agent**, which retrieves and reads papers.

The world model holds what has been established: findings from analyses, facts
extracted from literature, hypotheses under consideration, and their status. Each
agent reads from and writes to it, so a literature finding can inform the next
analysis and an analysis result can direct the next search.

Why this addresses coherence: the objective and the accumulated findings are
stored explicitly rather than being carried implicitly in a conversation. The
agent's next action is chosen against durable state rather than against a lossy
summary of its own history. Structured state also makes contradictions
detectable, since two conflicting findings can both be present and compared,
which a summarising context tends to silently resolve.

This is a recognisable pattern — it is what an external memory or blackboard
architecture does — but the scale at which it is applied is what makes the paper
notable.

## The claims, stated precisely

Getting these right matters, because they are frequently repeated loosely.

| Claim | Value |
|---|---|
| Run length | up to 12 hours |
| Agent rollouts per run | 200 |
| Code executed per run | ~42,000 lines on average |
| Papers read per run | ~1,500 on average |
| Statement accuracy | 79.4% overall, judged by independent scientists over 102 statements |
| Same, broken down | far higher on statements restating a retrieved source; 57.9% on statements that synthesise or interpret |
| Collaborator assessment | a single 20-cycle run equated to ~6 months of their own research time, on average |
| Scaling | valuable findings reported to scale linearly with cycles, tested to 20 |
| Discoveries highlighted | 7, across metabolomics, materials science, neuroscience, statistical genetics |
| Of those | 3 independently reproduce findings from preprinted or unpublished manuscripts not accessible at runtime; 4 are novel contributions |

Every statement in a Kosmos report is cited to either the code that produced it
or a primary source, which is the design decision that makes the accuracy figure
checkable at all.

## How to evaluate this

Four questions, and the module's real content.

### What does 79.4% accuracy mean?

It means one statement in five, in a report presented as scientific output, was
judged inaccurate by an independent scientist — over an audited sample of 102
statements, so the figure itself carries a confidence interval of several points.

Read the breakdown before the aggregate, because the aggregate is the wrong
summary. Statements that restate something retrieved from a source score well.
Statements that **synthesise or interpret** score **57.9%** — two in five wrong.
Those are the statements that carry the scientific claim; restating a retrieved
fact is the part a search engine could do. An aggregate that mixes the two rates
flatters the harder half.

Whether even the good number is good depends entirely on the comparison, and the
comparison is not stated. What is the accuracy rate of statements in a human-written
preprint? Nobody knows, because nobody measures it that way, and the honest
answer is that it is not 100%.

**Key idea:** Traceability converts an error rate into a verification cost, and
that is the actual contribution. An unsourced 79.4% would be unusable, because
you cannot tell which fifth is wrong and so must re-derive everything. With
every statement traceable to the code that produced it or the paper it came
from, the reader checks only the statements the argument depends on — and the
cost of using an imperfect system drops from "redo the work" to "audit the load-
bearing claims".

**Pitfall:** Traceability does not catch errors of omission, or errors where the
code ran correctly and answered the wrong question. A citation to code that
computed a correlation tells you the correlation was computed; it tells you
nothing about whether it was confounded, whether a better analysis existed, or
whether the finding that would have overturned it was simply never looked for.
Those are the error classes that matter most in science and the ones citation
cannot touch.

### What does "six months of research" mean?

This is a **collaborator self-report**, which is the weakest form of evidence in
the paper and the most quoted.

The specific difficulties:

- **It is not blinded.** Collaborators knew they were assessing an AI system, and
  the direction of the expectation effect is not obvious but is certainly nonzero.
- **"My research time" is ambiguous.** Six months of a researcher's calendar
  includes teaching, reviewing, grant writing, failed directions, and thinking. If
  it means "the analyses would have taken six months of my time", that is a
  narrower and more plausible claim.
- **Selection.** Collaborators who engaged with the system are not a random
  sample of scientists.
- **Not all research time is equivalent.** Automating the analysis a researcher
  could have specified is different from automating the judgement about what to
  analyse.

The defensible version of the claim is that for data-analysis-heavy work with a
well-specified dataset, the system compresses a large amount of routine
analytical labour. That is a substantial claim and it is not the same as the
headline.

### What do the reproduced findings show?

The three discoveries that reproduce findings from manuscripts Kosmos could not
access are the strongest evidence in the paper, and it is worth being clear why.

They are the closest thing to a **prospective, blinded validation**: an
independent ground truth existed, the system could not have retrieved it, and it
arrived at the same conclusion. That is qualitatively better evidence than a
self-report or an accuracy percentage.

The remaining questions are about denominators. How many total findings did those
runs produce, and how many were checkable in this way? A system producing many
hypotheses of which some are right is useful but is a different claim from a
system that is reliably right. The paper's framing — findings scale linearly with
cycles — suggests a generate-many model, which makes the denominator the number
that matters.

### What does linear scaling mean?

That more compute yields proportionally more valuable findings, tested to 20
cycles, as judged by collaborators.

The interesting question is what happens further out. Linear scaling in
discoveries would be remarkable if sustained, because it implies no diminishing
returns from exhausting the easy findings in a dataset. The more likely reading
is that within 20 cycles the system has not yet exhausted a rich dataset, and the
curve bends somewhere beyond the tested range. Assessment is also by the same
collaborators making the six-month judgement, so the two claims are not
independent.

## Where this leaves the seminar

Two observations to end on.

**The bottleneck moves to verification.** If generating analyses and hypotheses
becomes cheap, the limiting resource is the ability to check them. This is the
same structure as module 16's test-time compute problem — cheap generation plus an
imperfect verifier — appearing at the level of the scientific process rather than
inside a design loop. The response is the same: verification that is independent
of the generator, which in science means experiment.

**Key idea:** Every skill this track built is a verification skill. Knowing what
a benchmark number means, what leakage does, what a metric is blind to, what a
training distribution implies about failure modes, what an ensemble does and
does not guarantee — these were always the seminar's real content, and they
become more valuable, not less, as generation gets cheaper.

That is the argument for reading papers the way modules 1 through 26 have been
reading them. It was never about the papers.

## Recap

- Long-horizon research agents fail by losing coherence: drifting from the
  objective, repeating work, and compounding errors as context is summarised.
- Kosmos moves shared state into an explicit structured world model used by a
  data analysis agent and a literature search agent, sustaining 200 rollouts per
  run.
- Reported: 12-hour runs, ~42,000 lines of code and ~1,500 papers per run, 79.4%
  statement accuracy, collaborator-reported equivalence to ~6 months of research,
  linear scaling to 20 cycles, 7 highlighted discoveries of which 3 independently
  reproduce inaccessible manuscripts.
- Traceable citation converts an error rate into a verification cost, which is
  what makes an imperfect system usable.
- The six-month claim is an unblinded self-report; the reproduced findings are the
  strongest evidence; the denominator on findings is the number to ask for.
- As generation gets cheaper, verification becomes the bottleneck — which is what
  this entire track has been training.
