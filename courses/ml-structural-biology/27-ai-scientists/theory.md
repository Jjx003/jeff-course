## The landscape of research agents

Kosmos sits in a line of systems, and the comparison shows what changed.

**Literature agents.** Systems that search, read and synthesise the literature —
FutureHouse's PaperQA and similar. The task is retrieval and summarisation with
citation, and the evaluation is whether the answer is supported. These work
reasonably well, because retrieval is checkable.

**Autonomous experimentation platforms.** Systems coupled to robotic laboratories
that propose, run and interpret physical experiments — the "robot scientist" line
going back to Adam and Eve, and modern chemistry platforms. Here the verifier is
physical reality, which is the strongest possible one, and the constraint is
throughput and the narrowness of what the platform can do.

**Data analysis agents.** Given a dataset and a question, write and run code.
Evaluable against known answers when they exist.

**End-to-end research agents.** Formulate the question, do the analysis, situate
it in the literature, write it up. Kosmos, and the AI Scientist line of work. This
is the hardest to evaluate because the output is a *document*, and documents are
judged by human readers.

**Key idea:** As the scope widens, the verifier gets weaker. A retrieval agent
can be checked against sources; an experimental platform is checked by nature;
an end-to-end research agent is checked by whether a scientist finds the report
convincing — a proxy for correctness known to be imperfect in humans too. So the
systems with the most impressive scope are systematically the ones whose claims
are hardest to check, and the two facts are not independent. When a paper widens
the scope, look for what it did to keep a verifier.

## What a structured world model is doing, mechanically

The idea is old — blackboard architectures date to the 1970s — but the reason it
works here is specific to language-model agents.

A language model's effective state is its context. Long-running agents manage
this with summarisation, which has three failure properties:

1. **Lossy and unevenly so.** What gets dropped depends on the summariser's
   judgement, not on relevance to the objective.
2. **Irreversible.** Once dropped, information cannot be recovered without redoing
   the work.
3. **Error-laundering.** A tentative conclusion, summarised, loses its
   uncertainty markers and becomes an assertion.

An external structured store fixes all three: entries persist, are retrievable,
and can carry provenance and confidence. The agent queries it rather than
remembering.

The design questions that determine whether it works, and which any such system
must answer:

- **What is the schema?** Entities, findings, hypotheses, evidence links.
  Too rigid and the agent cannot express what it finds; too loose and it degrades
  into unstructured notes.
- **Who writes, and when?** Uncontrolled writes fill the store with noise.
- **How are contradictions handled?** The advantage over summarisation is that
  conflicts are *visible*; the value only materialises if something acts on them.
- **How is retrieval scoped?** The store becomes large, so the agent needs to pull
  the relevant subset, which is a retrieval problem with the same failure modes as
  any other.

## Evaluating an agent that produces a document

The general problem, since it recurs beyond this paper.

**Rubric-based human evaluation.** Domain experts score the output against
criteria. Expensive, subjective, and the criteria shape the result. It is the
default and it is weak.

**Reproduction of known results.** Give the system a dataset whose findings are
established and withheld, and check whether it recovers them. Strong when
available. Kosmos's three reproduced findings are this, and their strength comes
from the ground truth being genuinely inaccessible at runtime.

**Prospective validation.** The system's predictions are tested experimentally
afterwards. Strongest, slowest, and the standard the design modules (15–17) are
held to.

**Statement-level auditing.** Sample claims from the output and verify each.
Gives a calibrated error rate, and it is only feasible when claims are traceable —
which is why the citation requirement is a methodological choice, not a
presentational one.

**Cost-matched human baseline.** What would a graduate student produce with the
same dataset and the same wall-clock time? Almost never run, because it is
expensive and awkward, and it is the comparison that would make the six-month
claim interpretable.

## The verification bottleneck, made concrete

If an agent produces 200 hypotheses per run and one in five statements is
inaccurate, what does a laboratory do with the output?

The arithmetic that matters is the **cost ratio**: generating a hypothesis costs
GPU-hours; testing one costs weeks of a scientist's time and real money. At a
ratio of $10^3$ or more, the value of the generator depends almost entirely on
its **precision at the top of the ranking** — are the few hypotheses you actually
test good ones — rather than on its average quality.

This reframes what such a system should optimise. Not "produce many findings" but
"rank findings such that the top ones are worth testing", with calibrated
confidence. It is the same conclusion module 16 reached about design: with an
expensive verifier, ranking beats generation volume.

It also suggests the evaluation the field needs: not accuracy over all statements,
but precision at $k$ for small $k$, measured against experimental follow-up.
Nobody reports this yet.

## What is actually hard about automating science

Worth enumerating, since the discussion tends to be either dismissive or
credulous.

**Comparatively tractable:** literature search and synthesis; writing and running
analysis code; applying standard statistical methods; generating hypotheses
consistent with existing data; producing well-organised prose with citations.

**Genuinely hard:** knowing which question is worth asking; recognising that an
anomalous result is interesting rather than a bug; designing an experiment that
discriminates between hypotheses rather than merely confirming one; knowing when
a method is inappropriate for a dataset in a way that will still produce a
plausible number; and calibrated uncertainty about one's own conclusions.

The middle three are all versions of the same thing: **knowing what could go
wrong.** That is what the failure-mode knowledge in this track consists of, and it
is largely tacit, learned from having been wrong. Whether it can be learned from
text is an open question, and it is the one worth arguing about rather than the
headline numbers.

## A note on how to hold this

Two failure modes in discussing this work, both common.

Dismissing it because the six-month claim is soft understates what is
demonstrated: sustained coherent operation over hundreds of rollouts with
traceable output is a real capability that did not exist before, and the
reproduced findings are genuine evidence.

Accepting it because the numbers are impressive understates the evaluation
problem: the strongest claim rests on unblinded self-report, and the denominators
are not given.

The seminar-appropriate position is to name precisely which claims are supported
by which evidence, which is what module 1's third lens asked for on day one. This
paper is a good final exercise because the gap between the strongest and weakest
evidence in it is unusually wide, and the paper is unusually honest about which
is which.
