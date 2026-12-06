# Study guide

## Argue the metric

Write two paragraphs: one arguing that 52% sequence recovery is an impressive
result, one arguing it is nearly uninformative. Both are defensible, and having
both available is what lets you read a design paper's results section properly.
The reconciliation — recovery measures distributional agreement with natural
proteins, which is correlated with but distinct from design success — is the
point.

## Retrieval prompts

- Why is inverse folding easier than structure prediction?
- What is the graph structure and what are the edge features?
- What does random decoding order enable at design time?
- Name three reasons sequence recovery is a poor objective.
- Why was training ESM-IF1 on 12 million predicted structures legitimate, where
  would that argument fail, and why did the same data make smaller models worse?
- Describe the scTM protocol and name a failure mode it cannot catch.
- Why does a learned inverse-folding model beat a physics-based energy function?

## Common traps

- **Aiming for higher recovery.** Perfect recovery means no design happened.
- **Comparing recovery across test sets.** It is dominated by the buried/surface
  ratio, which is a property of the proteins, not the method.
- **Treating scTM as validation.** It checks self-consistency under the field's
  own models. It is a useful filter and not an independent test.
- **Reporting a design success rate without the sequences-per-backbone count.**
  Eight sequences per backbone with best-of-eight scoring is a different claim
  from one sequence per backbone.
- **Forgetting solubility and aggregation.** The most common practical failure
  mode is invisible to every structural metric in the pipeline.
- **Assuming a learned model understands physics.** It has learned what evolution
  puts in a given environment, which is a richer and different thing.

## Numbers worth carrying

| Quantity | Value |
|---|---|
| ProteinMPNN sequence recovery | 52.4% (Rosetta 32.9%) |
| Perplexity 4 is consistent with | 25% recovery (flat over 4 residues) to 73% (peaked) — the two metrics constrain each other only loosely |
| Design speed, 100 residues, 1 CPU | ProteinMPNN 1.2 s vs Rosetta 258.8 s (~215x) |
| ProteinMPNN size | 3 encoder + 3 decoder layers, 128 hidden — same as Ingraham 2019 |
| $k$-nearest-neighbour graph | 30 in Ingraham 2019 (as commonly reported), 48 in ProteinMPNN |
| ESM-IF1 training data | 12 million AlphaFold2-predicted structures |
| Typical design temperature | 0.1–0.3 |
| Self-consistency threshold | loose: scTM $> 0.5$; strict (RFdiffusion): scRMSD $< 2$ Å and pAE $< 5$ |

## Productive extension

Take a native backbone, generate 50 sequences with an inverse-folding model at
temperature 0.2, and compute the per-position entropy of the resulting sequence
distribution. Map that entropy onto the structure and colour by burial. You
should see almost no entropy in the core and a great deal on the surface. That
picture is a better summary of what inverse folding knows than any recovery
number, and it makes the argument in this module concrete in about twenty minutes
of work.
