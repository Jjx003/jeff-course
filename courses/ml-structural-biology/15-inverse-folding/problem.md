# Inverse folding

Structure prediction maps sequence to structure. Inverse folding maps structure
to sequence: given a backbone, what amino acids should occupy each position so
that the chain folds to it?

This is the easier direction, and it is easy for an informative reason. Many
sequences fold to the same structure — natural proteins at 20% sequence identity
routinely share a fold — so the map from structure to sequence is
one-to-many, and any of the many answers is acceptable. Prediction has to find
the one right answer; design only has to find *an* answer.

That asymmetry is why inverse folding worked well before structure prediction
did, and why it remains the most reliable component of any design pipeline.

**Key idea:** Inverse folding is the easy direction because its answer is
allowed to be non-unique. Carry that one fact through the module: it explains
the architecture (you only need to model a distribution over sequences, not
locate a unique point), the field's standard metric and why that metric
misleads, and why design pipelines lean on this step and fail at the others.

![Diagram of inverse folding, showing a fixed backbone converted into a residue graph with distance and orientation edge features, then decoded autoregressively into an amino-acid sequence](/courses/ml-structural-biology/15-inverse-folding.svg)

*The backbone becomes a graph over residues with geometric edge features; a
decoder emits amino acids conditioned on that geometry and on the residues
already chosen.*

## Learning objectives

By the end of this module you should be able to:

- explain why inverse folding is easier than folding;
- describe the graph featurization that makes the problem tractable;
- explain why the decoding order matters and what random-order training buys;
- state what sequence recovery measures and why it is a misleading objective;
- describe how ESM-IF1 used 12 million predicted structures and why that was
  legitimate;
- place inverse folding correctly inside a design pipeline.

## The 2019 graph transformer

Ingraham, Garg, Barzilay and Jaakkola's *Generative models for graph-based
protein design* (NeurIPS 2019) established the framework everything since has
followed.

**Represent the backbone as a graph.** Nodes are residues. Edges connect each
residue to its $k$ nearest neighbours in space — $k = 30$ in Ingraham et al.,
and 48 in ProteinMPNN — which captures spatial proximity regardless of sequence
separation. This is the right
locality structure: what determines whether a position should be hydrophobic is
its 3-D environment, not its sequence neighbours.

**Featurize edges with invariant geometry.** For each edge, compute the distance
between residues and their relative orientation, expressed in each residue's
local frame so that the features are invariant to global rigid motion. Add a
positional encoding of the sequence separation. This gives the network the full
relative geometry without ever giving it coordinates in an arbitrary frame — the
"invariant features" strategy from module 1.

**Decode autoregressively.** An encoder produces residue representations from the
graph; a decoder emits amino acids one position at a time, conditioned on the
structure and on residues already chosen. Autoregressive decoding matters because
choices interact: two adjacent positions in the core must be compatible in size
and charge, and a model that predicts each position independently produces
combinations that individually look reasonable and jointly clash.

The training objective is plain cross-entropy on native sequences. Note what this
means: the model learns "what amino acid does nature put in an environment like
this", which is a statement about the distribution of natural proteins, not about
physics.

## ProteinMPNN

Dauparas et al. (Science 2022) made this practical, and it became the default
tool for the entire design field. The changes were mostly engineering, and they
are instructive precisely because they are.

**Message-passing over the graph** with three encoder and three decoder layers.
Note that this is the *same* depth and the same 128-dimensional hidden size as
Ingraham et al.'s 2019 model — ProteinMPNN is not the smaller network, and the
gain did not come from scale in either direction. It came from the feature and
training changes below, which is the more interesting story.

**Richer edge features**: distances between all backbone atom pairs
($N$, $C_\alpha$, $C$, $O$, and a virtual $C_\beta$) between the two residues, not
just $C_\alpha$–$C_\alpha$. This gives the network the local orientation
information directly rather than making it infer it.

**Random decoding order.** Instead of decoding N-terminus to C-terminus, sample a
random order each training step. This is the most consequential change and it is
subtle. A fixed order teaches the model $p(s_i \mid s_{<i}, X)$ for one specific
ordering. A random order teaches it to condition on *any* subset of already-chosen
residues — which means at design time you can fix whatever positions you like
(a catalytic triad, a known binding epitope, positions required for expression)
and sample the rest conditioned on them. Partial-sequence conditioning falls out
for free.

**Backbone noise during training.** Gaussian noise on backbone coordinates makes
the model robust to imperfect backbones — which is essential, because in a design
pipeline the backbone came from a generative model and is not a crystal
structure.

Reported sequence recovery on native backbones is about 52%, against roughly 33%
for physics-based Rosetta design. More importantly, ProteinMPNN sequences
expressed and folded in the laboratory at much higher rates than Rosetta
sequences, including cases where Rosetta designs had failed.

## Why sequence recovery is the wrong objective

**Definition (sequence recovery):** the fraction of positions at which the
designed residue matches the residue the native sequence puts on that backbone.
It is the field's standard metric because it is a single number computable
without any experiment — and it is misleading in three ways.

**Perfect recovery is not the goal.** If a model reproduced the native sequence
exactly it would have designed nothing. The useful output is a *different*
sequence that folds to the same structure — often a better-behaved one. Designed
proteins are frequently more thermostable and more expressible than their natural
templates, which recovery scores as a failure.

**Recovery is dominated by the easy positions.** Buried core positions are highly
constrained and any method gets them right; surface positions are nearly
unconstrained and every method gets them "wrong". A recovery number is therefore
mostly a measure of the core fraction of the protein, and it moves for reasons
that have nothing to do with design quality.

**It says nothing about foldability.** Module 2's principle of minimal
frustration: a sequence must not only make the target structure low-energy, it
must make it *reachable*. Recovery cannot see this.

Better proxies, in increasing order of cost and value:

| Measure | What it tells you |
|---|---|
| Perplexity on native sequences | Calibration of the model's distribution |
| Self-consistency (refold the designed sequence, compare to target) | Whether the design is consistent under the field's own prediction model |
| Predicted stability or $\Delta\Delta G$ | Whether it should be stable |
| Expression, solubility, $T_m$ | Whether it is |
| Function assay | Whether it does the intended thing |

**Self-consistency TM-score (scTM)** deserves special mention because it is the
standard *in silico* filter in every design paper from module 17 onward: design a
sequence for a backbone, predict that sequence's structure with AlphaFold2 or
ESMFold, and measure agreement with the intended backbone. It is a genuinely
useful filter, and it is not independent evidence.

**Pitfall:** scTM is a consistency check, not a validation. You are scoring a
design against the same class of model the pipeline is built on, so any blind
spot the designer and the predictor share passes undetected. Both halves of that
are true at once: designs that fail scTM almost never work experimentally, and
designs that pass it have not been tested against anything outside the models.

## ESM-IF1 and training on predicted structures

Hsu et al. (ICML 2022) attacked the data problem directly. Inverse folding needs
(structure, sequence) pairs, and the PDB has only $\sim 10^4$ non-redundant ones.

Their solution: predict structures for **12 million UniRef50 sequences** with
AlphaFold2 and train on those. Combined with a GVP-Transformer architecture —
geometric vector perceptron layers that handle vector features equivariantly,
followed by a large transformer — this produced a substantial accuracy
improvement over training on experimental structures alone.

Is training on predicted structures legitimate? For this task, yes, and the
argument is worth understanding because it does not generalise.

Inverse folding needs the *conditional* $p(\text{sequence} \mid \text{structure})$.
A predicted structure is a noisy version of the true one, and adding a large
number of noisily-labelled examples improves a conditional model as long as the
noise is not systematically correlated with the target. Since AlphaFold2's errors
are not correlated with which amino acid should occupy a position, they act as
augmentation — which is exactly what ProteinMPNN's deliberate backbone noise
does on purpose.

Where it would not be legitimate: evaluating structure prediction against
predicted structures, or training an ensemble model on predicted conformations,
because in both cases the label noise is exactly the quantity of interest.

There is a caveat the paper itself reports, and it is the more useful half of
the lesson. The same augmentation made *smaller* inverse-folding models, the
then state of the art, worse rather than better; only the much larger
GVP-Transformer extracted a gain from the extra 12 million examples. So "noise
is free augmentation" is not an unconditional law. It holds when the model has
the capacity to absorb a large, noisily-labelled set, and inverts when it does
not.

## Where inverse folding sits in a pipeline

Almost no real design task is "here is a backbone, give me a sequence". The
standard pipeline is:

```mermaid
flowchart LR
  A["Design goal:<br/>binder, enzyme,<br/>scaffold"] --> B["Backbone generation<br/>RFdiffusion, Chroma<br/>(module 17)"]
  B --> C["Inverse folding<br/>ProteinMPNN<br/>(this module)"]
  C --> D["In-silico filter<br/>refold, scTM, ipTM,<br/>interface metrics"]
  D -->|reject| B
  D --> E["Order genes,<br/>express, assay"]
  E -->|failures inform| A
```

Inverse folding is the second step, and it is the step that works. When a design
campaign fails, the failure is usually in backbone generation (the target
structure was not designable), in the filter (it passed things that should not
have), or in the goal specification (the structure was achievable but not
functional). This division of labour is worth remembering when reading a design
paper's failure analysis.

One consequence: because ProteinMPNN is cheap and reliable, the field routinely
generates many sequences per backbone — 8, 48, hundreds — and filters. Reported
success rates should always be read against that multiplicity.

## Recap

- Inverse folding is easier than folding because the structure-to-sequence map is
  one-to-many and any valid answer suffices.
- The backbone is featurized as a $k$-nearest-neighbour graph with invariant
  geometric edge features expressed in local frames.
- Autoregressive decoding captures interactions between positions; random
  decoding order during training gives conditioning on arbitrary fixed subsets
  for free.
- ProteinMPNN reaches ~52% sequence recovery versus ~33% for Rosetta, and much
  higher experimental success rates.
- Sequence recovery is a poor objective: perfect recovery is no design, it is
  dominated by constrained core positions, and it ignores foldability.
- ESM-IF1 trained on 12 million predicted structures, which is legitimate here
  because prediction error acts as augmentation for a conditional model.
- In a pipeline, inverse folding is the reliable step; failures usually lie in
  backbone generation, filtering, or goal specification.

Next: binder design, where the goal is not a fold but an interaction.
