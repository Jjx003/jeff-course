# ProteinMPNN and Inverse Folding

## The inverse folding problem

**Forward folding** $f: \text{sequence} \to \text{structure}$ has been
the headline task since AlphaFold2. **Inverse folding** is its dual:

$$g: \text{structure} \to \text{sequence}$$

Inverse folding is **highly degenerate** — many sequences fold into
the same backbone. A typical 100-residue protein has between $10^{20}$
and $10^{40}$ sequences that would fold into roughly the same shape,
out of $20^{100} \approx 10^{130}$ possible sequences.

So the model is sampling from an exponentially-large but
biologically-meaningful subset. The objective during training is to
match the conditional distribution $p(\text{aa} \mid \text{backbone})$ over the
(relatively small) database of sequence-structure pairs in the PDB.

## ProteinMPNN architecture

ProteinMPNN (Dauparas et al, 2022) is an **encoder-decoder graph
neural network**:

1. **Encoder** ingests the backbone — every residue's CA, N, C, O
   atom positions plus the relative orientations of nearby
   residues. Outputs a per-residue feature vector that captures
   "what kind of environment is this position in".

2. **Decoder** is autoregressive over the sequence: it predicts one residue at
   a time, conditioned on the encoder context plus all previously sampled
   residues. The decoding order is **random** — sampled fresh for each training
   example and for each inference run.

   > **Key idea (this is the paper's signature contribution, not a detail):**
   > a left-to-right decoder can only ever condition on what precedes a
   > position *in sequence*. Randomising the order means every position is
   > sometimes decoded late, with everything else already fixed — so the same
   > trained model can be asked to fill in **any subset** of positions with the
   > rest held constant. That is what makes partial redesign, fixed-position
   > design, and symmetric and multi-chain design possible at all. A fixed N→C
   > order is precisely what ProteinMPNN does *not* use.

3. The output of the decoder is, for each position, a 20-way
   softmax over amino acid identities. Sample with a temperature
   parameter $\tau$ to draw a sequence:

   $$p_\tau(a \mid \text{ctx}) \propto \exp(\ell_a / \tau)$$

   - $\tau \to 0$: deterministic argmax (always pick the highest-prob
     residue).
   - $\tau = 1$: the model's natural distribution.
   - $\tau \to \infty$: uniform random.

   Higher temperature = more diverse sequences. Lower temperature =
   higher recovery but less diversity.

## Why graph networks (and not a transformer)?

ProteinMPNN uses **message passing on a k-nearest-neighbour graph** of
residues, with **k = 48** in the published configuration. Each residue talks to
its 48 nearest neighbours in space, not in sequence. This is far more
parameter-efficient than full self-attention because the operations respect the
locality of backbone interactions.

The concrete architecture is small enough to be worth stating: **3 encoder and
3 decoder message-passing layers, hidden dimension 128**, for a total of about
**1.7 M parameters**. That number stops being surprising once you see the
layer count.

Transformer-based alternatives such as **ESM-IF1** are bigger and, on their own
benchmarks, somewhat more accurate. ProteinMPNN's sweet spot is "small, fast,
runs on a 2 GB GPU, and you can sample a thousand designs while the alternative
loads".

The encoder-decoder structure is similar to a translation model:
backbone is the source language, sequence is the target. Hayduk's
"compressed database" view (module 10) applies here too — the
training set of (backbone, sequence) pairs gets compressed into
the model's weights.

## Recovery: what it does and doesn't measure

Recovery is the fraction of positions where the sampled sequence
matches the wild-type:

$$\text{Recovery} = \frac{1}{L} \sum_{i=1}^{L} \mathbb{1}[s_i^{\text{sampled}} = s_i^{\text{wt}}]$$

It's the standard inverse-folding benchmark for two reasons:

1. **Easy to compute.** No need for fitness assays.
2. **Universally available.** Every test PDB has a known sequence.

But it has issues:

- **The model isn't optimised for recovery.** It's optimised for
  $p(\text{aa} \mid \text{backbone})$, which is a distribution over plausible
  sequences. The wild-type isn't necessarily the most likely under
  this distribution.
- **Conserved positions trivialise the score.** A handful of highly
  conserved residues (catalytic, structural cores) are easy. The
  hard positions are the surface residues with dozens of
  alternatives. Recovery doesn't distinguish.
- **Ignores *function*.** A sequence with 0% recovery might fold
  identically and have the same function. Recovery says nothing
  about it being good or bad as a design.

The number that matters from the ProteinMPNN paper:

- **ProteinMPNN: 52.4 %** native sequence recovery on 402 monomer backbones.
- **Rosetta, on the same task: 32.9 %.**

That comparison is the paper's actual point, and it is the one that usually
gets dropped: a 1.7 M-parameter network beat the field's accumulated
physics-based design machinery by nearly twenty points, while running orders of
magnitude faster.

**Pitfall (do not build a leaderboard out of these):** ESM-IF1 reports 51.6 %
on *its own* CATH test set. That is a different benchmark with different
proteins, so "ESM-IF1 51.6 beats ProteinMPNN 49.4" — a comparison you will see —
is wrong twice over: wrong number for ProteinMPNN, and two numbers that were
never measured on the same thing.

Averages hide a lot. On an easy, tightly constrained backbone recovery reaches
70–80 %; on a highly designable one with many valid sequences, an excellent
model may only score 30–40 %. Which brings us to the real problem with this
metric.

## Connecting forward and inverse folding

The ESMFold-meets-ProteinMPNN loop:

```mermaid
flowchart LR
    A["target backbone"]
    B["ProteinMPNN sample"]
    C["candidate sequence"]
    D["ESMFold"]
    E["predicted structure"]
    F["compare with target"]

    A --> B --> C --> D --> E --> F
    F -. accept .-> G["select for wet lab"]
    F -. reject .-> B
```

This is the **filter** step: many ProteinMPNN samples are biologically
plausible but might not fold into the *exact* target. Folding them
back with ESMFold and computing RMSD/TM-score (module 19) lets you
filter to sequences that pass the round trip.

A typical protein-design pipeline:

1. Start with a target backbone (designed in RFdiffusion or borrowed
   from PDB).
2. Sample 100-1000 sequences via ProteinMPNN at $\tau = 0.1$.
3. Fold each with ESMFold; keep those with TM-score > 0.9 to the
   target backbone. That is a deliberately strict house threshold —
   the field's usual self-consistency pass marks are scTM > 0.5 or
   scRMSD < 2 Å, which module 21.5 shows are themselves two different
   tests. Tightening it here is a way of buying margin before the
   wet lab, not a different definition.
4. Score each with ESM-2 PLL (module 20) for "general protein
   plausibility".
5. Rank by combined score; pick top-10 for wet lab.

The Cradle pipeline (module 22) inserts an **assay-conditioned
predictor** between steps 3 and 5, so the score weights
"plausibility" and "in-vitro fitness" together.

## Why expression matters

ProteinMPNN sequences usually express better in *E. coli* than the
wild-type they're "designed from". The model learned the
composition statistics of well-expressing soluble proteins (more
charged surface residues, fewer cysteines, balanced
hydrophobicity), and bakes those statistics into every sample.

The most-cited version of that statistical bias is that ProteinMPNN-redesigned
sequences tend to be **easier to express and more thermostable** than their
wild-type counterparts. That much is well supported, and it is a real practical
benefit: the model has absorbed "what a well-behaved soluble protein looks
like" and applies it whether you asked or not.

**Aside:** a set of more specific claims circulates about these
biases — that ProteinMPNN sequences carry more negative net charge, use fewer
cysteines, and swap glycine and proline out of loops. Treat them as unsourced;
the last one is also chemically backwards, since proline *enforces* rigidity
rather than enabling flexibility. If the composition shift matters for your
work, measure it on your own designs rather than trusting folklore.

## Beyond recovery: real evaluation

In practice, you evaluate inverse-folding output by:

1. **Forward-fold** the sampled sequence and compare to the input
   backbone (TM-score > 0.9 here; see module 21.5 for the standard
   scTM > 0.5 / scRMSD < 2 Å criteria and why they disagree).
2. **Express in lab** and check solubility / stability.
3. **Functional assay** — does it bind / catalyse / fluoresce?

**Key idea:** step 1 is the one you should automate. Sample a sequence, fold it
back with ESMFold or an AF3-class model, and compare the prediction to the
backbone you started from — the **self-consistency TM-score**, scTM. It costs
nothing beyond a forward pass, it is the field's actual standard, and it
measures the thing you care about (does this sequence produce this shape?)
rather than the thing recovery measures (does this sequence look like the one
nature happened to pick?).

You have everything needed to build that loop: module 18 runs ESMFold locally,
and this module samples sequences. Wiring them together is the single highest
value thing you can add to this course for yourself.

**Pitfall:** scTM has a circularity problem worth naming. You are scoring a
design with a model whose training distribution overlaps the design model's. A
sequence can satisfy both models and still not fold in a tube. scTM is a
necessary filter, not sufficient evidence.

## Failure modes

- **Membrane proteins.** The training set is dominated by soluble
  proteins; ProteinMPNN samples are biased toward soluble-protein
  composition, which for membrane proteins is wrong.
- **Multi-domain proteins.** The model handles single chains well
  but struggles with inter-domain interfaces.
- **Very short sequences (< 20 residues).** Low recovery just
  because each position has many valid alternatives.
- **Backbones that don't actually fold.** ProteinMPNN happily
  generates sequences for impossible backbones; the round-trip
  test (forward-fold check) is essential.

## ESM-IF1 and others

**ESM-IF1** (Hsu et al., 2022) swaps the graph network for a transformer and
trains on a much larger set, augmenting the PDB with AlphaFold2 predictions. It
reports 51.6 % recovery on its own CATH test set. Reach for it if you already
have ESM infrastructure; reach for ProteinMPNN if you want something small,
local and fast.

**LigandMPNN** (Dauparas et al., *Nature Methods* 2025) is the one to know
about now. Same architecture family, extended to condition on **non-protein
atoms** — small molecules, nucleotides, metals — which is what you need for any
enzyme or binder design where the point is the thing being bound. Sequence
recovery near ligands jumps from 50.4 % to 63.3 %; near nucleotides from 35.2 %
to 50.5 %; near metals from 36.0 % to 77.5 %. It is 2.62 M parameters.

**Pitfall (two claims to unlearn):** there is no model called
"AlphaFold-Inverse-Fold" — no paper, no repository, no weights — and any
recovery figure attributed to it is fabricated. Separately, **AlphaFold3 does
not do inverse folding**. It is a forward model: it predicts structures of
complexes from given sequences and chemical components. It has no
sequence-design mode. The ligand-aware inverse-folding tool is LigandMPNN.

For most projects ProteinMPNN or LigandMPNN remains the default: small, fast,
accurate enough, MIT-licensed, and running locally.
