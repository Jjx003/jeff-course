## Gated attention, in detail

AlphaFold2 uses gated attention everywhere. The gate is a learned,
input-dependent multiplicative mask:

$$\mathbf{g} = \sigma(\mathbf{W}^G \mathbf{x})$$

$$\text{output} = \mathbf{g} \odot \text{Attention}(\mathbf{x})$$

Why gates help, mechanically:

- **Selective output flow.** Standard attention always passes its
  output through; gating lets the model output near-zero for
  positions / channels where the attention isn't useful, without
  fighting the residual stream.
- **Better optimisation.** Empirically, gated attention converges
  faster and to lower loss. The exact reason is debated, but a common
  hypothesis is that the multiplicative interaction between gate and
  attention output makes loss landscapes smoother.
- **Compatibility with deep stacks.** AlphaFold2 has 48 Evoformer
  blocks. Without gating, the residual stream tends to accumulate
  uncontrolled magnitude across so many layers; gates provide an
  attenuator.

## Pair bias, in detail

The pair-derived row attention bias deserves a closer look. From the
formula:

$$b_{ij} = \mathbf{w}_b^\top \mathbf{z}_{ij}$$

with $\mathbf{w}_b \in \mathbb{R}^{c_z}$ a learned vector. So each
attention head computes its own scalar bias from the pair
representation. There are typically 8 heads, so 8 different
projections of $\mathbf{z}_{ij}$.

What does the bias *do*? It modulates the attention scores before
softmax:

$$\alpha_{k, ij} \propto \exp\!\left(\frac{\mathbf{q}_{k, i}^\top \mathbf{k}_{k, j}}{\sqrt{c_h}} + b_{ij}\right)$$

A large positive $b_{ij}$ pushes attention from $i$ to $j$ up across
all sequences in the MSA. Conceptually:

> "The pair representation has decided $i$ and $j$ are spatially
> close. Make sure each row's representation at $i$ is informed by
> what's at $j$."

A large negative bias pushes attention down — "these positions
shouldn't share information".

This is the cleanest example of **structural priors influencing
sequence features** in the architecture. Without pair bias, row
attention would be sequence-context-only; with it, row attention is
structure-aware.

## Why the pair representation has its own attention

Module 15 mentions that the pair representation also goes through
attention operations (called "triangular attention" in the AlphaFold2
paper). We didn't unpack them in problem.md to keep the focus on the
MSA side. A short summary:

- **Triangular multiplicative update.** For each pair $(i, j)$,
  combine information from all triplets $(i, j, k)$ via outer
  products of $\mathbf{z}_{ik}$ and $\mathbf{z}_{kj}$. Encodes
  triangle-inequality-style consistency: if $i$ is close to $k$ and
  $k$ is close to $j$, then $i$ is at most a fixed distance from $j$.
- **Triangular attention.** Self-attention over either the row index
  ($i$) or the column index ($j$) of the pair representation, with
  another bias term that ties the two indices together.

These four operations (two multiplicative, two attention) are the
"pair-side" half of the Evoformer block. The MSA side and pair side
exchange information once per block via the outer product mean
(module 16) and the pair bias.

## Tensor shapes — concrete numbers

For a typical AlphaFold2 forward pass on a 200-residue protein with a
deep MSA:

- $\mathbf{m}$: $(512, 200, 256)$. ~26 M scalars.
- $\mathbf{z}$: $(200, 200, 128)$. ~5 M scalars.

Memory of activations across 48 Evoformer blocks (with
gradient-checkpointing): ~10-20 GB.

Compute per Evoformer block. To count it, take every matrix multiply in the
block, count its multiply-accumulates (MACs) and double them, since one MAC is
two FLOPs. The shapes are AlphaFold2's defaults: $c_m = 256$, $c_z = 128$, MSA
attention with $h = 8$ heads of width $c_h = 32$, an outer-product width
$c' = 32$, triangular attention with 4 heads of 32, triangular multiplication
with 128 channels, and transitions that widen by 4. Each attention has five
$c \times c$ projections (query, key, value, gate, output). At $S = 512$,
$L = 200$:

- Row attention (with pair bias): projections $2 \cdot 5 S L c_m^2 \approx 67$ G,
  plus scores and weighted sum $2 \cdot 2 S L^2 (h c_h) \approx 21$ G: **~88 GFLOPs**.
- Column attention: the same 67 G of projections, plus $2 \cdot 2 L S^2 (h c_h) \approx 54$ G: **~121 GFLOPs**.
- MSA transition: $2 \cdot S L \cdot 2 \cdot c_m \cdot 4 c_m \approx$ **107 GFLOPs**.
- Outer product mean (module 16): the sum over $S$ of $c' \times c'$ outer
  products for every pair, the projection of each flattened $c'^2$ vector to
  $c_z$, and the two input projections,
  $2\,(S L^2 c'^2 + L^2 c'^2 c_z + 2 S L c_m c') \approx 42 + 10 + 3$: **~56 GFLOPs**.
- Triangular operations (two multiplicative updates, two attentions): the
  $L^3$ contractions cost $2 \cdot (2 + 4) L^3 c_z \approx 12$ G and their
  projections about 29 G: **~41 GFLOPs**.
- Pair transition: $2 \cdot L^2 \cdot 2 \cdot c_z \cdot 4 c_z \approx$ **10 GFLOPs**.

Total per block: **~420 GFLOPs**; across 48 blocks, roughly **20 TFLOPs** per
trunk pass, before the Extra MSA Stack, the structure module, and recycling
(three recycles make it four trunk passes).

Here is how those terms trade off as the protein gets longer:

![Two panels. Left, a log-log plot of GFLOPs per Evoformer block against sequence length for six operations: triangular operations, outer product mean, row attention, column attention, MSA transition and pair transition. The five largest lines meet near 440 residues, after which the cubic triangular line is the highest. Right, the same data as a stacked share plot: the triangular share is about a tenth of the block at 200 residues, becomes the largest single term near 440, and passes half the block only near 1,540 residues, with dashed lines at both points.](/courses/protein-folding/15-evoformer-cost.svg)

**Key idea:** at a full MSA depth of 512 the block is mostly MSA-side work up to a
few hundred residues. The $O(L^3)$ triangular operations become the single
largest term near 440 residues and pass half the block's FLOPs only near 1,540.
So, counted in FLOPs, the triangle is a slow takeover rather than a cliff. Where
it bites first is **memory**: computed in one piece, triangular attention holds
an $(L, L)$ score matrix for every row and head, $4 L^3$ numbers in all: 32
million at $L = 200$, 4 billion at $L = 1000$. Implementations chunk it to
survive, and that is why AlphaFold2 crops long targets during
training and why every later architecture has an opinion about the triangle.

**Pitfall:** a forward pass for a 200-residue protein is seconds to tens of
seconds on an A100, not minutes. The minutes are **MSA search** — building the
alignment against databases of billions of sequences before the network sees
anything. Attributing that time to the model is a common and consequential
mistake, because it makes ESMFold's speed-up look like an architectural win when
most of it is simply not doing the database search.

## Why $S = 512$?

AlphaFold2 clusters its MSA down to 512 rows for the main Evoformer, for
tractability: column attention is $O(S^2)$, so $S = 1024$ would be four times
the cost in that term alone.

**Pitfall:** it does not follow, and it is not true, that deeper alignments stop
helping past 512. AlphaFold2 keeps the rest — an **Extra MSA Stack** processes
up to **5,120 further sequences** with a cheaper block and feeds its output into
the pair representation. The 512 cap is a statement about the cost of the
expensive stack, not about where evolutionary information runs out. (The extra
stack is one of the least-discussed parts of the architecture and one of the
more important ones.)

## Recycling

AlphaFold2 runs the trunk — Evoformer plus structure module — **four times**,
feeding each iteration's output back in as part of the next iteration's input.
The paper's `num_recycle = 3` means three *recyclings* on top of one initial
pass, which is `N_cycle = 4` in Algorithm 2 and the reason Figure 4b's x-axis
runs over 192 = 48 × 4 blocks.

**Notation:** "three recyclings" and "four passes" describe the same thing, and
mixing them up throws every compute estimate off by 33 %. Module 16's arithmetic
uses 48 × 4 = 192.

The first pass produces a rough fold; the rest refine it. Recycling is the
architectural form of the intuition that folding is iterative — pin down some
backbone, use it to predict more, refine.

**Pitfall (about ESMFold):** you will read that ESMFold drops recycling for
speed, and that this explains its accuracy gap. It does not drop recycling.
ESMFold has a 48-block folding trunk and recycles through it — HuggingFace
exposes `num_recycles` on the model. What ESMFold drops is the MSA. Module 17
gets this right; a great deal of secondary material does not.

## What the structure module does

Once the Evoformer outputs $\mathbf{s}$ (single representation,
length $L$) and $\mathbf{z}$ (pair representation, $L \times L$), the
**structure module** turns them into 3-D coordinates.

The mechanism is:

1. Initialise each residue at the origin with identity rotation.
2. Predict per-residue affine transforms (translation + quaternion
   rotation) from $\mathbf{s}$ and $\mathbf{z}$.
3. Apply them iteratively (8 layers of "IPA" — Invariant Point
   Attention — interleaved with backbone updates).
4. Out comes a per-residue affine giving the position and orientation
   of each backbone frame.

This is its own complex topic and deserves a separate module — we
won't cover it in detail here. The important takeaway is that the
Evoformer's job is to produce the **right pair representation**;
the structure module's job is to read off coordinates from it.

## Comparing to module 10's framing

The compressed-database analogy from module 10 still applies, but
extended:

- **The compressed database** consists of patterns about both
  *single sequences* (in the MSA representation channels) and
  *residue pairs* (in the pair representation).
- **The query** is the input MSA + sequence, processed iteratively
  through 48 layers of attention.
- **The retrieved match** is the pair representation, which encodes
  pairwise residue information that maps directly to a 3-D fold.

Compared to a sequence-only PLM:

- AlphaFold2 has the *explicit* MSA at inference time → it can
  exploit MSA-derived signal directly.
- AlphaFold2 has *explicit* pair representation → contact / distance
  prediction is built into the architecture, not something inferred.
- AlphaFold2 is *trained on (sequence, structure) pairs from the
  PDB* → its loss has a direct structural component, unlike
  ESM-2's pure-sequence MLM.

These three architectural commitments are what made AlphaFold2 work
in 2020. ESMFold (module 17) shows that you can give them all up
*if* you scale the language model enough — and lose only a little
accuracy in exchange for huge speed and removal of the MSA dependency.
