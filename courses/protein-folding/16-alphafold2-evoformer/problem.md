The Evoformer is the part of AlphaFold2 everyone points at and almost nobody can
describe. It is forty-eight copies of one block, and that block does five things
to two tensors. This module takes apart three of the five; module 17 does the
one that matters most.

Read this one slowly. It is the densest module in the course, and everything
after it — ESMFold, AlphaFold3, the whole open co-folding family — is a variation
on what is in here.

## What goes into AlphaFold2

AlphaFold2 (Jumper et al, 2021) takes three inputs:

1. **The query sequence** — a single protein sequence of length $L$.
2. **A multiple sequence alignment (MSA)** — typically thousands of
   homologous sequences aligned to the query, sharing the same length
   $L$ (with gaps).
3. **Templates** (optional) — a handful of similar PDB structures the
   network can use as starting hypotheses.

The MSA is the load-bearing input: with a deep one, the network has access to
**co-evolutionary signal** — which residue pairs co-vary across evolutionary
history. Run AlphaFold2 on a single sequence and CASP14 accuracy drops to about
0.37 lDDT against 0.85 with the full pipeline, which is what motivates ESMFold
in module 18.

**Pitfall:** that is a statement about the deployed system on hard targets, not
an architectural fact, and the paper's own ablation is gentler — it replaces the
raw MSA with its first- and second-order statistics and finds the loss real but
not catastrophic. "Remove the MSA and it collapses" is the kind of claim that
survives because it is memorable.

The output of the Evoformer is two tensors:

- A **single representation** $\mathbf{s} \in \mathbb{R}^{L \times c_s}$ — the per-residue feature for the query sequence.
- A **pair representation** $\mathbf{z} \in \mathbb{R}^{L \times L \times c_z}$ — features for every pair of residues; effectively a learned distance map / contact map / orientation map.

The structure module (downstream of the Evoformer) takes these and
produces 3-D coordinates. We focus on the Evoformer in this module
and the next.

## The two key tensor shapes

Let:

- $S$ = number of sequences in the MSA (often ~512 for a deep input).
- $L$ = number of residue columns.
- $c_m$ = MSA channel dimension (256 by default).
- $c_z$ = pair channel dimension (128 by default).

Then:

- The **MSA representation** $\mathbf{m} \in \mathbb{R}^{S \times L \times c_m}$ — one feature vector per sequence per column.
- The **pair representation** $\mathbf{z} \in \mathbb{R}^{L \times L \times c_z}$ — one feature vector per pair of columns, independent of $S$.

### A toy MSA to hold in your head

Picture $\mathbf m$ as a spreadsheet. Each row is one sequence, each column
is one alignment position, and each *cell* holds a list of $c_m$ numbers (the
"channels") instead of a single letter. Here is a toy with $S = 3$ and
$L = 4$, showing the letters the cells start from:

```text
            col 1  col 2  col 3  col 4
seq 1 (query) A      C      D      E
seq 2         A      C      K      E
seq 3         A      G      K      Q
```

The two attentions read this grid in two directions:

- **Row attention** works along one row at a time. Seq 1's col 3 cell looks
  at seq 1's cols 1, 2, 3, 4. Each row gets its own $4 \times 4$ table of
  weights, so the weights have shape $(S, L, L) = (3, 4, 4)$. The question it
  asks is: which positions of this sequence are relevant to this position?
- **Column attention** works down one column at a time. Col 3 of seq 1 (D)
  looks at col 3 of seqs 1, 2, 3 (D, K, K). Each column gets its own
  $3 \times 3$ table, so the weights have shape $(L, S, S) = (4, 3, 3)$. The
  question it asks is: what do the relatives have at this same position?

The pair representation $\mathbf z$ has no sequence axis. It is one
$4 \times 4$ grid of cells, one per *pair of columns*, shared by all three
rows. Counting score entries in the toy gives $3 \cdot 4 \cdot 4 = 48$ for
rows and $4 \cdot 3 \cdot 3 = 36$ for columns. That is the $SL^2$ against
$LS^2$ difference you will see in the cost formulas below.

The Evoformer block updates both tensors through a sequence of
operations. Module 16 covers row + column attention; module 17 covers
the outer-product-mean operation that injects MSA signal into the pair
representation.

## A single Evoformer block

```mermaid
flowchart TB
    msa_in["MSA m<br/>(S, L, c_m)"] --> row["Row-wise<br/>gated attention<br/>biased by pair"]
    row --> col["Column-wise<br/>gated attention"]
    col --> trans["MSA transition<br/>(2-layer MLP, 4x)"]
    trans --> opm["Outer Product Mean<br/>(see module 17)"]
    pair_in["Pair z<br/>(L, L, c_z)"] --> tri["Triangular updates<br/>+ pair attention"]
    opm --> pair_update((+))
    tri --> pair_update
    pair_update --> pair_out["Pair z'<br/>(L, L, c_z)"]
    trans --> msa_out["MSA m'<br/>(S, L, c_m)"]
    pair_in -.-> row
```

Or, drawn with the pair side's operations named rather than collapsed:

![A block diagram of one Evoformer block. On the left, the MSA representation feeds row-wise attention, then column-wise attention, then an MSA transition. On the right, the pair representation feeds two triangular multiplicative updates, two triangular attentions, and a pair transition. Two coloured arrows cross between the stacks: the pair representation biasing row attention, and the outer product mean writing the MSA side's output back into the pair representation.](/courses/protein-folding/15-evoformer-block.svg)

**Key idea:** the two stacks would be entirely independent were it not for the
two coloured arrows. Everything interesting about the Evoformer is in those two
crossings — the pair bias (this module) and the outer product mean (module 17).
AlphaFold2 stacks 48 of these blocks and runs the whole stack four times.

## Row-wise gated self-attention with pair bias

The MSA representation is a 3-D tensor $\mathbf{m} \in \mathbb{R}^{S \times L \times c_m}$. Row attention treats each row $k \in \{1, \dots, S\}$ as a sequence of length $L$ and runs self-attention along that row. Same as a normal sequence transformer, but with two modifications.

### The vanilla part

For each row $k$, project to queries / keys / values:

$$\mathbf{q}_{k, i} = \mathbf{W}^Q \mathbf{m}_{k, i}, \quad \mathbf{k}_{k, i} = \mathbf{W}^K \mathbf{m}_{k, i}, \quad \mathbf{v}_{k, i} = \mathbf{W}^V \mathbf{m}_{k, i}$$

Compute attention weights:

$$\alpha_{k, ij} = \text{softmax}_j\!\left(\frac{\mathbf{q}_{k, i}^\top \mathbf{k}_{k, j}}{\sqrt{c_h}} + b_{ij}\right)$$

The output at position $(k, i)$ is

$$\mathbf{m}'_{k, i} = \mathbf{g}_{k, i} \odot \sum_{j=1}^{L} \alpha_{k, ij}\, \mathbf{v}_{k, j}$$

Reading the symbols: $\mathbf q$ (query) is what position $i$ is looking
for, $\mathbf k$ (key) is what position $j$ offers, and their dot product is
a match score. Softmax turns a row of scores into weights that are positive
and add up to 1. $\mathbf v$ (value) is the content that gets averaged using
those weights. $c_h$ is the length of each head's query/key vectors, and
dividing by $\sqrt{c_h}$ keeps the scores from growing with vector length.

Toy softmax: position $i$ has scores $[1, 0, 0]$ against $j = 1, 2, 3$.
Exponentiate to $[2.72, 1, 1]$ and divide by the total, 4.72, to get weights
$\approx [0.58, 0.21, 0.21]$. Then $\mathbf m'_{k,i}$ is
$0.58\,\mathbf v_1 + 0.21\,\mathbf v_2 + 0.21\,\mathbf v_3$, a weighted average
of what the three positions offer.

### The two AlphaFold2 modifications

**Modification 1: pair-derived bias $b_{ij}$.**

The attention bias $b_{ij} = \mathbf{w}_b^\top \mathbf{z}_{ij}$ is a
learned linear projection of the **pair representation** at
positions $(i, j)$. This is the channel through which the pair
representation influences the MSA representation:

> "If the pair representation says positions $i$ and $j$ are likely
> in contact, increase the attention from $i$ to $j$ within every
> row."

The bias is row-shared: every sequence $k$ uses the same $b_{ij}$,
which is a function only of pair channels.

Toy, continuing from the softmax above. Suppose the pair representation gives
$b_{i,\cdot} = [0, 0, 1]$, a nudge toward $j = 3$. The scores become
$[1, 0, 1]$, exponentials $[2.72, 1, 2.72]$, and weights $\approx [0.42,
0.16, 0.42]$. Position 3 went from 21 % of the attention to 42 %, and the
same nudge applies in every row of the MSA.

**Modification 2: gating $\mathbf{g}_{k, i}$.**

Before mixing the attention output back into the residual stream, it
is gated element-wise by

$$\mathbf{g}_{k, i} = \text{sigmoid}\!\left(\mathbf{W}^G \mathbf{m}_{k, i}\right)$$

A sigmoid squashes any number into the range 0 to 1: sigmoid(0) = 0.5,
sigmoid(4) ≈ 0.98, sigmoid(−4) ≈ 0.02. The $\odot$ means channel-by-channel
multiplication, so each channel of the attention output is kept almost whole,
halved, or almost switched off. Toy: output $[2.0, -1.0]$ with gate
$[0.98, 0.02]$ passes on $[1.96, -0.02]$.

This is a sigmoid-gated bottleneck. The gate is a learned function of
the input and lets the network decide *how much* of the attention
output to actually pass through. AlphaFold2's authors found gating to
help convergence; it's now a standard component in many subsequent
models including ESMFold's structure module.

### The shape walk-through

| Operation | Input shape | Output shape |
|---|---|---|
| Input MSA | $(S, L, c_m)$ | — |
| QKV projections | — | $(S, L, c_h)$ each |
| Per-row attention scores | — | $(S, L, L)$ |
| Add pair bias $b_{ij}$ | — | $(S, L, L)$ |
| Softmax over $j$ axis | — | $(S, L, L)$ |
| Apply to values | — | $(S, L, c_h)$ |
| Concatenate heads, project, gate | — | $(S, L, c_m)$ |

The part of row attention that grows fastest with length is the $(S, L, L)$
score tensor: $O(S L^2 c_h)$ FLOPs per head. At $L = 200$ the projections, which
grow only linearly in $L$, still cost about three times as much; the scores
take over past about 640 residues (theory.md counts both).

## Column-wise gated self-attention

Now turn the MSA on its side. For each column $i \in \{1, \dots, L\}$,
treat $\mathbf{m}_{1, i}, \dots, \mathbf{m}_{S, i}$ as a sequence of
length $S$ and run self-attention down that column.

This time **there is no pair bias** — the pair representation is
defined per column-pair, so it doesn't naturally bias an attention
that operates *within* a column. Otherwise the formula is the same:

$$\mathbf{q}_{i, k} = \mathbf{W}^Q \mathbf{m}_{k, i}, \quad \mathbf{k}_{i, k}, \mathbf{v}_{i, k} \text{ analogously}$$

$$\alpha_{i, kk'} = \text{softmax}_{k'}\!\left(\frac{\mathbf{q}_{i, k}^\top \mathbf{k}_{i, k'}}{\sqrt{c_h}}\right)$$

$$\mathbf{m}'_{k, i} = \mathbf{g}_{k, i} \odot \sum_{k'=1}^{S} \alpha_{i, kk'}\, \mathbf{v}_{i, k'}$$

The compute cost is $O(L S^2 c_h)$ — the dominant term flips to $S^2$
because we're now attending across the $S$ axis at each column.

### Why column attention?

This is where **co-evolution** explicitly enters the architecture.

Think about what column attention does: at column $i$, sequence $k$'s
representation is updated by attending to all other sequences at the
same column. The network *can* learn to attend strongly between sequences
that share a residue at column $i$. In the toy, col 3's D in seq 1 could
weight the two Ks lightly and itself heavily, or the reverse. Which pattern
it learns is set by training, not by hand. If column $i$ is
highly conserved across the MSA, *all* the column-$i$ attention
distributions pile up on the same residue identity, creating a
coherent representation.

Conversely, if column $i$ is variable but **co-varies** with column
$j$ (the "co-evolution" idea from module 7), the row attention
(modification 1 above) and column attention together carry the
co-variation signal across the rest of the network.

## MSA transition

After both attention operations, each row of the MSA representation
passes through a small two-layer feedforward network:

$$\mathbf{m}'_{k, i} = \mathbf{W}_2\, \sigma(\mathbf{W}_1 \mathbf{m}_{k, i})$$

with $\mathbf{W}_1 \in \mathbb{R}^{4 c_m \times c_m}$ (the standard
4× expansion) and a non-linearity $\sigma$ (ReLU in AlphaFold2). This
plays the same role as the FFN in module 10's vanilla transformer
— per-position pattern memorisation.

## The full block, step by step

Pseudocode for one Evoformer block, MSA side:

```text
m_in:  shape (S, L, c_m)
z_in:  shape (L, L, c_z)

# Row attention with pair bias
b = LinearProjection(z_in)         # (L, L) bias
m = m_in + GatedRowAttn(m_in, bias=b)

# Column attention
m = m + GatedColAttn(m)

# Transition
m = m + FFN(m)

# (See module 17: m and z are coupled via outer-product-mean)
m_out = m
```

In each addition step, we apply LayerNorm before the attention/FFN
(pre-norm convention). Skipped here for clarity.

## Tensor shapes summary

| Symbol | Shape | Meaning |
|---|---|---|
| $\mathbf{m}$ | $(S, L, c_m)$ | MSA representation |
| $\mathbf{z}$ | $(L, L, c_z)$ | Pair representation |
| $\mathbf{q}, \mathbf{k}, \mathbf{v}$ (row) | $(S, L, c_h)$ | Per-row attention projections |
| $\alpha$ (row) | $(S, L, L)$ | Per-row attention weights |
| $\alpha$ (col) | $(L, S, S)$ | Per-column attention weights |
| $b$ | $(L, L)$ | Pair-derived row attention bias |

Defaults: $S \approx 512$, $L$ varies (typically 100-1000), $c_m = 256$, $c_z = 128$, 8 attention heads with $c_h = 32$.

## Why two attention directions matter

Single-axis attention can't capture both within-sequence and
across-sequence dependencies in one pass. AlphaFold2's design splits
the MSA representation update into two complementary axes:

- **Row attention with pair bias** — *within a single sequence*,
  every position attends to every other position, biased by
  structural priors. This propagates structural signal back into
  sequence features.
- **Column attention** — *across sequences*, every sequence attends
  to all the others at the same column. This propagates evolutionary
  conservation signal directly.

Module 17 introduces the third leg — outer product mean — which
takes the just-updated MSA representation and projects column-pair
co-variation into updates of the pair representation. The three
operations together form one full circuit through which structure
and evolution iterate refinement.

### What replaced this

AlphaFold3 (2024) keeps the pair representation as the core data structure and
splits the trunk in two.

A shallow **MSA module** — just **4 blocks** — runs the outer product mean plus
a cheaper operation called *pair-weighted averaging* in place of gated row
attention, and then **throws the MSA representation away entirely**. Everything
downstream is the **Pairformer**: 48 blocks operating on the single and pair
representations only, with no MSA representation present at all. Triangle
updates, triangle attention, and single-attention-with-pair-bias.

**Pitfall:** it is often said that AF3 "simplified the Evoformer into a shallower
Pairformer with column attention removed". Two things wrong with that. The
Pairformer is the *same depth* as the Evoformer — 48 blocks — so it is a simpler
block, not a shallower stack. And it does not contain a shallow MSA stack; the
MSA is handled in a separate, earlier stage and then discarded.

The reason for the change is downstream: AF3 replaces the SE(3)-equivariant
structure module with a diffusion model over atom coordinates, which leans much
harder on the pair representation. The row-attention-with-pair-bias machinery
you are learning here is still the conceptual core. Module 29 covers AF3 and its
open siblings.

## Recap

- AlphaFold2's Evoformer maintains two tensors: an **MSA
  representation** $\mathbf{m} \in \mathbb{R}^{S \times L \times c_m}$
  and a **pair representation** $\mathbf{z} \in \mathbb{R}^{L \times L \times c_z}$.
- **Row attention with pair bias** updates each MSA row using
  within-sequence attention biased by the pair representation. The
  pair → MSA channel.
- **Column attention** updates each MSA column using across-sequence
  attention. The co-evolution channel.
- **Gating** modulates how much of each attention output is mixed
  back in.
- **MSA transition** is a per-position 4×-expanded FFN.

Next module: the outer product mean, which is how the freshly-updated
MSA representation injects co-evolutionary signal into the pair
representation.
