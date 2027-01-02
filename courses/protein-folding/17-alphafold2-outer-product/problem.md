Module 16 showed the pair representation reaching into the MSA, as a bias on row
attention. This module is the arrow going the other way, and it is one
operation — three lines of maths, in my view the most elegant thing in the
AlphaFold2 architecture.

## Where module 16 left off

The Evoformer maintains two tensors:

- MSA representation $\mathbf{m} \in \mathbb{R}^{S \times L \times c_m}$
- Pair representation $\mathbf{z} \in \mathbb{R}^{L \times L \times c_z}$

Module 16 explained how the pair representation feeds back into the
MSA via row attention's pair bias. This module unpacks the reverse
channel: **how the MSA representation updates the pair representation**.

The mechanism is a single operation called the **outer product mean
(OPM)**. It is, in the author's view, the most beautiful piece of the
AlphaFold2 architecture — a clean mathematical realisation of "use
column-pair co-evolution to update structural hypotheses".

## The operation, in one formula

Let $\mathbf{m}_{k, i} \in \mathbb{R}^{c_m}$ be the MSA representation
for sequence $k$ at column $i$. The outer product mean defines an
update to the pair representation $\mathbf{z}_{ij}$ as follows.

1. **Two linear projections** of the MSA:

   $$\mathbf{a}_{k, i} = \mathbf{W}^A \mathbf{m}_{k, i}, \quad \mathbf{b}_{k, i} = \mathbf{W}^B \mathbf{m}_{k, i}$$

   with $\mathbf{a}_{k, i}, \mathbf{b}_{k, i} \in \mathbb{R}^{c'}$
   (a smaller channel dimension, typically $c' = 32$).

2. **Outer product** for every $(k, i, j)$ triple:

   $$\mathbf{O}_{k, ij} = \mathbf{a}_{k, i} \otimes \mathbf{b}_{k, j} \in \mathbb{R}^{c' \times c'}$$

   An outer product is a multiplication table: entry $(r, s)$ is $a_r \cdot
   b_s$. Toy with $c' = 2$: $\mathbf a = [1, 2]$ and $\mathbf b = [3, 0]$ give

   $$\mathbf a \otimes \mathbf b = \begin{bmatrix} 1\cdot3 & 1\cdot0 \\ 2\cdot3 & 2\cdot0 \end{bmatrix} = \begin{bmatrix} 3 & 0 \\ 6 & 0 \end{bmatrix}$$

   The dot product of the same two vectors is $1\cdot3 + 2\cdot0 = 3$, a
   single number. It is the sum of the table's diagonal and nothing else.

3. **Mean over sequences:**

   $$\bar{\mathbf{O}}_{ij} = \frac{1}{S} \sum_{k=1}^{S} \mathbf{O}_{k, ij}$$

4. **Flatten + linear projection** to produce a pair-representation
   update:

   $$\Delta \mathbf{z}_{ij} = \mathbf{W}^O \, \text{flatten}(\bar{\mathbf{O}}_{ij}) \in \mathbb{R}^{c_z}$$

5. **Add to the pair representation:** $\mathbf{z}_{ij} \mathrel{+}= \Delta \mathbf{z}_{ij}$.

In compact form:

$$\boxed{\;\Delta \mathbf{z}_{ij} = \mathbf{W}^O\,\text{flatten}\!\left( \frac{1}{S} \sum_{k=1}^{S} \mathbf{a}_{k, i} \otimes \mathbf{b}_{k, j} \right)\;}$$

That is the whole operation. In shapes:

![A block diagram. The MSA rows at column i and the MSA rows at column j, each shape S by c, both feed an outer product taken per sequence, giving shape S by c by c. That is averaged over the S sequences to give c by c, then flattened and projected down to the pair channel dimension.](/courses/protein-folding/16-outer-product-mean.svg)

> **Try it:** before reading on, answer two questions. Why an *outer* product
> rather than a dot product? And why a *mean* over sequences rather than
> concatenating them?
>
> **Answer:** A dot product would collapse the two columns to a single number,
> and co-evolution lives precisely in *which channel at $i$ goes with which
> channel at $j$* — the off-diagonal structure is the signal. The outer product
> keeps all $c' \times c'$ of those pairings.
>
> The mean is forced by shape. The pair tensor has no sequence axis, so the $S$
> axis has to go somewhere, and it has to go in a way that does not depend on
> the order the homologues happened to arrive in. Averaging is the
> permutation-invariant way to lose an axis. (Attention over $S$ would also be
> permutation-equivariant and would cost $O(S^2)$ — which is exactly what column
> attention does, one step earlier, at the point where it is affordable.)

```mermaid
flowchart TB
    msa["MSA m<br/>(S, L, c_m)"] --> projA["Linear W^A"]
    msa --> projB["Linear W^B"]
    projA --> a["a (S, L, c')"]
    projB --> b["b (S, L, c')"]
    a --> outer["Outer products<br/>per sequence per pair"]
    b --> outer
    outer --> avg["Mean over<br/>sequences (S axis)"]
    avg --> flat["Flatten<br/>(c'*c' channels)"]
    flat --> projO["Linear W^O"]
    projO --> dz["delta z<br/>(L, L, c_z)"]
```

## Why the outer product captures co-evolution

This is the key intuition. Suppose the MSA has thousands of
sequences, and at columns $i$ and $j$ we observe the following pattern:

- 30 % of sequences have $A$ at column $i$ and $B$ at column $j$.
- 30 % of sequences have $C$ at column $i$ and $D$ at column $j$.
- 40 % of sequences have other combinations.

This is **co-variation**: when column $i$ is $A$, column $j$ tends to
be $B$; when $i$ is $C$, $j$ tends to be $D$. Pairs that co-vary like
this are usually in physical contact in the folded structure (residue
$j$ "compensates" for mutations at residue $i$).

How does the OPM detect this?

- The encoder $\mathbf{W}^A$ produces a vector $\mathbf{a}_{k, i}$
  that depends on what residue $k$ has at column $i$. Sequences with
  $A$ at $i$ get one direction, sequences with $C$ at $i$ get another.
- Similarly $\mathbf{W}^B$ gives $\mathbf{b}_{k, j}$ a direction
  depending on what residue $k$ has at column $j$.
- The outer product $\mathbf{a}_{k, i} \otimes \mathbf{b}_{k, j}$ is
  a $c' \times c'$ matrix that captures the *joint* identity: it's
  one "shape" of matrix when both are $A, B$, a different shape when
  both are $C, D$, and a third when they mismatch.
- **Averaging over sequences** lets the consistent patterns (the
  $A$-$B$ pair, the $C$-$D$ pair) accumulate, while the random
  combinations partially cancel.

### The same argument with four sequences and 2-number vectors

Make the projections as simple as possible. At column $i$, residue A maps to
$\mathbf a = [1, 0]$ and C maps to $[0, 1]$. At column $j$, B maps to
$\mathbf b = [1, 0]$ and D maps to $[0, 1]$. Each outer product is then a
$2 \times 2$ table with a single 1 in the cell for that sequence's pair of
letters (rows A, C; columns B, D). Average over four sequences:

| MSA at $(i, j)$ | Mean outer product | Mean dot product |
|---|---|---|
| AB, CD, AB, CD (co-vary) | $\begin{bmatrix} 0.5 & 0 \\ 0 & 0.5 \end{bmatrix}$ | 1.0 |
| AD, CB, AD, CB (co-vary, other pairing) | $\begin{bmatrix} 0 & 0.5 \\ 0.5 & 0 \end{bmatrix}$ | 0.0 |
| AB, AD, CB, CD (independent) | $\begin{bmatrix} 0.25 & 0.25 \\ 0.25 & 0.25 \end{bmatrix}$ | 0.5 |

Three things to see:

- **Co-variation shows up as a lopsided table.** When the columns are
  independent, every cell equals (frequency at $i$) × (frequency at $j$) =
  0.5 × 0.5 = 0.25, a flat table. The co-evolution signal is how far the table
  departs from flat. Subtract the flat 0.25 and the co-varying table
  becomes $\begin{bmatrix} 0.25 & -0.25 \\ -0.25 & 0.25 \end{bmatrix}$ while
  the independent table becomes all zeros. That difference is a covariance.
- **The dot product mixes the cases up.** The second MSA co-varies just as
  perfectly as the first, but its dot product is 0, lower than the
  independent case. The outer product keeps *which* letter goes with which.
- **Order does not matter.** Shuffle the four sequences and every mean is
  unchanged.

The real network does not use one-hot letters, and nothing forces it to
subtract the flat baseline exactly. The learned $\mathbf W^A$, $\mathbf W^B$
and $\mathbf W^O$ decide which departures from flat are worth reading out.
The toy shows why the *form* (outer product, then mean) has room to carry
the signal at all.

Hayduk's framing, paraphrased:

> If residues $i$ and $j$ co-vary across the MSA, the same "shape"
> of outer product appears repeatedly across many sequences and
> survives the averaging. If they vary independently, the outer
> products point in random directions and the average tends to zero.

("Tends to zero" is exact only once the flat baseline from the toy above is
removed. With raw one-hot vectors, independence gives a flat table, not an
empty one.)

The final linear projection $\mathbf{W}^O$ reads the surviving
patterns out into pair-representation space.

## Why it's an outer product, not a dot product

A dot product $\mathbf{a}_{k, i}^\top \mathbf{b}_{k, j}$ would
collapse the joint identity to a single scalar. You'd lose all
information about *which* combinations co-vary and only retain "how
much" — e.g. "these positions correlate" versus the much richer "the
positions correlate by alternating between $A$-$B$ and $C$-$D$".

The outer product preserves the full $c' \times c'$ joint space, so
the model can encode multi-pattern co-variation. The flatten + linear
step then projects this back to $c_z$ pair channels, learning which
specific patterns are useful.

## Tensor shapes walk-through

| Operation | Input | Output |
|---|---|---|
| Input MSA | $(S, L, c_m)$ | — |
| Project to $\mathbf{a}$ | $(S, L, c_m)$ | $(S, L, c')$ |
| Project to $\mathbf{b}$ | $(S, L, c_m)$ | $(S, L, c')$ |
| Outer products $\mathbf{a}_{k,i} \otimes \mathbf{b}_{k,j}$ | — | $(S, L, L, c', c')$ |
| Mean over sequences (axis 0) | — | $(L, L, c', c')$ |
| Flatten last two axes | — | $(L, L, c'^2)$ |
| Linear $\mathbf{W}^O$ | — | $(L, L, c_z)$ |

With the typical defaults $c' = 32$, $c'^2 = 1024$. The flattened
tensor is $(L, L, 1024)$ which is then projected to $(L, L, c_z)$
with $c_z = 128$. The linear projection $\mathbf{W}^O$ has shape
$(c_z, c'^2) = (128, 1024)$ — about 130k parameters.

The intermediate $(S, L, L, c'^2)$ tensor is the bottleneck: at
$S = 512$, $L = 200$, $c'^2 = 1024$ it's $\sim 10^{10}$ float
entries. AlphaFold2 fuses operations to avoid materialising it
explicitly; you compute the mean and projection directly in a single
batched einsum.

## How OPM and pair attention interact

Each Evoformer block applies, in order:

1. Row attention with pair bias — pair → MSA channel.
2. Column attention — co-evolution within MSA.
3. MSA transition — per-position MSA refinement.
4. **Outer product mean** — MSA → pair channel (this module).
5. Triangle multiplicative updates and triangle attention — pair-side
   refinement.

Steps 1, 4 and 5 form a complete information loop: pair → MSA → pair-update →
pair-refinement → next block. That loop runs 48 times per trunk pass, and the
trunk runs **four** times — one initial pass plus three recyclings — so
48 × 4 = **192** blocks execute for a single prediction.

## Connection to module 7's MSA conservation

Module 7 had you compute Shannon entropy per column. The OPM is a
generalisation of that idea to *pairs* of columns:

- Module 7 asked "is column $i$ conserved?" — a 1-D statistic.
- OPM asks "do columns $i$ and $j$ co-vary together?" — a 2-D
  statistic.

The MSA columns AlphaFold2 cares about are the high-entropy ones
(variable but co-varying with other variable columns). Conserved
columns are useful too (they carry the "this position is
structurally critical" signal), but the *pair-prediction* power comes
from co-variation, which OPM is designed to extract.

In pre-AlphaFold methods, this was done explicitly with mutual
information ($I(i, j)$) or direct coupling analysis (DCA). AlphaFold2
replaces that explicit statistical computation with a learned
operation that has the same *form* — outer product, mean, project —
but with parameters trained end-to-end on structure prediction.

## Why this beats explicit DCA

Two reasons.

1. **End-to-end gradients.** The OPM's $\mathbf{W}^A, \mathbf{W}^B,
   \mathbf{W}^O$ are learned via gradient descent on the structure
   prediction loss. Explicit DCA computes its statistic with a fixed
   formula and feeds it to a separate model. The end-to-end
   formulation lets the network shape the projections to maximise
   downstream structure accuracy, not just to maximise a generic
   co-evolution score.
2. **Many parallel views.** The 32-dimensional $\mathbf{a}, \mathbf{b}$
   space lets the network encode multiple co-evolution "channels" at
   once: one for sequence-context-aware co-variation, one for
   secondary-structure-aware co-variation, etc. DCA collapses to a
   single scalar per pair.

**Pitfall (getting the comparison right):** it is tempting to say AlphaFold2
beat DCA by thirty-odd GDT_TS points. Its actual CASP14 rivals were deep-learning
groups in the trRosetta lineage; explicit DCA had been superseded several CASPs
earlier. The real numbers: on free-modelling targets AlphaFold2 scored GDT_TS
87–93, median 88.5, where the next-best group scored 43–76. The gap is enormous
and it is a gap over *other neural methods*, which makes it more impressive, not
less.

## Connection to ESM-2 and ESMFold

A natural question: does ESMFold also have an outer-product-mean step?

**Not in this form — but closer than you would expect.** ESMFold has no MSA, so
there is no mean over sequences to take. What its 48-block folding trunk does
have is a **Seq2Pair** operation that plays the outer product mean's structural
role for a single sequence, plus a **Pair2Seq** return path. The shape of the
circuit survives; only the $S$ axis is gone.

And the pair representation is not seeded from the per-residue embeddings alone.
ESMFold initialises it from **ESM-2's attention maps** as well — which, per
module 11, are the very thing Rao et al. showed already encode contacts. The
architecture is not ignoring co-evolution; it is reading it out of a place where
the language model already put it.

Module 18 is the full comparison.

## Recap

- The **outer product mean (OPM)** is AlphaFold2's mechanism for
  injecting MSA co-evolution into the pair representation.
- Two MSA projections produce $\mathbf{a}, \mathbf{b}$ vectors.
- The outer product $\mathbf{a}_{k,i} \otimes \mathbf{b}_{k,j}$ is a
  $c' \times c'$ matrix encoding the joint identity at columns $(i,
  j)$ in sequence $k$.
- **Averaging over sequences** preserves consistent co-variation
  patterns and washes out random ones.
- A **linear projection** flattens the averaged outer products into a
  pair-representation update of shape $(L, L, c_z)$.
- This is a learned, end-to-end-trained generalisation of DCA / mutual
  information that powers the bulk of AlphaFold2's structural
  inference.

In the next module we examine ESMFold's alternative — drop the MSA,
drop the OPM, lean entirely on the implicit signal in ESM-2's
weights.
