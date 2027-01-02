Modules 5 through 8 built one chain of ideas: sequences, then pairwise alignment
under BLOSUM62, then multiple alignments, then conservation. Every step asked the
same question — *given a query and a database of relatives, which positions
correspond, and how sure are we?*

This module is the leap. If you take one thing from the whole course, take this:

> **Claim:** An encoder transformer is a continuous, learned, parameterised fuzzy
> string matching algorithm. Attention is the matching step. The model's weights
> are the compressed pattern database it matches against.

The framing is Chris Hayduk's, from his *Understanding Protein Language Models*
series, and it is the single most useful mental model for protein language models
this course knows. Once you have it, ESM-2's successes and its failures both
follow almost without further argument.

## Hard matching: edit distance

The simplest alignment algorithm. For strings $s$ (length $m$) and $t$ (length
$n$), the edit distance $D[i, j]$ — the fewest insertions, deletions and
substitutions turning $s_{1..i}$ into $t_{1..j}$ — satisfies

$$
D[i, j] = \min \begin{cases}
D[i-1, j] + 1 & \text{(delete } s_i\text{)} \\
D[i, j-1] + 1 & \text{(insert } t_j\text{)} \\
D[i-1, j-1] + \mathbb{1}[s_i \ne t_j] & \text{(match or substitute)}
\end{cases}
$$

with $D[0, j] = j$ and $D[i, 0] = i$. $O(mn)$ time, and standard backtracking
recovers the alignment.

The substitution cost is hard-coded: 0 for a match, 1 for anything else. Every
mismatch is equally bad.

## Soft matching: BLOSUM62

Module 6's alignment generalises the recurrence by replacing that hard-coded cost
with a real-valued **substitution score** $S(a, b)$ from a $20 \times 20$ table:

$$
\text{score}[i, j] = \max \begin{cases}
\text{score}[i-1, j-1] + S(s_i, t_j) \\
\text{score}[i-1, j] - g \\
\text{score}[i, j-1] - g
\end{cases}
$$

with a linear gap penalty $g$ and base cases $\text{score}[i, 0] = -ig$,
$\text{score}[0, j] = -jg$ for global alignment. (Affine gaps, which is what
module 6 actually uses, need Gotoh's three-matrix version — the recurrence above
is the one-matrix simplification.)

Now $S(L, I) = +2$, because two similar hydrophobics are near-interchangeable.
$S(K, D) = -1$, because those are opposite charges. $S(C, C) = +9$, because a
cysteine is doing something no other residue can.

Two things changed, and both matter:

1. **Matching is soft.** Similar residues count as partial evidence, not just
   exact matches.
2. **The scores are empirical.** BLOSUM62 was *estimated from data* — frequencies
   of aligned pairs in trusted alignments. It is a small, frozen, hand-built model
   of the protein universe's prior.

Hold on to the second one.

## Attention: the same operation, learned

### A tiny numeric example first

Take a sequence of three positions. Attention gives each position three small
vectors, computed from its embedding by learned matrices: a **query** ("what am
I looking for?"), a **key** ("what do I offer to be matched on?") and a
**value** ("what do I pass along if matched?"). Here they are simply given, with
width $d_k = 2$:

| Position $j$ | key $\mathbf{k}_j$ | value $\mathbf{v}_j$ |
|---|---|---|
| 1 | $[1, 0]$ | $[10, 0]$ |
| 2 | $[0, 1]$ | $[0, 10]$ |
| 3 | $[1, 1]$ | $[5, 5]$ |

Let position 1's query be $\mathbf{q}_1 = [2, 0]$.

1. **Score** against each key with a dot product: $2\cdot1 + 0\cdot0 = 2$,
   then $0$, then $2$.
2. **Scale** by $\sqrt{d_k} = \sqrt 2 \approx 1.414$: $[1.414,\ 0,\ 1.414]$.
3. **Softmax**: $e^{1.414} \approx 4.113$ and $e^0 = 1$, total $9.227$, so the
   weights are $[0.446,\ 0.108,\ 0.446]$ — non-negative, summing to 1.
4. **Mix the values**: $0.446\,[10,0] + 0.108\,[0,10] + 0.446\,[5,5]
   \approx [6.69,\ 3.31]$.

That output is position 1's new vector. Positions 1 and 3 "matched" the query
equally well and dominate; position 2 still contributes a little, because
softmax never gives exactly zero. Positions 2 and 3 repeat the same four steps
with their own queries.

**Axes.** Stack all queries as rows of a matrix $(L, d_k)$, keys likewise
$(L, d_k)$, values $(L, d_v)$. The scores form an $(L, L)$ matrix: **row $i$ is
the position asking, column $j$ the position being looked at**, and softmax runs
along each row. Weights $(L, L)$ times values $(L, d_v)$ gives outputs
$(L, d_v)$ — one new vector per position. In this example $L = 3$ and
$d_k = d_v = 2$.

### The general formula

Self-attention takes $L$ vectors $\mathbf{x}_1, \dots, \mathbf{x}_L \in \mathbb{R}^d$
and returns $L$ vectors:

$$\mathbf{y}_i = \sum_{j=1}^{L} \alpha_{ij}\, \mathbf{V}^\top \mathbf{x}_j$$

with weights from learned projections
$\mathbf{Q}, \mathbf{K} \in \mathbb{R}^{d \times d_k}$:

$$\alpha_{ij} = \frac{\exp\!\left(\frac{(\mathbf{Q}^\top\mathbf{x}_i)^\top (\mathbf{K}^\top\mathbf{x}_j)}{\sqrt{d_k}}\right)}{\sum_{j'} \exp\!\left(\frac{(\mathbf{Q}^\top\mathbf{x}_i)^\top (\mathbf{K}^\top\mathbf{x}_{j'})}{\sqrt{d_k}}\right)}$$

Here $\mathbf{Q}^\top\mathbf{x}_i$ is just the query $\mathbf{q}_i$ from the toy
(and $\mathbf{K}^\top\mathbf{x}_j$ the key, $\mathbf{V}^\top\mathbf{x}_j$ the
value); the theory tab writes the same thing with rows, as
$\mathbf{X}\mathbf{W}^Q$. Three steps, stripped of notation:

1. Project each position into a **query**, a **key** and a **value**.
2. Score position $i$'s query against every key:
   $s_{ij} = \mathbf{q}_i^\top \mathbf{k}_j / \sqrt{d_k}$.
3. Softmax the row into a distribution and take the weighted average of the
   values.

Here is that operation run on real BLOSUM62 numbers, so the analogy is not just
rhetorical:

![Three panels. Left, the BLOSUM62 row for isoleucine scored against nine residues as a horizontal bar chart, from plus four for isoleucine itself and plus three for valine down to minus three for lysine and aspartate. Middle, those same scores pushed through softmax at three temperatures: at temperature one half almost nine tenths of the weight sits on isoleucine, at one about two thirds, and at three under a third, with the rest spread across valine, leucine and methionine. Right, the full twenty-by-twenty BLOSUM62 matrix softmaxed row-wise and drawn as a heatmap, which is a fixed attention matrix.](/courses/protein-folding/10-attention-lookup.svg)

The right-hand panel is the punchline. Softmax BLOSUM62 row-wise and you have
literally built an attention matrix — a fixed one, shared by every context, with
hand-estimated scores. An attention head is that object, except:

| | BLOSUM62 | An attention head |
|---|---|---|
| Score function | fixed $20 \times 20$ lookup | $d_k$-dimensional dot product |
| Fitted from | a few thousand curated alignments, 1992 | UniRef, by gradient descent |
| Context-dependence | none — one table for everything | scores depend on the whole sequence |
| How many | one | dozens of layers × dozens of heads |

**Key idea:** the softmax plays the role of "pick the best alignment", but softly,
so that gradients flow through it. That is the whole trick that lets the
substitution table be *learned* rather than counted.

**Pitfall (where the analogy stops):** attention is not an aligner. It has no
gaps and no rule that matches must stay in order along both sequences; any
position can attend to any other. Self-attention compares the query sequence
with *itself*, not with stored relatives; the weights hold statistical patterns,
not retrievable sequences, so nothing is "looked up" in the database sense. And
one attention weight is not a contact or an alignment column — it is one
intermediate number among many. Use the analogy to predict behaviour, not to
read mechanisms off single heads.

## The database lives in the weights

In classical alignment the database is explicit: an MSA you search at inference
time. In a transformer it has been compressed into the parameters.

```mermaid
flowchart LR
    pretrain["Pretraining<br/>~65M unique UniRef sequences"] --> weights["Model weights<br/>Q, K, V, FFN"]
    query["New query<br/>sequence x"] --> attention["Self-attention layers<br/>match x against the weights"]
    weights --> attention
    attention --> repr["Per-residue<br/>contextual representation"]
```

Masked-language-model pretraining (module 11) is what forces the network to
absorb the statistics — conservation, co-evolution, secondary-structure
preference, motif frequency — into its parameters. At inference, every layer's
$\mathbf{Q}$, $\mathbf{K}$ and $\mathbf{V}$ act as a compressed reference the new
query is matched against.

**Notation:** ESM-2's corpus is UniRef and nothing else — roughly 43 M UniRef50
training clusters, sampled from ~138 M UniRef90 sequences, about 65 M unique
sequences seen. BFD is ProtTrans's corpus; MGnify is one of AlphaFold's MSA
databases. Papers get this wrong constantly.

What comes out is not a letter. It is a high-dimensional summary of *this
residue, in the context of every other residue in this sequence, interpreted
through every pattern the model absorbed during training.*

## Multi-head attention: several substitution matrices at once

One head learns one similarity function. Multi-head attention runs $h$ of them
in parallel over $d/h$-dimensional slices:

$$\text{MultiHead}(\mathbf{X}) = \text{Concat}(\text{head}_1, \dots, \text{head}_h) \mathbf{W}^O$$

$$\text{head}_k = \text{Attention}(\mathbf{X} \mathbf{W}_k^Q,\, \mathbf{X} \mathbf{W}_k^K,\, \mathbf{X} \mathbf{W}_k^V)$$

Probing work on protein transformers finds heads that specialise: one attends
four residues ahead, which is an α-helix detector; one attends to distant
residues with matching secondary structure, which is β-sheet pairing; one
broadcasts to `<cls>` as a whole-sequence summary; several end up encoding
something very like BLOSUM62's substitution structure.

In the analogy: **multi-head attention is many substitution matrices running in
parallel, each hunting a different kind of pattern.**

## The encoder block

Multi-head attention plus a feedforward network, with residuals and layer norm:

```mermaid
flowchart TB
    x["x_in"] --> norm1["LayerNorm"]
    norm1 --> mha["Multi-Head<br/>Self-Attention"]
    mha --> add1((+))
    x --> add1
    add1 --> norm2["LayerNorm"]
    norm2 --> ffn["Feedforward<br/>2-layer MLP, 4x expand"]
    ffn --> add2((+))
    add1 --> add2
    add2 --> y["x_out"]
```

$$\text{FFN}(\mathbf{x}) = \mathbf{W}_2 \, \sigma(\mathbf{W}_1 \mathbf{x} + \mathbf{b}_1) + \mathbf{b}_2$$

with $\mathbf{W}_1 \in \mathbb{R}^{4d \times d}$,
$\mathbf{W}_2 \in \mathbb{R}^{d \times 4d}$ and GELU in the middle. The
four-times widening is a convention from *Attention Is All You Need* that simply
never got revisited.

> **Intuition (what the FFN is for):** attention moves information *between*
> positions; the FFN transforms each position on its own. Mechanistic
> interpretability work reads FFN layers as a sparse key-value memory — the
> pattern arriving from attention selects a few memory slots and the layer reads
> their values out. Attention finds the relevant context; the FFN is where
> memorised motifs live.

Stack $N$ of these and information moves up: early layers handle local syntax and
near-neighbour similarity, late layers handle global fold and function.

## Three predictions the analogy makes

**PLMs implicitly know about MSAs.** If attention is fuzzy alignment against a
compressed database, and the database was built from tens of millions of
sequences many of which are each other's homologues, then a new query's attention
pattern should resemble its MSA statistics — without any MSA at inference. That
is precisely the observation ESMFold is built on (module 18).

**A bigger database matches better.** More parameters compress more patterns and
give sharper attention. ESM-2's 8 M → 15 B sweep (module 14) is the experiment.

**The model fails where its database is thin.** A query from a tiny,
undersampled family has less compressed signal to draw on, attention gets
fuzzier, predictions degrade.

**Pitfall:** that third prediction is often stretched into "ESMFold therefore
beats AlphaFold2 on shallow-MSA proteins". It does not. ESMFold degrades *more
gracefully* as the alignment thins, which is a genuinely interesting and much
weaker claim. What ESMFold does beat is AlphaFold2 run with no MSA at all — 0.68
against 0.37 lDDT on CASP14. The honest version of the prediction is: ESMFold
matches AlphaFold2 where the language model has low perplexity on the target, and
falls behind where perplexity is high.

## Recap

- **Edit distance** is hard alignment; every mismatch costs 1.
- **BLOSUM62 alignment** is soft alignment with real-valued, empirically
  estimated substitution scores.
- **Attention** is soft alignment with a *learned* similarity function
  $\mathbf{q}^\top\mathbf{k}/\sqrt{d_k}$ — a continuous, context-dependent
  generalisation of a substitution matrix.
- **Multi-head attention** is many such matrices at once.
- **The weights are a compressed database** of the pretraining corpus, and
  attention is the query against it.
- **The FFN** is per-position pattern memory.
- **Masked-language-model pretraining** is what forces the right things into the
  compression.

Now run it. Module 11 loads ESM-2, masks a residue, and watches the model fill
the gap.
