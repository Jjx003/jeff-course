Module 11 read the model's *output* — a distribution over letters. This module
reaches inside and takes the representation instead, which is what almost every
practical application of a protein language model actually uses.

## What to build

Extract **per-residue embeddings** from ESM-2 650M for the two globin fragments
from module 6, compute the **cosine similarity** between every cross-protein
residue pair, and print the top five.

**Key idea:** cosine similarity between contextual embeddings is the
continuous, learned analogue of a BLOSUM62 lookup. Instead of reading a
$20 \times 20$ table, you compare two high-dimensional vectors the model
produced *in context* — so the same letter in two different environments gets
two different vectors. Module 10 argued this is what attention does internally;
here you materialise it and look.

## Two ideas before the code

**Embedding tensors and their axes.** An *embedding* is a list of numbers (a
vector) that the model uses to represent one token. For a whole sequence the
model returns a tensor of shape `(1, L+2, 1280)`: axis 0 is the batch (one
sequence), axis 1 is the token position, axis 2 is the 1280 features of each
vector. Removing the batch axis and the two special-token rows leaves
`(L, 1280)` — one row per residue. "Mean-pooling over the residue dim" means
averaging down axis 0 of that `(L, 1280)` tensor, giving a single `(1280,)`
vector for the whole sequence.

**Cosine similarity by hand.** Cosine similarity compares the *direction* of
two vectors, ignoring their length. Take toy 3-number vectors
$\mathbf{u} = (1, 2, 2)$ and $\mathbf{v} = (2, 1, 2)$:

- dot product: $1\cdot2 + 2\cdot1 + 2\cdot2 = 8$
- lengths: $\lVert\mathbf{u}\rVert = \sqrt{1+4+4} = 3$, and
  $\lVert\mathbf{v}\rVert = 3$
- cosine: $8 / (3 \cdot 3) \approx 0.889$ — pointing in nearly the same
  direction.

The range is $-1$ to $1$: $(1, 2, 2)$ against $(2, 4, 4)$ gives exactly $1$
(same direction, twice as long), against $(-1, -2, -2)$ gives $-1$, and against
$(2, -1, 0)$ gives $0$ (perpendicular). The real exercise is the same
arithmetic with 1280 numbers per vector instead of three.

## Sequences

Same fragments as module 6:

```text
MB_fragment : MGLSDGEWQLVLNVWGKVEADIPGHGQEVL  (30 residues, human myoglobin N-term)
HBB_fragment: VHLTPEEKSAVTALWGKVNVDEVGGEALGRL (31 residues, human haemoglobin beta N-term)
```

These are evolutionary cousins. They share the conserved `WGK` motif — whose
tryptophan sits at position A12, near the end of helix A, wedged into the core
of every globin — plus chemical similarity through much of the rest of the
chain.

## The exercise

1. Load `EsmModel.from_pretrained("facebook/esm2_t33_650M_UR50D")`
   from HuggingFace `transformers` (no LM head — we only want hidden
   states) and run a forward pass on each sequence *separately*:

   ```python
   from transformers import AutoTokenizer, EsmModel

   tokenizer = AutoTokenizer.from_pretrained("facebook/esm2_t33_650M_UR50D")
   model = EsmModel.from_pretrained("facebook/esm2_t33_650M_UR50D")
   model.eval()

   inputs = tokenizer(seq, return_tensors="pt").to(device)
   with torch.inference_mode():
       out = model(**inputs)
   reps = out.last_hidden_state   # shape (1, L+2, 1280)
   ```

   The `+2` in `L+2` is the `<cls>` token prepended at index 0 and the
   `<eos>` token appended at index `L+1`.

2. Strip the `<cls>` and `<eos>` rows so you get a `(L, 1280)` tensor
   of per-residue embeddings for each sequence.

3. L2-normalise each embedding. Then the cosine similarity is just a
   dot product:

   $$\text{cos}(\mathbf{u}, \mathbf{v}) = \frac{\mathbf{u}^\top \mathbf{v}}{\lVert \mathbf{u} \rVert \, \lVert \mathbf{v} \rVert}$$

4. Compute the cross-similarity matrix $S \in \mathbb{R}^{30 \times 31}$
   where $S_{ij}$ is the cosine similarity between residue $i$ of MB
   and residue $j$ of HBB.

5. Also compute a **single sequence-level cosine similarity** by
   mean-pooling each `(L, 1280)` tensor over the residue dim — averaging
   only over real residues, *not* including `<cls>` / `<eos>` — and then
   calling `torch.nn.functional.cosine_similarity` on the two pooled
   vectors.

6. Print:
   - The shape of each embedding tensor.
   - The shape of the cross-similarity matrix.
   - The mean / max / min cross-similarity (scalars — the mean should
     be modestly positive because both are globin fragments).
   - The sequence-level cosine similarity (a single scalar).
   - The **top 5 most-similar cross-protein residue pairs**, formatted
     as `MB[<i>]=<aa> HBB[<j>]=<aa> sim=<value>` (1-based positions).

## Expected output (illustrative)

The probabilities are model- and version-specific so the grader leaves
the verdict pending. A correct run looks roughly like:

```text
Loading facebook/esm2_t33_650M_UR50D ...
Model loaded. Parameters: 652,357,590
Running on: cuda

MB_fragment  (length 30)
HBB_fragment (length 31)

Embedding tensors:
  MB:  shape (30, 1280)
  HBB: shape (31, 1280)

Cross-similarity matrix:
  Shape: (30, 31)
  Mean similarity: 0.6213
  Max similarity:  0.9412
  Min similarity:  0.3147

Sequence-level cosine similarity (mean-pooled): 0.8472

Top-5 most-similar cross-protein residue pairs:
  MB[15]=W   HBB[15]=W   sim=0.9412
  MB[16]=G   HBB[16]=G   sim=0.9201
  MB[17]=K   HBB[17]=K   sim=0.8987
  MB[10]=L   HBB[14]=L   sim=0.8432
  MB[18]=V   HBB[18]=V   sim=0.8210
```

**Pitfall:** these numbers are illustrative — written to show the format, not
recorded from a run. Only your own output is observed evidence, and even that is
one pair of fragments, not a general measurement of how well embeddings track
alignment.

The numbers themselves vary, but the **conserved `WGK` motif**
typically dominates the top of the list. That's the model recognising,
without ever being told, the same motif you'd identify by hand from a
globin MSA.

## What you should learn

- **Embeddings are the contextualised representation of a residue.**
  They depend on the surrounding sequence, unlike the raw token
  embedding from module 9. A `W` in a globin has a different
  embedding from a `W` in an antibody.
- **Cosine similarity over embeddings ≈ "how alignable are these two
  positions?".** It's the continuous, contextual cousin of the BLOSUM62
  score from module 6.
- **Conserved motifs pop out automatically.** The `WGK` motif wasn't
  highlighted in the input; in a typical run it emerges at the top of
  the similarity ranking. High cosine similarity means "represented
  similarly by the model", not proof of identical chemistry or 3D contact.
- **Layer choice matters, and there is no rule.** The final layer (33, in ESM-2
  650M) is a reasonable default; late-but-not-final layers (30–32 of 33) often
  give cleaner similarity and contact signal. Which one is best is an empirical
  question per task, and worth a sweep whenever it matters. This exercise uses
  the final layer.

## Memory and runtime

Two forward passes on 30-residue inputs take a few seconds on GPU,
maybe 30-60 seconds on CPU. Memory is dominated by the 2.6 GB model
weights; the embedding tensors themselves are tiny.
