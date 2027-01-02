This is the first time the course runs a real protein language model. Six
hundred and fifty million parameters, trained on tens of millions of sequences,
and the entire interface is: delete one letter, ask what goes there.

## What to build

Load **ESM-2 650M** (the 33-layer version of Meta's protein language model) from
the HuggingFace Hub, mask one residue in a short sequence, run a forward pass,
and print the top-5 predictions for the masked position with probabilities.

This is the simplest possible demonstration that a pretrained PLM has
absorbed something biologically meaningful into its weights. If the
training-time MLM objective worked, the model should refill a masked
residue with a chemically reasonable letter — often the same letter
that was originally there, since the model has implicitly learned
sequence statistics over hundreds of millions of UniRef proteins.

## Three ideas before the code

**Inference vs training.** *Training* is the expensive, one-time phase where
the model's weights are adjusted to get better at filling in masked letters.
*Inference* is what you do here: the weights are frozen, you feed in a sequence,
and you read out the answer. Nothing you run in this module changes the model.

**Logits vs probabilities.** For the masked slot the model outputs one raw score
per token in its vocabulary, called a *logit*. Logits can be any real number and
do not add up to anything. *Softmax* turns them into probabilities: exponentiate
each score, then divide by the total. A toy example with three letters:

| Letter | Logit | $e^{\text{logit}}$ | Probability |
|---|---|---|---|
| A | 2.0 | 7.39 | 7.39 / 11.11 = 0.665 |
| B | 1.0 | 2.72 | 2.72 / 11.11 = 0.245 |
| C | 0.0 | 1.00 | 1.00 / 11.11 = 0.090 |

The ranking never changes — the largest logit always gets the largest
probability — but only the probabilities are between 0 and 1 and sum to 1.
Adding the same number to every logit leaves the probabilities unchanged, which
is why a logit on its own means little.

**Tensor axes.** A tensor is a multi-dimensional array, and each dimension (an
*axis*) has a meaning. The model's output `out.logits` has shape
`(1, L+2, V)`: axis 0 is the batch (one sequence), axis 1 is the token position
(the residues plus two special tokens), and axis 2 is the vocabulary (one logit
per possible token). Indexing `out.logits[0, i]` picks sequence 0, position
`i`, and leaves a vector of `V` logits.

## Hardware

- **Recommended:** an NVIDIA GPU with $\ge 6\ \text{GB}$ VRAM. The
  650M-parameter model weights are ~2.6 GB in FP32 and ~1.3 GB in
  FP16. Inference for a 30-residue sequence is essentially instant on
  any modern card.
- **Acceptable:** CPU. The forward pass takes ~10–30 seconds on a
  typical laptop. The script picks `cpu` automatically if no CUDA
  device is available.

The platform doesn't grade exact probabilities (they're
hardware/version sensitive), so this module returns a `pending`
verdict. Run it locally and inspect the output yourself.

## The exercise

1. Load the tokenizer and model from
   `facebook/esm2_t33_650M_UR50D` using HuggingFace `transformers`.
2. Use the **MB fragment** from module 6:

   ```text
   MGLSDGEWQLVLNVWGKVEADIPGHGQEVL
   ```

3. Mask **position 15** (1-based; the `W` of the conserved `WGK`
   motif, which spans positions 15–17). Replace it with the model's
   `<mask>` token before the forward pass.
4. Run the model under `torch.inference_mode()` and grab the logits at
   the masked position.
5. Convert the logits to probabilities with `softmax`, restrict to
   the 20 standard amino acids, take the top-5, and print:
   - The original residue at the position.
   - The model's top-5 predicted amino acids and their probabilities.
   - Whether the model's top-1 prediction matches the original residue.

## Tokenization details

The HuggingFace `EsmTokenizer` for ESM-2 produces:

```python
from transformers import AutoTokenizer
tokenizer = AutoTokenizer.from_pretrained("facebook/esm2_t33_650M_UR50D")
out = tokenizer("MGLSDGEW", return_tensors="pt")
# out["input_ids"] has shape (1, L+2): [<cls>, x_1, ..., x_L, <eos>]
# out["attention_mask"] has shape (1, L+2)
```

`tokenizer.mask_token_id` is the integer ID for `<mask>` (32 for
ESM-2). To insert the mask, the cleanest approach is to tokenize the
unmasked sequence and overwrite the target token in-place:

```python
inputs = tokenizer(SEQUENCE, return_tensors="pt")
mask_token_idx = MASK_POS_1BASED   # 1-based residue idx == token idx after <cls>
inputs["input_ids"][0, mask_token_idx] = tokenizer.mask_token_id
```

The `+1` for `<cls>` and the `+0` for the mask cancel out — a
1-based residue position equals the 0-based token index it lives at.

## Expected output (illustrative)

The exact probabilities depend on PyTorch / `transformers` versions
and on whether the model runs in FP32 vs FP16 — so the platform
doesn't grade them. A correct run prints something like:

```text
Loading facebook/esm2_t33_650M_UR50D ...
Model loaded. Parameters: 652,357,590
Running on: cuda

Sequence (length 30):
MGLSDGEWQLVLNVWGKVEADIPGHGQEVL

Masking position 15 (1-based, original residue 'W'):
MGLSDGEWQLVLNV<mask>GKVEADIPGHGQEVL

Top-5 predicted amino acids for the masked position:
  W    p=0.7421
  Y    p=0.0834
  F    p=0.0612
  H    p=0.0298
  L    p=0.0151

Top-1 matches original ('W'): True
```

**Pitfall:** the numbers above are illustrative — written to show the format,
not recorded from a run. The interpretation below describes the pattern a
correct run typically shows; check it against what your own run actually prints.
And even a real run is one masked position, not a measurement of how well the
model does on proteins in general.

**Key idea:** look at the runners-up, not the winner. `Y`, `F` and `H` are all
aromatic; `L` is hydrophobic. The model has not just memorised "the answer is
W" — it has produced a *chemically graded* distribution over alternatives, which
is exactly the learned substitution matrix module 10 predicted. Nothing told it
that tryptophan resembles tyrosine. It read that off the roughly 65 million
unique UniRef sequences module 10 describes — 43 M UniRef50 clusters, sampled
each epoch from their UniRef90 members.

The confidence is the other half of the story. Module 7 showed you that this
position is invariant across the globin family; the model, which has never seen
an alignment, typically arrives at the same conclusion and assigns it a high
probability (74 % in the illustrative run above).

## What you should learn

- **Loading a 650M-parameter model is two lines** with HuggingFace
  `transformers`. `AutoTokenizer` and `EsmForMaskedLM` hide all the
  complexity.
- **MLM inference is "compute logits, softmax, top-k".** The
  innovation is in the *training* (learning the weights), not the
  *inference* (using frozen weights to answer one query).
- **The model's predictions are biologically sensible.** The fact
  that it suggests `W → W/Y/F/H` for a conserved aromatic position
  is concrete, if single-example, support for the compressed-database
  story from module 10.
- **You can do this entirely offline once the weights are downloaded.**
  No internet calls during inference. ESM-2 650M is a static
  computation.

The next module turns this around: instead of reading prediction
probabilities, we'll extract the per-residue *embeddings* and use
them as a similarity measure (module 12).
