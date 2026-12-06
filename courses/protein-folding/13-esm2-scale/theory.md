## Why does scale help?

The empirical observation, and it needs stating carefully: **masked-token
prediction, contact precision and the structure sweep improve monotonically**
from 8 M to 15 B parameters. Downstream transfer and zero-shot fitness
prediction do not, and this module's own final section and all of module 23 are
about that gap.

The compressed-database analogy from module 10 explains the part that does hold.
More parameters store more compressed patterns. Each transformer layer has one
multi-head attention block — about $4d^2$ parameters across all heads — plus one
FFN at roughly $8d^2$, so parameters go up as depth times width squared. The
largest models can in principle hold extremely fine-grained patterns: specific
motifs, family-specific co-evolutionary signals, even structure particular to a
single Pfam clan.

**Pitfall:** you will see the scaling stated as a power law with a fitted
exponent. Lin et al. fit no such exponent, and the arithmetic does not support
the version that circulates. The real numbers, stated plainly in the paper: the
8 M model reaches perplexity **10.45**, the 15 B model **6.37**. In per-token
cross-entropy that is $\ln 10.45 = 2.35$ falling to $\ln 6.37 = 1.85$ — about a
**21 % reduction** across roughly eleven doublings. Real, steady, and nothing
like a halving.

## VRAM requirements, in detail

For inference (forward pass only):

- **Weights**: $\text{params} \times \text{bytes/param}$. FP32 = 4 B,
  FP16 = 2 B, INT8 = 1 B (with quantisation).
- **Activations**: linear in sequence length, sub-linear in model size
  for the linear layers but $O(L^2)$ for attention.
- **Optimiser states**: only relevant for training. Adam needs ~3x the
  weight memory.

For ESM-2 650M FP16 on a 30-residue sequence:

$$\text{VRAM} \approx \underbrace{650\text{M} \times 2\,\text{B}}_{\text{weights, 1.3 GB}} + \underbrace{30 \times 1280 \times 33 \times 2}_{\text{activations, 2.5 MB}} + \underbrace{\text{matmul scratch}}_{\sim 200 \text{MB}} \approx 1.5\text{ GB}$$

For the same model on a 1024-residue sequence:

$$\text{VRAM} \approx \underbrace{1.3\text{ GB}}_{\text{weights}} + \underbrace{1024 \times 1280 \times 33 \times 2}_{\text{activations, } \sim 85\text{ MB}} + \underbrace{1024^2 \times 20\text{ heads} \times 33\text{ layers} \times 2}_{\text{attention, } \sim 1.4\text{ GB}} + \dots \approx 3.5\text{ GB}$$

The $O(L^2)$ attention term is the long-sequence killer.

**Pitfall:** that 1.4 GB assumes all 33 layers' attention maps are held at once,
which only happens if you ask for them (`output_attentions=True`). At plain
inference they are transient — roughly 42 MB per layer, freed as you go — so the
realistic peak is well under the figure above. Request the maps and you pay it.

## Quantisation for inference

When the FP16 model will not fit, INT8 halves the weight memory again for a
small accuracy cost. ESM-2 quantises reasonably well.

**Pitfall:** `torch.ao.quantization.quantize_dynamic` is a **CPU-only** path —
it dispatches to the fbgemm and qnnpack backends — so it cannot reduce GPU
memory at all. For INT8 on a GPU, use `bitsandbytes`:

```python
model = EsmForMaskedLM.from_pretrained(name, load_in_8bit=True, device_map="auto")
```

For training you do not quantise. For read-only inference at scale, INT8 weights
with FP16 activations is a solid trade.

## Compute vs memory trade-offs

Two practical knobs you'll reach for:

### `model.half()` vs `model.float()`

`.half()` converts to FP16 (2x less memory, slight precision loss).
`.float()` is the default FP32. For ESM-2 inference, `.half()` is
essentially lossless and is the recommended default on any GPU that
supports FP16 (which is almost all modern NVIDIA cards). Cast logits
back to `.float()` before softmax to avoid underflow on the
small-probability tail.

### Attention chunking for long sequences

`fair-esm` exposes `set_chunk_size()` — but on **ESMFold**, where it chunks the
folding trunk's axial attention, not on the ESM-2 language model. There is no
equivalent for the LM.

**Pitfall:** HuggingFace's ESM implementation declares neither
`_supports_flash_attn_2` nor `_supports_sdpa` as of v4.49, so passing
`attn_implementation="flash_attention_2"` raises a `ValueError` on the versions
this course pins. Your actual options for a long sequence are gradient
checkpointing (`model.gradient_checkpointing_enable()`, training only), chunking
the input yourself, or dropping to `fair-esm`.

## Quality scaling with model size

What the ESM-2 paper actually states in its main text is narrower than the
sweeping table this section used to carry, and it is worth being exact:

| Quantity | 8 M | 15 B | Source |
|---|---|---|---|
| Masked-LM perplexity, held-out UniRef50 | **10.45** | **6.37** | Lin et al., main text |
| Long-range contact precision | rises steadily across the sweep | — | Fig. 1B–D, plotted, not tabulated |
| Structure accuracy from a structure head per LM size | rises steadily across the sweep | — | Fig. 1E, TM-score, not tabulated |

Intermediate perplexities, and the contact and structure curves, are in the
figures and the supplementary rather than the running text. If you need the
numbers, read them off there; do not copy a table from a course.

**Pitfall (a number to distrust):** an earlier version of this module carried a
row labelled "ESMFold pTM (avg, CASP14)" running 0.42 → 0.82 across the sizes.
It is not in the paper, and it cannot be right: ESMFold is built on **one**
language model, the 3 B, and its real CASP14 figure is **TM-score 0.68** (CAMEO
0.83) against AlphaFold2's 0.85 (CAMEO 0.88). A row ending at 0.82 would put
ESMFold level with AlphaFold2, which is the opposite of the paper's finding.
Fabricated tables of this shape are unusually common in secondary material on
this subject; check the primary source for anything you plan to rely on.

For this module's own masked-prediction task the trend is real and you will see
it: the 8 M model rarely gets the conserved tryptophan as top-1 with any
confidence, while the 650 M model routinely exceeds 70 %. The gap widens at
harder positions where the co-evolutionary signal is subtler.

## The "compressed database" view at scale

If a 8M model has, in some loose sense, "a few thousand patterns"
compressed into its weights, then a 15B model has "tens of millions
of patterns". The implications:

- **Rare protein families** that the 8M model has effectively never
  seen are well-represented in the 15B model.
- **Subtle co-evolutionary signals** — e.g. "in cytochrome P450 family
  2, the co-conservation between residues 237 and 412 is unusually
  strong" — survive the compression at large scale, are washed out at
  small scale.
- **Generalisation to novel sequences** improves: a 15B model has seen
  enough variation to interpolate between known families.

This last point is the empirical bedrock of ESM3's "design a novel
fluorescent protein" demo (module 14): scale + multimodal training
together push the model into a regime where it can produce sequences
that are neither memorised nor extrapolations along a single axis,
but truly novel combinations of known patterns.

## When smaller wins

Bigger isn't always the right call:

- **Throughput-bound workloads.** Filtering a billion sequences with
  the 15B model would take longer than the heat death of the
  universe; the 8M is happy on CPU.
- **Latency-bound workloads.** Real-time per-request inference
  (e.g. an active-learning loop or a UI feedback loop) wants the
  fastest model that still works.
- **Fine-tuning.** Training the 15B model from scratch is impossible
  for individuals; even fine-tuning needs serious infrastructure. The
  650M is the largest model most people fine-tune.

For *zero-shot* property predictions on a small number of sequences,
go big. For *high-throughput screening*, go small.

## How the 15B fits on what hardware

Concrete data points:

- **NVIDIA A100 (80 GB)**: fits 15B in FP16 with room to spare.
- **NVIDIA RTX 4090 (24 GB)**: fits 3B in FP16; not 15B.
- **NVIDIA RTX 3090 (24 GB)**: same.
- **NVIDIA A6000 (48 GB)**: fits 15B in INT8 quantisation, or 3B
  comfortably in FP16.
- **CPU-only laptop**: 8 M through 650 M all run fine — seconds to about a
  minute for a short sequence, which is exactly what modules 11 and 12 do. 3 B
  needs around 11 GB of RAM in FP32 and is slow but possible. 15 B is not
  practical.

If you have access to multiple GPUs, ESM-2's checkpoints can be
sharded across devices; `accelerate` and `DeepSpeed` are the standard
tools. The exercise here doesn't go there because most learners are
running single-GPU.
