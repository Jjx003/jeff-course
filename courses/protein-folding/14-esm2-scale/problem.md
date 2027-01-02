Suppose one model gives the right answer with probability 0.6 and another gives that same answer with probability 0.9. The second is **more confident**. Both are correct on this one question. Which is **more accurate** across many questions? You don’t know yet. That distinction is the point of this comparison.

**Before you run:** model weights are large downloads. The current starter skips the largest checkpoint (15B). A saved draft can still contain an older version that attempts a roughly 60 GB download. Check the last TODO before running old code. You can follow the example output below without downloading any models.

## What to build

Compare five practical ESM-2 sizes — **8M, 35M, 150M, 650M, 3B** —
on the masked-prediction task from module 11. The **15B** model is skipped by
default — the starter prints a skip message instead of downloading it — and a
guarded attempt is an optional extra. Print:

1. A reference table of all six ESM-2 sizes with their parameter
   counts and estimated VRAM footprints.
2. The actual loaded parameter counts for each checkpoint that fits.
3. The forward-pass time (best of 3 runs) on the same input sequence.
4. The top-1 predicted residue and its probability for a single
   masked position — at each size.

**Single example vs benchmark.** Everything you measure here is *one* masked
position in *one* sequence — a single example. A benchmark is a large, fixed
collection of examples (thousands of positions or proteins) scored the same way
and averaged, so one lucky or unlucky position cannot dominate. A single example
is good for seeing *how* a model behaves; only a benchmark can tell you *how
often* it is right.

With that caveat, you will probably see two trends on this position:

- **Confidence tends to rise with scale.** The smallest model usually gives a
  flat, noisy distribution; the 650M model is sharply concentrated on the
  original residue; 3B sharper still. One position cannot show that this holds
  everywhere, or that it is strictly monotonic.
- **Time grows roughly with parameters.** The bigger models are
  slower — but for a 30-residue sequence the absolute time is still
  small on any modern GPU.

## ESM-2 size table

These are the six canonical sizes in the ESM-2 family. The HuggingFace
identifier prefix `facebook/esm2_t<N>_<size>_UR50D` encodes:

- `t<N>` — number of **transformer layers** (6, 12, 30, 33, 36, 48).
  Note: it is **not** the hidden dim. The hidden dim grows with
  parameter count but is a separate axis (320 → 5120).
- `<size>` — rough parameter count (8M → 15B).
- `UR50D` — the pretraining set: UniRef50 clusters, with sequences resampled
  each epoch from within the corresponding UniRef90 clusters. The `D` is for
  that **dense sampling** scheme, not for "deduplicated" — a common misreading.

| HuggingFace id | Layers | Params | Embed dim | VRAM (FP16, weights only) |
|---|---|---|---|---|
| `facebook/esm2_t6_8M_UR50D` | 6 | 8 M | 320 | ~16 MB |
| `facebook/esm2_t12_35M_UR50D` | 12 | 35 M | 480 | ~70 MB |
| `facebook/esm2_t30_150M_UR50D` | 30 | 150 M | 640 | ~300 MB |
| `facebook/esm2_t33_650M_UR50D` | 33 | 650 M | 1280 | ~1.3 GB |
| `facebook/esm2_t36_3B_UR50D` | 36 | 3 B | 2560 | ~6 GB |
| `facebook/esm2_t48_15B_UR50D` | 48 | 15 B | 5120 | ~30 GB |

![Three panels. Left, layers and embedding dimension for the six ESM-2 sizes as paired bars, showing depth growing slowly while width grows fast. Middle, weight memory in gigabytes on a log scale for fp32, bf16 and int8 across the six sizes, with a dashed line at the 24 GB capacity of a desktop card. Right, the share of a forward pass spent on attention against sequence length for four model sizes, with a marker at the median protein length of 350 residues.](/courses/protein-folding/13-esm2-family.svg)

Two things in that figure are worth more than the table. **Depth barely grows
while width explodes** — 6 layers to 48, but 320 dimensions to 5120 — so
parameter count goes roughly as width squared. And at the lengths real proteins
actually are, **attention is a minority of the FLOPs**: a protein language model
is a width problem, not a long-context problem, which is why almost none of the
long-context machinery from LLM work transfers here.

Add activations and matmul scratch on top of the weights-only column — typical
inference footprint is 1.5–2× it.

The 15B model is **out of reach for typical desktop GPUs**. A simple
"weights in FP16" calculation:

$$15 \times 10^9\ \text{params} \times 2\ \text{bytes/param} = 30\ \text{GB}$$

That's just the weights — activations during the forward pass need
another few GB on top. An 80 GB A100 / H100 can run it; almost nothing
else can. The 3B model in FP16 fits comfortably in 16 GB and is the
useful upper bound for most consumer cards (24 GB RTX 4090, 24 GB
RTX 3090, 16 GB workstation cards with some pruning).

## The exercise

1. Print the size table from problem.md.
2. For each of `8M`, `35M`, `150M`, `650M`, `3B`:
   - Load the corresponding `facebook/esm2_*` checkpoint via
     `EsmForMaskedLM.from_pretrained(...)`.
   - Time three forward passes through the same masked input
     sequence. Use the best (minimum) time — first runs include CUDA
     warm-up overhead.
   - Extract the top-1 predicted amino acid and its probability for
     the masked position.
   - Wrap the load + forward in `try/except` so an OOM on one size
     doesn't abort the whole sweep.
3. Print a comparison table at the end for everything that fit.
4. Handle the 15B model. By default the starter only prints the skip message
   shown in the expected output, so nothing large is downloaded. *Optional:*
   replace that with a real guard (below), then attempt a single 1-token
   forward pass only if the guard passes.

> **Warning:** a bare `try/except` around `from_pretrained` is not a guard. It
> downloads **~60 GB across seven shards** *before* it can possibly raise an
> out-of-memory error, because the weights are fetched first; on CPU it may
> never raise `OutOfMemoryError` at all and will simply swap for hours. The
> reference solution therefore requires an explicit opt-in
> (`ESM_TRY_15B=1`) and checks free disk and free VRAM
> (`torch.cuda.mem_get_info()`) before touching the network. Skipping loudly,
> with the reason, teaches the same lesson for free.

## Sequence

Same as module 11:

```text
MGLSDGEWQLVLNVWGKVEADIPGHGQEVL
```

with `<mask>` inserted at position 15 (the conserved `W` of the `WGK` motif).

## Expected output (illustrative)

```text
ESM-2 model size reference
  Name                               Params   Embed dim   VRAM (FP16, weights only)
  facebook/esm2_t6_8M_UR50D             8 M   320         ~16 MB
  facebook/esm2_t12_35M_UR50D          35 M   480         ~70 MB
  facebook/esm2_t30_150M_UR50D        150 M   640         ~300 MB
  facebook/esm2_t33_650M_UR50D        650 M   1280        ~1.3 GB
  facebook/esm2_t36_3B_UR50D            3 B   2560        ~6 GB
  facebook/esm2_t48_15B_UR50D          15 B   5120        ~30 GB

Loading facebook/esm2_t6_8M_UR50D ...
  Parameters: 7,840,842
  Forward time (best of 3): 0.0123 s
  Masked position 15 top-1: K  p=0.1547

Loading facebook/esm2_t12_35M_UR50D ...
  Parameters: 33,994,018
  Forward time (best of 3): 0.0184 s
  Masked position 15 top-1: L  p=0.2731

Loading facebook/esm2_t30_150M_UR50D ...
  Parameters: 148,797,274
  Forward time (best of 3): 0.0312 s
  Masked position 15 top-1: W  p=0.5104

Loading facebook/esm2_t33_650M_UR50D ...
  Parameters: 652,357,590
  Forward time (best of 3): 0.0521 s
  Masked position 15 top-1: W  p=0.7421

Loading facebook/esm2_t36_3B_UR50D ...
  Parameters: 2,841,920,257
  Forward time (best of 3): 0.1184 s
  Masked position 15 top-1: W  p=0.8612

Comparison
  Size     Top-1   p(top-1)   Forward (s)
  8M       K       0.1547     0.0123
  35M      L       0.2731     0.0184
  150M     W       0.5104     0.0312
  650M     W       0.7421     0.0521
  3B       W       0.8612     0.1184

Skipping facebook/esm2_t48_15B_UR50D (set ESM_TRY_15B=1 to attempt it).
  It needs a ~60 GB download and ~30 GB of VRAM in FP16.
```

(Numbers vary; this is what a successful run looks like, not what the
grader checks.)

**Pitfall:** the numbers above are *illustrative* — written to show the output
format, not recorded from a benchmark run. Read them as a picture of the shape
of the result, and trust only what your own run prints. Even your own run is one
observed example on one machine and one software version, not evidence about
protein positions in general.

### Where this story goes next

The "scale wins monotonically" picture above was the consensus in
2022-2023. By late 2025 the field had measured a different pattern on
downstream transfer tasks: sequence-only PLM performance on fitness
benchmarks plateaus around 1 B parameters and *declines* past ~5 B.
EvolutionaryScale's **ESM Cambrian (ESMC)** release in December 2024
made the headline crisp: **ESMC 300 M matches ESM-2 650 M** at roughly
half the parameter count. The monotonic improvement you see in this
exercise is real for masked-token prediction; for transfer it tops out
sooner than the 8 M → 3 B curve suggests. Module 28 unpacks the
scaling-wall story and the modern alternatives.

## What you should learn

- **Scale improves the pretraining objective monotonically** — masked-token
  prediction, contact precision and structure emergence all rise smoothly from
  8 M to 15 B. **Downstream transfer and zero-shot fitness do not.** On
  ProteinGym, ESM-2 650 M (Spearman 0.414) is at or above 3 B (0.406). Hold both
  facts: the curve you are about to measure is real, and it is not the curve
  that matters for most applications. Module 28 is the whole argument.
- **VRAM dominates the practical model choice.** Most users never run
  15B. 650M is the sweet spot for desktop GPUs; 3B for serious
  workstations; 15B for institutional clusters.
- **Forward-pass time scales sub-linearly with parameters** for short
  sequences, because compute is bottlenecked by the matmul kernels'
  setup cost, not by parameter count. For long sequences (where
  $O(L^2)$ attention dominates), the scaling is closer to linear.
- **Smaller models are useful too.** For triage / filtering tasks
  where you process millions of sequences, the 8M model is fast
  enough to run on CPU at meaningful throughput.
