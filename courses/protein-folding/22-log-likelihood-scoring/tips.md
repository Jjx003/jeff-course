## Hints

1. Loading the model and tokenizer (same HuggingFace stack as module 11):

```python
from transformers.utils import logging as hf_logging
hf_logging.set_verbosity_error()

import torch
from transformers import AutoTokenizer, EsmForMaskedLM

CHECKPOINT = "facebook/esm2_t33_650M_UR50D"
tokenizer = AutoTokenizer.from_pretrained(CHECKPOINT)
model = EsmForMaskedLM.from_pretrained(CHECKPOINT)
model.eval()
device = "cuda" if torch.cuda.is_available() else "cpu"
model = model.half().to(device) if device == "cuda" else model.to(device)  # FP16 on GPU saves memory
```

2. Apply a mutation by index (1-indexed for human readability):

```python
def apply_mutation(seq: str, position_1based: int, new_aa: str) -> str:
    return seq[:position_1based - 1] + new_aa + seq[position_1based:]
```

3. Score one sequence by masking each position one at a time. The
   trick: tokenise the sequence once, then loop over positions and
   poke `tokenizer.mask_token_id` into the tensor at each step:

```python
import torch.nn.functional as F

def pll(model, tokenizer, sequence: str, device: str) -> float:
    mask_id = tokenizer.mask_token_id
    inputs = tokenizer(sequence, return_tensors="pt").to(device)
    token_ids = inputs["input_ids"]
    L = len(sequence)
    log_prob_sum = 0.0
    for i in range(L):
        masked = token_ids.clone()
        masked[0, i + 1] = mask_id  # +1 for the leading <cls>
        with torch.inference_mode():
            logits = model(input_ids=masked).logits
        log_probs = F.log_softmax(logits[0, i + 1].float(), dim=-1)
        true_token_id = token_ids[0, i + 1].item()
        log_prob_sum += float(log_probs[true_token_id].item())
    return log_prob_sum
```

Notes:

- `i + 1` in the indexing accounts for the leading `<cls>` token
  that ESM-2 prepends.
- We `.float()` the logits before `log_softmax` because FP16
  log-softmax can underflow for the smaller probabilities.
- `torch.inference_mode()` disables autograd entirely — without it
  you'd accumulate gradient state across all $L$ forward passes and
  OOM quickly. Use this instead of `torch.no_grad()` when you don't
  need a backward pass.

4. Build the full table by looping over wild-type and each mutant:

```python
mutations = [
    ("W8A", 8, "A"),
    ("W15A", 15, "A"),
    ("K17R", 17, "R"),
    ("A20V", 20, "V"),
]

variants = [("WT", WILD_TYPE)]
for name, pos, new_aa in mutations:
    variants.append((name, apply_mutation(WILD_TYPE, pos, new_aa)))

scores = {}
for name, seq in variants:
    scores[name] = pll(model, tokenizer, seq, device)
```

5. Pretty-print the results:

```python
wt_pll = scores["WT"]
print()
for name, _ in variants:
    p = scores[name]
    if name == "WT":
        print(f"  {name:6s} PLL = {p:.3f}")
    else:
        print(f"  {name:6s} PLL = {p:.3f}   delta = {p - wt_pll:+7.3f}")

print()
print("Ranking (most likely first):")
for rank, (name, _) in enumerate(sorted(variants, key=lambda v: -scores[v[0]]), start=1):
    print(f"  {rank}. {name:8s} PLL = {scores[name]:.3f}")
```

## CPU fallback

ESM-2 650M on CPU at FP32 takes roughly 1–2 s per forward pass for a
30-residue sequence. Five sequences × 30 positions is 150 passes, so budget
3–5 minutes. Replace `model.half().to(device)` with `model.to(device)` —
FP32 is both more accurate and faster on CPU, since most CPUs have no FP16
path.

If you don't want to wait, switch the `CHECKPOINT` to
`"facebook/esm2_t6_8M_UR50D"` (the smallest ESM-2, ~30 MB), which
runs in seconds on CPU. The PLL ranking will be qualitatively similar
but absolute numbers are different (smaller model, smaller context
window of learned co-evolution).

## Sanity checks

- The number of forward passes should be exactly $5 \times 30 = 150$.
- The PLL should be a sum of *log-probabilities*, so every per-position
  term is $\le 0$ and the total is negative. If you see $+1000$ or
  $-10000$, you've forgotten to take log-softmax (or are summing logits
  directly).
- On a **full-length** protein, tryptophan knockouts like `W8A` / `W15A`
  give clearly negative $\Delta\text{PLL}$ and the conservative `K17R`
  stays small — that is the textbook expectation. On this **30-residue
  fragment** the deltas are small and noisy and an individual sign can
  flip (see the caveat in problem.md); don't treat the exact ranking as
  guaranteed. The point of the exercise is the PLL mechanics, not a
  specific number.

## Going deeper

- **Meier et al, 2021** — *Language models enable zero-shot prediction of the effects of mutations on protein function* — NeurIPS 2021 — [https://proceedings.neurips.cc/paper/2021/hash/f51338d736f95dd42427296047067694-Abstract.html](https://proceedings.neurips.cc/paper/2021/hash/f51338d736f95dd42427296047067694-Abstract.html). The ESM-1v paper. Establishes PLL as a zero-shot variant-effect predictor.
- **Hopf et al, 2017** — *Mutation effects predicted from sequence co-variation* — [https://www.nature.com/articles/nbt.3769](https://www.nature.com/articles/nbt.3769). The EVmutation paper. The earlier MSA-based approach that PLL competes with.
- **Riesselman et al, 2018** — *Deep generative models of genetic variation capture the effects of mutations* — [https://www.nature.com/articles/s41592-018-0138-4](https://www.nature.com/articles/s41592-018-0138-4). DeepSequence; per-protein VAEs as a fitness proxy.
- **Wang & Cho, 2019** — *BERT has a Mouth, and It Must Speak: BERT as a Markov Random Field Language Model* — [https://aclanthology.org/W19-2304/](https://aclanthology.org/W19-2304/). The Markov-Random-Field reading of an MLM, often cited as a justification for PLL. Read it alongside Goyal et al., ICLR 2022 — [https://arxiv.org/abs/2106.02736](https://arxiv.org/abs/2106.02736) — which shows the MRF interpretation does not hold, so PLL rests on empirical performance rather than a convergence theorem. theory.md has the argument.
- **ProteinGym benchmark** — [https://www.proteingym.org/](https://www.proteingym.org/). Standardised evaluation suite for variant-effect predictors. ESM-1v, ESM-2, ESM-IF1, AlphaFold2, etc all evaluated head-to-head.

## Things to try after

1. **Compute PLL with ESM-2 8M instead.** Smaller model, faster
   inference, but lower correlation with assay data. Compare the
   ranking of the 4 variants.
2. **Restrict the softmax to the 20 canonical AAs** before
   log-softmax. Compare to the full-vocabulary version. The
   ranking should be identical; the absolute PLL values shift by a
   small constant.
3. **Try multi-mutant.** Apply both `W8A` and `W15A` to the same
   sequence and compute PLL. Compare $\Delta\text{PLL}$ to the sum
   of the individual deltas. The difference is a measure of
   epistasis (under PLL).
4. **Implement the masked-marginal shortcut.** Mask position $i$ in the
   wild-type sequence once and read $\log p(\text{mut}) - \log p(\text{wt})$
   straight off that distribution. One forward pass per variant instead of $L$.
   Compare both the runtime and the *scores* against full $\Delta$PLL — they
   will not be identical, because the other positions' conditionals do shift
   when the mutated residue is present. Measuring how much they shift is the
   most instructive part of this exercise.
5. **Random-subset masking.** Mask 10% of positions per forward
   pass, run 10 passes total. Compare to the strict per-position
   PLL. You should see most of the signal at a fraction of the
   compute.

Next module: inverse folding with ProteinMPNN — given a backbone,
sample plausible sequences that could fold into it.
