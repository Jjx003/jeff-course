# A Method for Finding Invisible Bugs

## Why these bugs are hard

> **Key idea:** Every bug in this module shares one property: *it does not crash.* Deep learning code has an unusually large surface of failures that produce plausible tensors of the right shape carrying the wrong numbers, and the loss curve looks fine for all of them.
>
> Worse, some can make the loss look *better*. A leaky causal mask lets the model learn to read the answer. An unshifted loss turns next-token prediction into copy-the-input, which is trivially learnable. If your only instrument is the loss curve, these can look like success.

## One bug, reasoned through

Suppose the loss is near zero but the model, prompted with `7`, generates `7 7 7 7`.

1. **Observe.** Training looks solved; generation copies its input.
2. **Hypothesize.** The labels may equal the inputs. A mask leak is the rival explanation.
3. **Predict.** If the labels are unshifted, logits that perfectly predict the *current* token will score a loss near 0. If only the mask is wrong, that test will give a large loss.
4. **Test the loss alone.** For `ids = [7, 2, 9]`, build logits that favor 7, 2, 9 at positions 0, 1, 2. Loss near 0 supports the label hypothesis.
5. **Fix one thing and rerun the same test.** The correct pairs are 7→2 and 2→9, so the loss should now be large.

Step 3 does the work: choose a test on which your two explanations disagree.

## The ladder

The method is bisection over the *system*, not over the input.

```mermaid
flowchart TD
  A["Pure functions<br/>mask, reshape, rope"] --> B["Single kernels<br/>attention vs a fused reference"]
  B --> C["Modules<br/>attention block vs a reference"]
  C --> D["Model invariants<br/>RMS at the head, loss = ln V"]
  D --> E["Behavioral<br/>causality, the label shift"]
  E --> F["End to end<br/>can it memorize?"]
  F --> G["Only now: quality"]
```

Each level can only be trusted once every level above it passes. That is why the probes are ordered, and why "fix the first failure and rerun" is the instruction rather than "read all the failures".

## The invariants worth knowing by heart

These are what let you write probes for a component you did not implement.

| Invariant | What it catches |
|---|---|
| `causal_mask(n).sum(1) == [1, 2, ..., n]` | `triu`/`tril` swap, off-by-one on the diagonal |
| `merge_heads(split_heads(x)) == x` | split and merge that do not undo each other |
| head `h` equals `x[..., h*dh:(h+1)*dh]` | right shape, wrong axis |
| attention with an open mask equals non-causal SDPA | a missing or wrong softmax scale |
| RoPE preserves vector norms | a sign error that makes the map no longer a rotation (a reflection or a reversed rotation still passes) |
| hidden RMS entering the head is ≈ 1 | a missing final norm (the learned norm weight starts at 1, so check at init) |
| loss at init ≈ `ln V` | logits too large, or labels equal to inputs; not mask leaks |
| perturbing token `t` leaves outputs `< t` fixed | any causality leak |
| oracle logits for the *next* token give loss ≈ 0 | the label shift, in isolation from the model |

**Aside:** That last one is worth dwelling on. You can test the loss function **without a model at all**, by feeding it hand-built logits that perfectly predict the next token and checking the loss is zero, then logits that perfectly predict the *current* token and checking the loss is large. This isolates the objective from every other possible bug, and it is exactly the kind of probe that impresses in an interview.

## The bug taxonomy

**Masking.** `triu` for `tril`, `diagonal=1` for `diagonal=0`, masking after the softmax, a finite sentinel instead of `-inf`, or forgetting the mask entirely when a KV cache is present. Signature: causality fails. Training loss may be suspiciously low, but need not be.

**Reshape.** `view(B, H, S, dh)` where you needed `view(B, S, H, dh).transpose(1, 2)`. The shape is identical, so nothing complains, but heads are now slices of the *sequence*. Signature: the round trip fails, and so does causality, because merging mixes tokens.

**Missing scalars.** No `1/sqrt(head_dim)`; a `1/N` applied twice or zero times; a temperature not applied. Signature: overly peaked attention, worse as head dimension grows.

**Applied to the wrong tensor.** RoPE on V. Dropout on the residual instead of the sublayer output. Weight decay on norms and biases. Signature: subtle, persistent quality loss.

**Constructed but unused.** `self.norm_f` built in `__init__` and never called; a scheduler created and never stepped; a `.to(device)` whose result is discarded. Signature: quiet degradation, and the code reads as correct.

**Off-by-one in the objective.** Loss not shifted, or shifted twice, or labels not masked at padding. Signature: generation disagrees with the loss. The loss value alone cannot tell you which mistake you have; oracle logits can.

## What the interviewer is scoring

Not how fast you find bug three. They are watching for:

- **Do you form a hypothesis before you change code?** "The loss is low but generation is broken, so something is leaking the answer — let me test causality" beats poking at lines.
- **Do you test one thing at a time?** Changing three lines and rerunning tells you nothing.
- **Do you know the invariants?** Reaching for `ln V` unprompted shows you have a cheap first check, as long as you also know what it misses.
- **Do you distrust a passing test?** The memorization loss check passes with a broken loss shift. Say so when you notice it.
