# Debugging Guide

Trace the scores `[1, 3, 2]` first. After each score, `m` should be `1, 3, 3` and `d` should be `1, 1.135, 1.503`.

**A shape error or wrong values for a batch.** Take the maximum and sum over `dim=-1` with `keepdim=True`. `logsumexp` must then remove that dimension, and `log_softmax` must add it back for subtraction.

**The online sum is wrong when the maximum changes.** Multiply the *old sum* by `exp(m_old - m_new)`. Do not use that factor on the new term. Save the new maximum separately, and calculate the factor before replacing `m`.

**The online version gives `nan` immediately.** Check the sign. `exp(m_new - m_old)` is infinite when `m_old = -inf`, and infinity times the initial `d = 0` is `nan`.

**`m` is wrong when all scores are negative.** You started `m` at 0. Start at `-inf`; otherwise 0 remains the "maximum" even though it was never a score.

**The weighted average is slightly wrong.** Rescale both `acc` and `d` with the same factor before adding the new terms.

**`torch.maximum` or `torch.exp` rejects a Python float.** Create `m` and `d` as scalar tensors with the input's dtype.

**Check 7 is surprising.** The loop stores its running total in bf16. `torch.sum` uses a higher-precision total, even for bf16 input. Compare the accumulator types, not just the tensor types.

# The Whiteboard Version

```
m = -inf, d = 0
for x in scores:
    m_new = max(m, x)
    d = d * exp(m - m_new) + exp(x - m_new)
    m = m_new
softmax(x_i) = exp(x_i - m) / d
```

Say what stays true: *"After each score, `d` is the sum of all exponentials so far, relative to the current maximum."*

Then extend it: *"For attention I also keep a weighted sum of values and multiply it by the same factor. At the end I divide by `d`. FlashAttention does this in blocks, so it never stores the full score table."*

# Rapid-Fire Answers

**"Why does softmax subtract the max?"**
> The shift cancels, so probabilities do not change. The largest exponential becomes 1, which prevents overflow, and the denominator is at least 1. Without it, fp32 `exp` overflows above about 88.7.

**"Why `x - logsumexp(x)` rather than `log(softmax(x))`?"**
> A very small probability can become exactly zero, and its log is then `-inf`. The first form calculates the log-probability without creating that small number.

**"What does FlashAttention actually do?"**
> It calculates exact attention in blocks. For each query it updates a maximum, a denominator and a weighted value sum, so it need not store all scores. Extra memory falls from quadratic to linear in sequence length. Compute stays quadratic, and main-memory traffic falls by a factor but also stays quadratic. The backward pass recomputes scores.

**"Why compute norms in fp32 in a bf16 model?"**
> They contain long sums. A bf16 total can become so large that the next term rounds away; 8192 ones add up to 256. An fp32 total avoids that here. Many library operations already use a higher-precision total, so I check this mainly in code I write.

# Further Reading

- [Online normalizer calculation for softmax](https://arxiv.org/abs/1805.02867): the recurrence and proof.
- [FlashAttention](https://arxiv.org/abs/2205.14135) and [FlashAttention-2](https://arxiv.org/abs/2307.08691): blocking, memory traffic and GPU implementation.
- The **Model Optimization Systems** track has a module that implements attention in blocks, including skipping blocks hidden by the causal mask.
