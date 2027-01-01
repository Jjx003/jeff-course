# Rapid-Fire Answers

**"fp16 versus bf16?"**
> Both use 16 bits. fp16 has 5 exponent and 10 mantissa bits: finer precision, but a maximum of 65,504 and small gradients can become zero. bf16 has 8 and 7: coarser precision, but nearly fp32's range. That is why fp16 training usually needs loss scaling and bf16 usually does not.

**"What is loss scaling?"**
> Multiply the loss by a constant so all gradients grow by that constant and fit in fp16's range. Then divide them by it before clipping and updating. Dynamic scaling lowers the constant and skips the step after an overflow.

**"What does mixed precision keep in fp32?"**
> Master weights, optimizer moments and sensitive sums. Matrix multiplies run in bf16. In the common accounting, state is 16 bytes per parameter, as in pure fp32, but activations are smaller and the math is faster.

**"Why fp32 master weights?"**
> Near 1.0, bf16 values are 0.0078 apart. An update of `1e-4` rounds away every time. fp32 lets those updates accumulate.

**"What breaks first in pure bf16?"**
> I would look for lost small updates first, then stalled moment averages and inaccurate long sums. Training may stop improving without any `nan`. I would compare a short run with an fp32-master version.

**"Why subtract the max in softmax?"**
> The same constant can be subtracted from every score without changing the answer. Using the maximum makes the largest exponential 1, so none overflow, and the denominator is at least 1. Without it, fp32 `exp` overflows above about 88.7.

**"Derive the online softmax recurrence."**
> Keep the current maximum `m` and the sum `d` measured relative to it. For a new `x`, `m' = max(m, x)` and `d' = d * exp(m - m') + exp(x - m')`. The first exponential changes the old terms from the old maximum to the new one. It is 1 if the maximum stays the same.

**"What is fp8 training and why is it hard?"**
> E4M3 is commonly used for weights and activations, and E5M2 for gradients. Their narrow range needs scales that follow changing values, per tensor or per small block. Long sums also need a higher-precision total. Inference is easier because weights are fixed and there are no gradients or updates.

# Traps

- **Calling bf16 simply "better" or "worse".** It trades precision for range.
- **Saying fp32-to-bf16 conversion can never overflow.** Values at the very top of fp32's range can, though this rarely matters.
- **Blaming fp16 loss scaling on large gradients.** Its main purpose is to save small ones. Overflow is the limit on how far you can scale.
- **Claiming mixed precision halves all training memory.** Per-parameter state may not shrink.
- **Confusing loss scaling with clipping.** One changes units temporarily; the other limits the actual gradient.
- **Saying only that softmax subtraction is "for stability".** Name the overflow it prevents.
- **Applying the int8 outlier argument to fp8.** fp8 has a separate exponent for each value.

# Further Reading

- [Mixed Precision Training](https://arxiv.org/abs/1710.03740): loss scaling and fp32 master weights.
- [FP8 Formats for Deep Learning](https://arxiv.org/abs/2209.05433): E4M3, E5M2 and scaling.
- [Online normalizer calculation for softmax](https://arxiv.org/abs/1805.02867): a short derivation.
- [FlashAttention](https://arxiv.org/abs/2205.14135): how the recurrence is used in attention.
- [What Every Computer Scientist Should Know About Floating-Point Arithmetic](https://docs.oracle.com/cd/E19957-01/806-3568/ncg_goldberg.html): a detailed reference.
