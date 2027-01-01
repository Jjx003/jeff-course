# Precision and Numerical Stability

Try this in PyTorch:

```python
w = torch.tensor(1.0, dtype=torch.bfloat16)
print(w + 0.0001)     # 1.0: the update disappeared

x = torch.tensor([1000.0, 1001.0])
print(torch.exp(x) / torch.exp(x).sum())   # nan, nan
```

The equations are correct. The computer cannot represent one of the numbers they need. In the first case the result falls between two available values. In the second, $e^{1000}$ is too large.

This module explains what each number format can represent, where a model needs more accuracy, and how to rearrange formulas to avoid failures like these.

## What gets asked

- What is the difference between fp16 and bf16? Why is bf16 widely used for training?
- What is loss scaling, and why does bf16 usually not need it?
- What does mixed precision keep in fp32?
- Why does softmax subtract the maximum?
- Derive the online softmax recurrence.
- Why use `logsumexp` instead of taking the log of a sum?
- What can break if you train a 70B model entirely in bf16?
- What makes fp8 training hard?

## The formats

![Two panels. Left: bit layouts for fp32, tf32, bf16, fp16 and both fp8 formats, split into sign, exponent and mantissa. Right: maximum representable value and decimal digits of precision for each.](/courses/ai-lab-interviews/precision-formats.svg)

> **Exponent bits set the range: how large or small a number can be. Mantissa bits set the precision: how close together neighbouring numbers are.**

Both fp16 and bf16 use 16 bits. fp16 has finer precision but a narrow range. bf16 has nearly fp32's range but coarser precision.

## Four techniques

1. **Subtract the maximum before softmax** so the exponentials cannot overflow.
2. **Use log-sum-exp** so small probabilities do not become zero before the log.
3. **Online softmax** updates the maximum and sum together in one pass.
4. **Use fp32 for long sums** so small terms are not lost.

You implement the first three in module 28 and measure the fourth.
