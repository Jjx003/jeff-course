# The Formats

## How a floating-point number is stored

Scientific notation writes 6500 as $6.5\times10^3$: some digits and a power that sets the scale. Floating point does the same in binary:

$$6.5 = 1.625\times2^2$$

The format stores three parts: a sign, an **exponent** (here 2) and a **mantissa** (the fraction after the leading 1, here .625). More exponent bits allow larger and smaller numbers. More mantissa bits allow finer steps between numbers.

**Example: steps in bf16.** bf16 has 7 mantissa bits. Between 1 and 2, it can represent $2^7=128$ evenly spaced values, so neighbours are $1/128=0.0078$ apart. Between 256 and 512 there are again 128 values, but now they are 2 apart. The gap grows with the number.

The gap just above 1 is called **machine epsilon**: $2^{-p}$ for $p$ mantissa bits. Rounding to the nearest value causes a relative error of at most about half of it.

| Format | Bits | Exponent | Mantissa | Largest value | Machine epsilon |
|---|---|---|---|---|---|
| fp32 | 32 | 8 | 23 | $3.4\times10^{38}$ | $1.2\times10^{-7}$ |
| tf32 | 19 used, stored in 32 | 8 | 10 | $3.4\times10^{38}$ | $9.8\times10^{-4}$ |
| bf16 | 16 | 8 | 7 | $3.4\times10^{38}$ | $7.8\times10^{-3}$ |
| fp16 | 16 | 5 | 10 | $6.5\times10^{4}$ | $9.8\times10^{-4}$ |
| fp8 E4M3 | 8 | 4 | 3 | $448$ | $1.25\times10^{-1}$ |
| fp8 E5M2 | 8 | 5 | 2 | $5.7\times10^{4}$ | $2.5\times10^{-1}$ |

The remaining bit is the sign. You can check the PyTorch formats with `torch.finfo(torch.bfloat16)`. tf32 is a mode used inside NVIDIA matrix units, not a tensor type you create.

Two range failures have names. **Overflow** means a value is too large and becomes infinity. **Underflow** means it is too close to zero and becomes less accurate or exactly zero.

## Why bf16 is easier to train with than fp16

Consider a gradient of $10^{-8}$. fp16's smallest positive value is about $6\times10^{-8}$, so the gradient rounds to zero and that weight receives no signal. bf16 reaches far below $10^{-8}$ and keeps it.

**Loss scaling** works around this in fp16. Multiply the loss by $S=2^{15}=32{,}768$ before the backward pass. By the chain rule, every gradient is multiplied by $S$ as well. Our gradient becomes $3.3\times10^{-4}$, which fp16 can store. Convert to fp32 and divide by $S$ before clipping and the optimizer step.

If $S$ is too large, gradients overflow. Dynamic loss scaling handles that: when it finds `inf` or `nan`, it skips the step and halves $S$; after a period without trouble, it raises $S$.

**bf16** uses 8 exponent bits, like fp32, so normal training rarely needs loss scaling. The cost is precision: about 2–3 decimal digits, against 3–4 for fp16.

- Converting fp32 to bf16 is cheap. The exponent is kept and the mantissa is rounded to 7 bits.
- The range is *nearly* fp32's, not identical. fp32 values at the very top can round to infinity, and the smallest fp32 values can become zero. Neither is a usual concern in training.
- Training often tolerates the rounding, since gradients already vary between batches. That is an observation about many models, not a guarantee. Small updates and long sums need more care.

## What mixed precision keeps in fp32

Return to the lost update. Near 1.0, bf16 values are 0.0078 apart. Adding 0.0001 moves less than halfway to the next value, so it rounds back to 1.0. Do that 1000 times and the weight is still 1.0. In fp32 the updates add up to about 1.1.

The usual arrangement is:

- **Master weights in fp32**, so small updates accumulate.
- **Adam's moments in fp32**, because each step adds only a small fraction, such as 5% of $g^2$.
- **Forward and backward matrix multiplies in bf16**, for speed and lower memory traffic.
- **Sensitive sums in fp32**: normalization statistics, softmax denominators and the loss.

![The mixed-precision loop in two halves. In the fp32 half: master weights at 4 bytes per parameter, Adam moments at 8 bytes per parameter, and the optimizer step. In the bf16 half: working weights at 2 bytes, the forward and backward matmuls, and gradients at 2 bytes. Master weights are cast to bf16, gradients flow back to the optimizer step, and the fp32 update returns to the master copy.](/courses/ai-lab-interviews/mixed-precision.svg)

In PyTorch:

```python
with torch.autocast("cuda", dtype=torch.bfloat16):
    loss = model(batch)          # suitable operations run in bf16
loss.backward()
optimizer.step()                 # parameters themselves stay fp32
```

**Gotcha:** In the setup shown, state is $4+2+2+8=16$ bytes per parameter, the same as pure fp32. Mixed precision does not reduce that total. It does make matrix multiplies faster and store many activations in half the space. Autocast usually keeps gradients in fp32 and the bf16 weight copies temporary, so its breakdown differs.

## What breaks in pure bf16?

If weights, gradients and moments are all bf16, state falls to 8 bytes per parameter. The first thing to check is lost updates: an update much smaller than about 0.4% of its weight may round away. Moment averages can stall for the same reason. The run may not crash; it may simply stop improving. Long sums in handwritten code can also be wrong.

## fp8

An fp8 number has only 8 bits, so two formats divide them differently:

- **E4M3**, with 3 mantissa bits and a maximum of 448, is commonly used for weights and activations.
- **E5M2**, with 2 mantissa bits and a maximum of 57,344, is commonly used for gradients, which vary more in size.

Both need a **scale**: a number stored beside the tensor. Divide values by it before converting, and multiply afterward. If the largest value is 4480, a scale of 10 brings it to 448.

During training, values keep changing, so the scales must change too. NVIDIA's Transformer Engine originally kept one scale per tensor and set it from recent maxima. Newer methods use smaller groups. DeepSeek-V3 reported 128×128 weight blocks and 1×128 activation groups. Blackwell GPUs support MXFP8, with one power-of-two scale for every 32 elements.

### Outliers: int8 and fp8 behave differently

Suppose most values are near 0.3, but one is 100, and the group has one scale.

- **int8** has evenly spaced values. Covering 100 with 127 steps makes each step 0.79, so 0.3 rounds to 0.
- **fp8 E4M3** has an exponent for each element. Near 0.3 its spacing is 0.031, so 0.3 becomes 0.3125.

**Pitfall:** "One outlier destroys every other value's precision" describes int8 with a shared scale. fp8 keeps nearly the same relative precision as long as values stay within its normal range.

![Two panels. Left: mean relative error against scaling block size with a 100x outlier present, int8 falling steeply from 48% at per-tensor to 4% at block 32 while fp8 stays flat near 2.2%. Right: error against outlier magnitude from 1x to 1000x, int8 per-tensor climbing to nearly 100% and int8 block-128 to 15%, while both fp8 curves stay flat.](/courses/ai-lab-interviews/fp8-scaling-granularity.svg)

Smaller fp8 groups help mainly with **range**. If a large maximum forces a scale that pushes other values below about $2^{-6}$, E4M3 begins to lose precision; values far enough below $2^{-9}$ become zero.

fp8 training also has an **accumulation** problem. A matrix multiply adds many products. If the hardware keeps too few bits in the running total, good input scales cannot repair it. DeepSeek-V3 reported regularly moving partial sums into fp32 on H800 GPUs for this reason.

**Key idea:** For int8, first ask whether outliers waste the evenly spaced range. For fp8, ask whether scales keep values in range and whether sums have enough precision.

fp8 inference is easier. Weights do not change, so their scales can be calculated once. There are no gradients or tiny updates. Activation scales still need calibration or calculation at run time.

# Stability

## Max-subtracted softmax

Softmax turns scores into positive weights that sum to 1. For $x=[1000,1001]$, calculating $e^{1000}$ overflows: fp32's limit is about $e^{88.7}$. The result is $\infty/\infty=\texttt{nan}$.

Only differences between scores matter. Subtract the maximum to get $[-1,0]$:

$$\left[\frac{e^{-1}}{e^{-1}+1},\ \frac{1}{e^{-1}+1}\right]=[0.269,\ 0.731]$$

This works for any constant $c$:

$$\frac{e^{x_i-c}}{\sum_j e^{x_j-c}}=\frac{e^{-c}e^{x_i}}{e^{-c}\sum_j e^{x_j}}=\mathrm{softmax}(x)_i$$

because $e^{-c}$ cancels. Choosing $c=x_{\max}$ makes the largest exponential $e^0=1$. Every term is between 0 and 1, and the denominator is at least 1. This assumes at least one finite score and no `nan` or `+inf`.

## log-sum-exp

Training needs $\log p_i$, the log of a probability. Consider $x=[0,-200]$. The second probability is about $e^{-200}$. fp32 cannot represent it, stores 0, and then returns $\log0=-\infty$. The correct answer is simply about −200.

Take the log of softmax before calculating:

$$\log p_i=\log\frac{e^{x_i}}{\sum_j e^{x_j}}=x_i-\log\sum_j e^{x_j}$$

The last term is **log-sum-exp**. Factor out the maximum $m$ to calculate it safely:

$$\log\sum_j e^{x_j}=\log\left(e^m\sum_j e^{x_j-m}\right)=m+\log\sum_j e^{x_j-m}$$

For the example, that is $0+\log(1+e^{-200})=0$ to fp32 precision, so the second log-probability is $-200-0=-200$.

That is why `F.log_softmax` exists and why `F.cross_entropy` accepts raw scores rather than probabilities. In fp32, probabilities lose accuracy below about $10^{-38}$ and become zero below about $10^{-45}$.

## Online softmax

Stable softmax needs the maximum, then the sum. Can you do it while seeing each score only once?

Process $x=[1,3,2]$. Keep the maximum so far, $m$, and the sum so far, $d$, **measured relative to that maximum**:

| See | New $m$ | New $d$ |
|---|---|---|
| 1 | 1 | $e^{1-1}=1$ |
| 3 | 3 | $1\cdot e^{1-3}+e^{3-3}=0.135+1=1.135$ |
| 2 | 3 | $1.135\cdot e^{3-3}+e^{2-3}=1.135+0.368=1.503$ |

When 3 arrives, the old sum is relative to 1. Multiplying by $e^{1-3}$ makes it relative to 3. When the maximum does not change, the factor is $e^0=1$.

The final answer agrees with the direct calculation: $e^{1-3}+e^{3-3}+e^{2-3}=1.503$.

In general, $d_k=\sum_{j\le k}e^{x_j-m_k}$, and a new score $x_{k+1}$ gives

$$m_{k+1} = \max(m_k, x_{k+1})$$

$$d_{k+1} = d_k\,e^{m_k-m_{k+1}} + e^{x_{k+1}-m_{k+1}}$$

To prove it, write each old term relative to the new maximum:

$$e^{x_j-m_{k+1}}=e^{x_j-m_k}\,e^{m_k-m_{k+1}}$$

The second factor is the same for every old term, so it multiplies their whole sum, $d_k$. Then add the new term.

**Key idea:** FlashAttention uses this to process keys and values in small blocks without storing the full score table. It carries a weighted sum of values as well and rescales it by the same factor. Module 18 works through that step.

## Other stability practices

- **Normalization in fp32.** It sums hundreds or thousands of squares, and a low-precision running total can lose small terms.
- **QK-norm.** Normalizing queries and keys before their product limits attention scores, which helps prevent softmax from putting nearly all weight on one token.
- **Gradient clipping.** This limits an unusually large gradient. It is unrelated to loss scaling, which changes the units so that small gradients can be stored.
- **Epsilon in normalization.** RMSNorm uses $\sqrt{\text{mean square}+\epsilon}$. With a mean square of $10^{-8}$ and $\epsilon=10^{-6}$, that is about $10^{-3}$. Adding epsilon after the root gives about $10^{-4}$, ten times smaller. Use the definition the model was trained with. Adam is different: it correctly uses $\sqrt{\hat v}+\epsilon$.
- **Chunked cross-entropy.** Calculating the loss a few positions at a time avoids storing all $(b,S,V)$ logits. This saves memory; the log-sum-exp form provides the stability.
