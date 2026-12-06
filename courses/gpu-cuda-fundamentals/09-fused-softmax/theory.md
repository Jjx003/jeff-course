# Deeper: Online Softmax, FlashAttention, and Why Compilers Fuse

The lab's kernel sweeps each row three times: once for the max, once for the sum, once to write. For long rows that cost it half its speed, because the second and third sweeps went back to DRAM. This page shows how to find the max and the sum in a single sweep, why that same trick is what lets FlashAttention avoid storing the attention matrix at all, and why fusion is the first thing every deep-learning compiler does.

## Online softmax: the max and the sum in one pass

The difficulty is that the sum $\sum_k e^{x_k - m}$ is taken relative to the *final* max $m$, which is not known until the whole row has been seen. The way out is to keep a sum relative to the max *seen so far*, and correct it whenever the max changes.

Keep two numbers while scanning: $m$, the largest value so far, and $d = \sum_{k \text{ seen}} e^{x_k - m}$, the sum of exponentials relative to that $m$. Start with $m = -\infty$, $d = 0$. Before opening it: when the next value $x$ arrives, what are the new $m'$ and $d'$?

> **Derivation (the online update):** The new max is $m' = \max(m, x)$. Every old term was computed relative to $m$; to re-express it relative to $m'$, multiply by $e^{m - m'}$, since $e^{x_k - m} \cdot e^{m - m'} = e^{x_k - m'}$. Then add the new term:
>
> $$d' = d\, e^{m - m'} + e^{x - m'}.$$
>
> If $x$ did not raise the max, $m' = m$ and the correction factor is 1; if it did, the old sum shrinks by exactly the right amount. After the last element, $d$ is the true $\sum_k e^{x_k - m}$ with the true max, so the second sweep writes $e^{x_j - m} / d$ and the row has been read twice instead of three times. Every exponent involved is $\le 0$, so this is as stable as the three-sweep version.

For a parallel kernel you need one more thing: how to **merge** two partial states $(m_1, d_1)$ and $(m_2, d_2)$ computed by different threads over different elements. The same rescaling argument gives

$$
m = \max(m_1, m_2), \qquad d = d_1\, e^{m_1 - m} + d_2\, e^{m_2 - m}.
$$

This merge is associative and commutative (it computes the same pair whatever the grouping), which is exactly what a tree or a butterfly shuffle needs. So the online softmax is a module 8 reduction over *pairs* instead of numbers: each thread runs the online update over its stride of the row, then the block merges pairs with shuffles and shared memory. One detail: the merge of two empty states $(-\infty, 0)$ must be special-cased, because $-\infty - (-\infty)$ is NaN in IEEE arithmetic.

The course's measurement script implements this as a second kernel. For short and medium rows it is the slower of the two: there the sweep it saves was hitting cache anyway, and its per-element work (a comparison, a branch, a rescale that depends on the previous element's result) is more involved. From about 2,048 columns it matches or beats the three-sweep kernel, and at 16,384 columns it ran at about 240 GB/s against 180. The bytes predict that: two reads and a write, 12 bytes per element, against three reads and a write, 16.

The recurrence was published by Maxim Milakov and Natalia Gimelshein of NVIDIA in *Online normalizer calculation for softmax* (2018).

## FlashAttention is online softmax with a matrix attached

Attention computes, for queries $Q$, keys $K$ and values $V$ (each $N \times d$ for a sequence of length $N$),

$$
O = \mathrm{softmax}\!\left(\frac{Q K^{\mathsf T}}{\sqrt{d}}\right) V,
$$

with the softmax taken along each row. Done naively, that is three kernels: a matmul writes the $N \times N$ score matrix $S$ to DRAM, a softmax reads it and writes the $N \times N$ probabilities $P$, and a second matmul reads $P$. For $N = 8{,}192$ each of those matrices is $8{,}192^2 \times 4$ bytes $= 256$ MB per head, all of it memory traffic, for intermediates nobody wants.

FlashAttention (Tri Dao and colleagues, 2022) fuses all three and never writes $S$ or $P$ at all. In the loop order of its second version (FlashAttention-2, 2023), a block owns a tile of query rows and streams through $K$ and $V$ one tile at a time. For each key tile it computes that tile's scores on chip, then updates, for each of its query rows, a running max $m$, a running normalizer $d$ and a running output vector $o$, all by the online rule: when the max rises from $m$ to $m'$, the old $d$ *and the old $o$* are both multiplied by $e^{m - m'}$ before the new tile's contributions are added. After the last key tile it divides $o$ by $d$ and writes one $d$-wide output row. The score matrix exists only one tile at a time, in shared memory and registers.

That is precisely the rescaling you derived above, with a vector $o$ riding along beside the scalar $d$. The model-optimization track's module "Online softmax attention" builds this recurrence into a tiled multi-head attention and measures the memory it saves; this module is the kernel-level foundation under it.

## Why fusion is the first thing a compiler does

Most operations in a network that are not matrix multiplies (activations, normalizations, residual adds, softmax, dropout, the elementwise parts of an optimizer step) are memory-bound, like softmax here. For a memory-bound chain, time is proportional to bytes moved, and every kernel boundary costs a full write of an intermediate and a full read of it back. Fusing the chain into one kernel removes those round trips, and the saving is predictable by exactly the counting you did: 32 bytes per element down to 8.

That is why kernel fusion is the central optimization of deep-learning compilers. PyTorch's `torch.compile` (its TorchInductor backend) generates fused Triton kernels for chains of pointwise operations and reductions; XLA, the compiler behind JAX and TensorFlow's compiled mode, counts operator fusion among its most important optimizations; and the canonical "fused softmax" is, fittingly, one of Triton's own introductory tutorials. Module 12 comes back to the other half of fusion's benefit: fewer launches, each of which costs a few microseconds of host time.

The limit of fusion is also visible in this lab. A fused kernel has to keep its working set on chip. A row that fits in cache fuses for free; a row that does not either costs extra DRAM passes (the three-sweep kernel on long rows) or needs a smarter algorithm that needs fewer passes (the online softmax). FlashAttention exists because the working set of naive fused attention, a full row of scores, does not fit, and the online recurrence makes it unnecessary.

## Choosing a kernel by row length

The measured curves in the task page show that no single kernel wins everywhere:

- **Short rows** (up to about 512 columns on the reference card): one warp per row. A warp can hold a short row entirely in its 32 lanes' registers, reduce it with shuffles alone, and needs no shared memory and no `__syncthreads()`. It ran at 340–385 GB/s here.
- **Medium rows** (about 512 to 4,096): one block per row, the lab's kernel.
- **Long rows**: an online or cached variant that avoids the third pass, or several blocks per row with a second reduction step.

Production libraries dispatch among such variants by row length. PyTorch's CUDA softmax, for example, has a separate warp-level path for short rows. The lesson generalizes: the fastest kernel depends on the shape, and the way to choose is to count bytes and barriers for each candidate, then measure.

## Details that production kernels handle

- **Fully masked rows.** Causal and padding masks set some logits to $-\infty$ before the softmax. If an entire row is masked, the row max is $-\infty$, and $x - m = -\infty - (-\infty)$ is NaN. The lab's kernel inherits that behaviour, and so does the textbook formula. Attention kernels special-case it, typically by writing zeros for such rows.
- **Fast exponentials.** `__expf` is a hardware approximation, faster than `expf` and less accurate, with an error that grows with the size of its argument; compiling with `-use_fast_math` substitutes it everywhere. Swapping it into this lab's kernel still passed every check on the reference card, because the arguments here are at most a few tens in size. Whether it is acceptable depends on how many digits you need.
- **Log-softmax.** Cross-entropy needs $\log y_j = (x_j - m) - \log d$, which should be computed in that form rather than as the log of a softmax, since a probability that underflows to 0 has no logarithm. The same max and sum reductions serve it.
- **Lower precision.** For FP16 or BF16 inputs, kernels read and write the narrow type but do the max, the exponentials and the sum in FP32, so the row sum does not lose precision as it grows.
