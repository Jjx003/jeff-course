# Deeper: What the Tiled Kernel Is Really Limited By

The main page left three loose ends: why the correctness checks use the tolerance they do, how much of the naive kernel's speed is owed to the caches, and why doubling the tile barely helps. Each has a short, concrete answer, and the last one points straight at module 11.

## The tolerance, derived

Your kernel accumulates a dot product of length $K$ in float32, one rounded multiply-add at a time. numpy's reference is computed in float64 from the same float32 inputs, so it is exact for practical purposes, and the question is how far an honest float32 sum can drift from it.

Every float32 operation returns the exact result rounded to the nearest representable number, which changes it by a relative amount of at most the **unit roundoff** $u = 2^{-24} \approx 6 \times 10^{-8}$ (half the machine epsilon $2^{-23}$). A sum of $K$ terms suffers $K$ such roundings, and they compound.

> **Derivation (error bound for a dot product):** Let $s_k$ be the running sum after $k$ terms and $\hat s_k$ the computed one. Each step computes $\hat s_k = (\hat s_{k-1} + a_k b_k)(1 + \delta_k)$ with $|\delta_k| \le u$ (a fused multiply-add rounds once). Unrolling, term $j$ ends up multiplied by $\prod_{k=j}^{K}(1+\delta_k)$, a product of at most $K$ factors each within $u$ of 1. To first order that product is within $Ku$ of 1, so term $j$ is off by at most $Ku\,|a_j b_j|$, and summing over $j$:
>
> $$|\hat s_K - s_K| \;\lesssim\; K u \sum_{j} |a_j b_j|.$$
>
> The rigorous version replaces $Ku$ with $\gamma_K = Ku/(1 - Ku)$, which is indistinguishable from $Ku$ at these sizes (Higham, *Accuracy and Stability of Numerical Algorithms*, chapter 3).

The lab's tolerance is $(K + 2) \cdot 2^{-23} \cdot \sum_k |A_{ik}||B_{kj}|$ for each entry: the bound above with a factor of 2 to spare. The sum of *absolute* values matters. Entries of $C$ near zero arise from large terms cancelling, and their rounding error is set by the size of the terms, not of the result, so a relative tolerance such as `rtol=1e-5` would fail a correct kernel on exactly those entries. In the other direction, a bug that drops or duplicates even one term changes the entry by $|A_{ik} B_{kj}|$, typically about 1 with these random inputs, while the tolerance for $K = 257$ is around $10^{-3}$. The checks cannot confuse the two.

## How much the caches rescue the naive kernel

The main page bounded it from below: the naive kernel's loads, at its measured speed, would need 2,700 to 3,000 GB/s, and DRAM supplies at most about 340 in practice, so no more than about one load in eight can have gone to DRAM. Where do the rest hit?

- **Within a warp**, the 16 threads sharing a row all load the same `A[row * K + k]`. That is one request with one address, broadcast to all 16, and it never counted as 16 loads of memory traffic in the first place.
- **In L1 across $k$.** A thread reads `A[row * K + k]` for consecutive $k$, and eight consecutive floats share one 32-byte sector, so seven of every eight of those loads can find the sector already in the SM's L1.
- **In L2 across blocks.** Every block in the same block-row of $C$ reads the same rows of $A$, and every block in the same block-column reads the same columns of $B$. Blocks that run at about the same time on different SMs share those reads through the 4 MB L2.

None of that is under your control, which is the real case against the naive kernel: its speed depends on how the scheduler happens to order the blocks and on what else is competing for the caches.

## Why TILE = 32 is barely faster than 16

Doubling the tile halves the global loads (the intensity goes from 4 to 8 FLOP/byte), yet on the reference card the $32 \times 32$ tile runs only about 5% faster: 1,130 to 1,290 GFLOP/s against 1,100 to 1,220. When halving a quantity barely changes the time, that quantity was not the bottleneck. So look at what did not change: the inner loop.

```cuda
for (int k = 0; k < TILE; ++k)
    acc += As[ty][k] * Bs[k][tx];
```

Every multiply-add needs two operands from shared memory. NVRTC unrolls this loop, and the PTX (the virtual assembly it produces, readable with CuPy) for the `TILE = 16` kernel contains exactly 16 `fma` instructions and 32 `ld.shared` instructions for it. The ratio is one FMA per two shared loads at *any* tile size, because each thread still computes a single output.

Before opening it: shared memory on this card has 32 banks, each delivering 4 bytes per clock, so a warp-wide shared load of 32 different words takes one clock of the SM's shared memory. Each SM can finish 64 FP32 multiply-adds per clock, which is two warp-wide FMA instructions. Estimate the fastest this inner loop could run.

> **Derivation (shared-memory ceiling):** Per step of $k$, each warp issues 2 shared loads and 1 FMA instruction. The shared memory serves one warp-wide load per clock, so it can feed at most half a warp's FMA per clock, while the lanes could execute two. The inner loop therefore runs at best at $\frac{1/2}{2} = \frac{1}{4}$ of the FMA peak: about $9.1 / 4 \approx 2.3$ TFLOP/s on the reference card.

The measured 1.2 TFLOP/s is about half of that estimate. The estimate ignores the global loads, the two barriers per step (during which warps wait rather than compute), and the index arithmetic around the loop. So the tiled kernel is no longer limited by global memory. It is limited by the rate at which it can pull operands out of *shared* memory, one level further in. The fix is the same idea applied again: make each value, once loaded into a register, feed several FMAs. That is register tiling, and it is the first thing module 11 explains about how cuBLAS reaches 6.2 TFLOP/s.

## Checking the tile for bank conflicts

Module 6 showed that when several threads of a warp hit different words in the same bank, their accesses serialize. The inner loop reads two shared arrays, so check both.

Before opening it: with `TILE = 16`, a warp is two rows of 16 threads (`ty` and `ty + 1`, `tx` = 0 to 15). Which banks does it touch reading `As[ty][k]`, and reading `Bs[k][tx]`?

> **Answer:** `As[ty][k]` is one word for all 16 threads of a row, broadcast, and the other half-warp's word `As[ty+1][k]` sits 16 words later, in bank $(b + 16) \bmod 32$, a different bank. Two words, two banks: no conflict. `Bs[k][tx]` is 16 consecutive words, 16 different banks, and the other half-warp reads the very same 16 words, which is a broadcast rather than a conflict. The tiled loop is conflict-free as written, so unlike the transpose of module 6 it needs no padding. The stores into the tiles, `As[ty][tx]` and `Bs[ty][tx]`, are consecutive words too.

## Choosing the tile edge

The tile edge is bounded by three things:

- **Threads per block.** In this scheme a tile of $T \times T$ outputs needs $T^2$ threads, and a block may have at most 1,024. So $T = 32$ is the largest tile possible, and the reuse factor, the intensity, is capped at 8 FLOP/byte.
- **Shared memory.** Two $T \times T$ float arrays are $8T^2$ bytes: 2 KB at $T = 16$, 8 KB at $T = 32$, far below the 48 KB a block may use by default. Not the constraint here.
- **Residency.** At $T = 32$ a block has 1,024 threads, the most an SM can hold, so each SM runs exactly one block, and every `__syncthreads()` idles the whole SM until its slowest warp arrives. At $T = 16$ the thread limit allows four 256-thread blocks per SM, and while one block waits at a barrier the others can compute. On the reference card that advantage does not outweigh the halved traffic of the larger tile, but it is why the two are close.

The first limit is the interesting one. To grow the effective tile beyond 32, each thread must compute *several* outputs, holding a small block of $C$ in registers. That breaks the one-thread-one-output assumption this lab has kept since module 2, and it is exactly what high-performance matmul kernels do.

## A little history

Blocking for reuse is older than GPUs. On CPUs the same arithmetic governs how often a matrix multiply must go out to main memory instead of cache, and the Level 3 BLAS (Dongarra, Du Croz, Hammarling and Duff, 1990) were designed as matrix-matrix operations precisely so that libraries could block them for the cache hierarchy. The shared-memory version in this lab appears as a worked example in NVIDIA's CUDA C++ Programming Guide. Soon after CUDA arrived, Volkov and Demmel's *Benchmarking GPUs to Tune Dense Linear Algebra* (2008) showed that the fast GPU matmul keeps its blocks in registers and has each thread compute many outputs, the direction module 11 takes.
