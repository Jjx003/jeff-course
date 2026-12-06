# Deeper: Reductions, Atomics and Rounding

The lab went from a race to the card's read bandwidth in four steps. This page fills in the reasoning the task page skipped: why the obvious tree is slower than the one you wrote, how much work a parallel reduction does and why that dictates the grid-stride design, what an atomic actually promises, and how large the rounding error of a float sum can be.

## The classic: Harris's seven kernels

The standard reference for this topic is Mark Harris's *Optimizing Parallel Reduction in CUDA* (NVIDIA, 2007), a slide deck that takes a sum through seven kernels on the first CUDA GPU, each fixing one bottleneck. The lab compresses his path. His first kernel is the interleaved tree; the second fixes its divergence; the third, sequential addressing, fixes the bank conflicts the second introduced; later kernels make each thread add elements during the load, unroll the last warp, and finally sum many elements per thread, which is the grid-stride idea. It is still worth reading, with one caveat at the end of this section.

The measured cost of the two interleaved trees on the reference card, with everything else identical to your `reduce_tree`: 80 GB/s and 105 GB/s, against 110–130 GB/s for sequential addressing. Both penalties can be counted.

**Interleaved, divergent.** The loop is `for (s = 1; s < B; s *= 2) if (tid % (2*s) == 0) sdata[tid] += sdata[tid + s];`. In the first round the even threads add, in the next the multiples of 4, and so on. The live threads are scattered through the block, so every warp that contains one must issue the add, even if 31 of its lanes sit idle.

Count, for a block of 256 threads (8 warps), how many *warp-rounds* issue the add instruction in each scheme.

> **Answer:** Interleaved: while $2s \le 32$ (rounds $s = 1, 2, 4, 8, 16$), every warp contains live threads, so all 8 warps issue: $5 \times 8 = 40$. At $s = 32$ the live threads are multiples of 64, in warps 0, 2, 4, 6 (4 warps); at $s = 64$, 2 warps; at $s = 128$, 1 warp. Total $40 + 4 + 2 + 1 = 47$. Sequential: at $s = 128$ threads 0–127 are live, 4 warps; at $s = 64$, 2 warps; at $s = 32$, 1 warp; and the five rounds $s \le 16$ each 1 warp. Total $4 + 2 + 1 + 5 = 12$. The interleaved tree issues about four times as many warp instructions for the same 255 additions, plus an integer modulo in every thread every round.

Why only 1.6 times slower, then, and not 4? Because the tree is not the whole kernel: each block also loads 256 elements, crosses nine barriers and issues an atomic, and those costs are the same in both versions.

**Interleaved, strided index.** Harris's fix for the divergence keeps the interleaved *pattern* but assigns it to contiguous threads: thread $t$ handles slot $\text{index} = 2st$, so the live threads are $0, 1, 2, \dots$ and whole warps drop out together. The price is shared-memory **bank conflicts**. Recall from module 6: shared memory is split into 32 banks, 4-byte word $w$ lives in bank $w \bmod 32$, and when several lanes of one warp access *different* words in the same bank, the accesses are serialized.

At step $s$, lane $t$ of warp 0 reads word $2st$. How many ways does that conflict?

> **Derivation (bank ways):** The bank of lane $t$ is $2st \bmod 32$. For $s = 1$ the words are $0, 2, 4, \dots, 62$: only the 16 even banks are used, each by 2 lanes, a 2-way conflict. For $s = 2$ the words are multiples of 4, which hit 8 banks, each 4 times: 4-way. In general the stride is $2s$ words, the warp touches $32 / 2s$ distinct banks, and each is hit $2s$ times, so the conflict is $2s$-way until the stride reaches 32 words and every live lane is in bank 0. Sequential addressing reads words $t$ and $t + s$ for consecutive $t$: 32 consecutive words, 32 different banks, no conflict at all.

**A caveat about "unrolling the last warp".** Harris's kernels 5–7 finish the last 32 values without `__syncthreads()`, relying on the 32 threads of a warp executing in lockstep and on `volatile` shared memory. That was true of the hardware of the time and was never guaranteed by the programming model. Since Volta (compute capability 7.0, so including your Turing card) the lanes of a warp can be scheduled independently, and that code is no longer safe. The modern replacement is exactly what you wrote: `__shfl_down_sync` with an explicit mask, which synchronizes the lanes it names. NVIDIA's blog post *Using CUDA Warp-Level Primitives* (2018) explains the change.

## Work, depth, and why grid-stride wins

Two numbers describe any parallel algorithm: its **work** $W$, the total number of operations, and its **depth** $D$, the length of the longest chain of operations that must happen one after another. For a tree reduction over $n$ values, $W = n - 1$ (every addition merges two partial sums into one) and $D = \lceil \log_2 n \rceil$ (the rounds).

A classical result, **Brent's theorem**, bounds the time on $p$ processors: $T_p \le W/p + D$. The proof is one line: schedule each round of the tree on the $p$ processors; a round with $w_r$ operations takes $\lceil w_r / p \rceil \le w_r / p + 1$ steps, and summing over the $D$ rounds gives $W/p + D$.

Put in the reference card's numbers: $n = 2^{26}$ and about $p = 40{,}960$ resident threads. Then $W/p \approx 1{,}638$, while $D = 26$. The work term dominates by a factor of 60, which says two things. First, the tree's depth was never the problem; the $\log n$ rounds are nearly free. Second, the best schedule gives each thread about $n/p$ additions to do on its own and uses the tree only for the last $\log_2 p$ rounds, which is exactly the grid-stride kernel. The measured sweep of grid sizes agrees:

| Blocks of 256 | Elements per thread | GB/s |
|---|---|---|
| 262,144 | 1 | 184 |
| 40,960 | 6.4 | 374 |
| 10,240 | 25.6 | 423 |
| 160 to 2,560 | 100 to 1,600 | 408–423 |
| 40 | 6,554 | 421 |

(One run of `measure_08.py` on the reference card, three repetitions each; the spread within a row was under 2%.) One element per thread gives the same speed as your tree-plus-shuffle kernel, which is what it is. From about 25 elements per thread up, the grid size stops mattering, and even one block per SM saturates the memory system, because each thread's loop has many independent loads in flight.

## What an atomic promises, and what it costs

`atomicAdd(address, value)` reads the word at `address`, adds `value`, writes the result back, and returns the value it read, as one indivisible operation with respect to every other atomic on that word. For global memory the operation is carried out at the L2 cache rather than in the SM, so the value never travels to the thread and back. CUDA provides the same for `min`, `max`, `and`, `or`, `xor`, exchange and compare-and-swap, and any other read-modify-write can be built from `atomicCAS` in a retry loop.

Two things it does *not* promise. It does not order other memory operations: the Programming Guide is explicit that atomics are not memory fences, so a block cannot, for example, write its partial sum with a normal store, bump an atomic counter, and assume another block that sees the counter also sees the partial sum, unless a `__threadfence()` comes between them. (The CUDA samples' "threadFenceReduction" does exactly this to let the *last* block to finish reduce all the partials in the same launch.) And it does not promise any order among the atomics themselves, which is where float non-determinism comes from.

What the reference card measured for one atomic per element, all on one address:

| Case | Atomics per second |
|---|---|
| int, compiler merges each warp's 32 into one | about 40 billion (effective) |
| int, address not provably uniform (no merging) | about 1.85 billion |
| float (never merged here) | about 0.63 billion |
| int, each lane of a warp on its own address (32 addresses) | about 9.5 billion |

The unmerged single-address rate, 1.85 billion per second, is close to one atomic per clock cycle: the L2 applies updates to one word essentially one at a time. Spreading the same traffic over 32 addresses raised it five-fold, because different words can be updated in parallel. That is the general cure for contention: fewer atomics per address, by reducing locally first (the lab) or by spreading them over several counters and combining those at the end.

## Rounding error in a float sum

How far from the exact sum can a float32 reduction be? Model each addition as exact followed by one rounding: $\mathrm{fl}(a + b) = (a + b)(1 + \delta)$ with $|\delta| \le u$, where $u = 2^{-24} \approx 6 \times 10^{-8}$ is float32's unit roundoff.

Before opening it: if element $x_i$ passes through $h_i$ additions on its way to the final sum, how large can the total error be?

> **Derivation (error bound):** Each addition that $x_i$ passes through multiplies its contribution by a factor $(1 + \delta_j)$, so $x_i$ arrives in the result as $x_i \prod_{j=1}^{h_i} (1 + \delta_j)$. That product lies between $(1-u)^{h_i}$ and $(1+u)^{h_i}$, so it differs from 1 by at most $h_i u$ plus terms in $u^2$, which are negligible. Summing over all elements, the result differs from the exact sum by at most $u \sum_i h_i |x_i| \le h\,u \sum_i |x_i|$, where $h$ is the largest $h_i$: the **height** of the summation tree.

So the order of additions matters through one number, the height:

- A serial left-to-right loop has height $n - 1$: the first element passes through every addition.
- A pairwise tree has height $\lceil \log_2 n \rceil$. numpy's `sum` adds pairwise in blocks, which is why it was off by only 0.09 on $2^{24}$ values in the lab, where a serial float32 loop was off by 323.
- The lab's float check runs $2^{20} + 7$ elements on a fixed grid of 64 blocks of 256 threads: at most 65 additions in a thread's loop, 8 levels in the block tree, and up to 64 atomics in a chain, so $h \le 137$ and the error is at most $137 \times 2^{-24} \approx 8.2 \times 10^{-6}$ of $\sum |x_i|$. The check allows $10^{-5}$. Real errors are far smaller than the bound (the $2^{24}$-element float sum on stderr lands within $3.7 \times 10^{-7}$ relative), because roundings of random sign mostly cancel: the typical error grows more like $\sqrt{h}$ than $h$.

The bound also shows how to do better when it matters: shorten the chains (more elements per thread helps only if each thread's own loop is not too long), accumulate in float64, or use **Kahan summation**, which carries each addition's rounding error in a second variable and adds it back, making the error nearly independent of $n$.

## Determinism

Integer reductions are deterministic in any order. Float reductions that combine blocks with atomics are not: the blocks finish in a different order each run, so the additions happen in a different order, so the rounding differs. The lab measured 7 or 8 distinct results in 20 runs, and a separate run of 50 gave 8, all within a few float32 spacings of each other.

Usually that does not matter. When it does (reproducible training runs, debugging a divergence, regression tests that compare bits), the cure is a fixed order: write the per-block totals to an array and reduce them in a second launch, or have the last block reduce them after a `__threadfence()`. That makes the result repeatable on a given GPU and grid size, though not across different grid sizes or different GPUs, since those change the tree. PyTorch exposes the same trade-off as `torch.use_deterministic_algorithms(True)`, which makes operations that would otherwise rely on atomic float accumulation either switch to a deterministic implementation or raise an error.

## The library versions

You will rarely write a production reduction from scratch.

- **CUB** (part of NVIDIA's CUDA Core Compute Libraries) provides `cub::WarpReduce`, `cub::BlockReduce` and `cub::DeviceReduce`, tuned per architecture. CuPy can route its reductions through CUB (see its `CUPY_ACCELERATORS` setting).
- **Cooperative groups**, CUDA's API for naming groups of threads explicitly, has `cooperative_groups::reduce(tile, value, cooperative_groups::plus<int>())` since CUDA 11, which compiles to the same shuffles.
- On compute capability 8.0 and newer, `__reduce_add_sync(mask, value)` sums an unsigned or int value across a warp in a single instruction. The reference card, at 7.5, does not have it.

All of them are the same three ideas you wrote by hand: add alone in registers first, combine within a warp by shuffles, and combine across warps through shared memory and across blocks through atomics or a second pass.
