# Parallel Reduction: Adding Up an Array

Everything you have written so far has been *embarrassingly parallel*: element $i$ of the output depends only on element $i$ of the input, so every thread goes about its business without knowing the others exist. Much of deep learning is not like that. A vector norm, the denominator of a softmax, a loss averaged over a batch, the mean and variance inside a layer norm: each collapses many numbers into one. That operation is a **reduction**, and it is the first pattern in this course where threads have to cooperate.

A reduction looks trivial on a CPU, `for x in xs: total += x`, and it is instructive on a GPU precisely because the trivial version is wrong. This module builds a correct sum four ways, each fixing the previous one's bottleneck, and ends at the card's read bandwidth. On the way you meet the three tools every cooperative kernel uses: **atomics**, **shared memory with barriers**, and **warp shuffles**.

## Why threads cannot all add into one variable

The obvious first attempt gives each thread one element and has it add that element into a single total in global memory:

```cuda
if (i < n) *out += x[i];      // wrong
```

`*out += x[i]` is not one operation. It compiles to three: load the current total into a register, add, store the register back. Two threads that interleave those steps both load the same old total, both add their own element, and both store; the second store overwrites the first, and one addition is lost. This is a **race**: the result depends on the timing of operations that nothing orders.

How much is lost? On the reference RTX 2070 SUPER, summing $2^{24}$ ones (16.7 million) with this kernel returned 479, 482 and 485 in three runs. Summing 1,000 ones returned exactly 1, every time.

Before opening it: why would 1,000 ones sum to exactly 1?

> **Answer:** A warp executes one instruction for all 32 of its threads at once, so the 32 loads of `*out` in a warp are a single instruction and all 32 threads see the same old value. At most one increment per warp can survive. With 1,000 elements there are only 4 blocks (32 warps), all launched at the same moment on different parts of the chip, and a load from global memory takes a few hundred nanoseconds to come back (module 1), far longer than it takes all 32 warps to issue theirs. Every warp loads `*out` while it is still 0, every thread stores 1, and 1 is the answer. With 16.7 million elements the warps are spread out in time, so a few hundred stores happen to land between other warps' loads, and the total creeps up to about 480, still short by a factor of 35,000.

Nothing crashed, nothing warned, and small tests "almost" worked. That is what a race looks like.

## Variant 1: atomics

An **atomic** operation is a read-modify-write that the hardware performs as one indivisible step: no other thread can see or change the location between the read and the write. For global memory it is carried out at the L2 cache, next to the data, rather than in the thread's registers. CUDA's is

```cuda
int old = atomicAdd(address, value);    // *address += value, indivisibly; returns the old value
```

Replace the racy line with `atomicAdd(out, x[i])` and the sum is correct for any $n$. That is TODO 1, and it is two lines.

What does it cost? Every atomic in the grid targets the same 4-byte address, so the L2 has to apply them one after another. Predict the bandwidth before reading on: if the L2 can apply about one atomic per clock, at roughly 1.8 GHz, how many GB/s of int32 can this kernel sum?

> **Answer:** One 4-byte element per atomic, about $1.8 \times 10^9$ atomics per second, is about 7 GB/s: some fifty times below the card's read bandwidth.

Now the surprise. On the reference card, your two-line kernel sums int32 at about **150–195 GB/s**, not 7. The lab also times a copy of the same kernel whose address is `out + threadIdx.x * zero`, with `zero` passed in as 0 at run time. It adds into exactly the same location, and it runs at **7 GB/s**. The difference is the compiler. When it can prove that every thread in a warp targets the *same* address with an integer add, it rewrites the 32 atomics as one: the warp sums its 32 values among its own lanes, and a single lane issues one `atomicAdd` of the total. (NVIDIA calls this *warp aggregation*; its "warp-aggregated atomics" Pro Tip notes that the compiler now does it automatically in many cases, and the 25-fold gap says it happened here. When the address comes from a run-time value the compiler cannot prove it uniform, and on this toolchain it did not merge a `float` `atomicAdd` at all: that version measured 2.5 GB/s.) In other words, the fast version of variant 1 is secretly a warp-level reduction plus one atomic per warp. The rest of this module writes that idea out explicitly, and takes it further.

> **Key idea:** Atomics are cheap when contention is low and ruinous when it is high. One atomic per *block* is free; one atomic per *element*, all on one address, serializes the whole GPU through one L2 location. The fix is always the same: reduce locally first, then publish one value.

## Variant 2: a tree in shared memory

The threads of a block can cooperate through **shared memory**, the on-chip scratchpad from module 6: a `__shared__` array is visible to every thread of the block, and `__syncthreads()` is a barrier that no thread passes until every thread of the block has reached it, so writes made before it are visible to reads after it.

The plan: each of the block's $B = 256$ threads copies one element into `sdata[tid]` (where `tid` is `threadIdx.x`). Then the block adds pairs, in rounds. In the first round, threads 0–127 each add the element 128 places above them into their own slot; now the first 128 slots hold the block's total between them. In the next round threads 0–63 add the slot 64 above them, and so on, until thread 0's slot holds the sum of all 256. Each round must finish before the next reads its results, so each round ends with `__syncthreads()`.

```cuda
for (int s = blockDim.x / 2; s > 0; s >>= 1) {
    if (tid < s) sdata[tid] += sdata[tid + s];
    __syncthreads();
}
```

This layout is called **sequential addressing**: in every round the live threads are a contiguous run $0, 1, \dots, s-1$, reading a contiguous run $s, \dots, 2s-1$.

![Eight shared-memory slots holding 3, 1, 7, 0, 4, 1, 6, 3 are reduced in three rounds. At s = 4, threads 0 to 3 each add the slot four above them, giving 7, 2, 13, 3 in the first four slots. At s = 2, threads 0 and 1 add the slot two above, giving 20 and 5. At s = 1, thread 0 adds slot 1 to slot 0, giving 25. Slots that are no longer read are drawn dashed.](/courses/gpu-cuda-fundamentals/08-reduction-tree.svg)

How many rounds, and how many additions in total, for a block of $B$ values ($B$ a power of two)?

> **Derivation (steps and work):** Each round halves the number of partial sums: $B \to B/2 \to \dots \to 1$. Going from $B = 2^k$ to $1$ takes $k = \log_2 B$ halvings, so 8 rounds for 256 values and 10 for 1,024. For the additions, notice that every addition turns two partial sums into one, reducing the count of partial sums by exactly one. Going from $B$ partial sums to 1 therefore takes exactly $B - 1$ additions, whatever the order: $128 + 64 + \dots + 1 = 255$ for $B = 256$. That is the same number a serial loop does. The tree does no extra work; it only rearranges the additions so that each round's are independent and can run at once.

So a tree reduction is $O(n)$ work in $O(\log n)$ rounds: parallelism without waste. TODOs 6 and 7 ask you to encode those two counts.

Three details make the kernel correct rather than nearly correct.

- **Pad the tail with zero.** The last block usually has threads with $i \ge n$. They still take part in the tree, because the tree needs every slot filled and every thread at every barrier. So each thread loads `(i < n) ? x[i] : 0`. Zero is the *identity* of addition: it changes nothing. (For a max reduction the identity is $-\infty$, which module 9 uses.)
- **Every thread reaches every barrier.** `__syncthreads()` sits outside the `if (tid < s)`, so threads with nothing to add still wait. A barrier that only some threads of the block reach is undefined behaviour; the CUDA Programming Guide warns that it may hang or silently produce wrong results.
- **Combine the blocks.** Each block ends with its total in `sdata[0]`, and there are $\lceil n / 256 \rceil$ blocks, which run in any order. Thread 0 of each block does `atomicAdd(out, sdata[0])`: one atomic per 256 elements, which is too few to contend. The alternative is a second pass: each block writes its total to `partials[blockIdx.x]`, and a second launch reduces the partials. That costs a launch and a small array, but gives the same answer on every run for floats; the Theory tab compares them.

Why sequential addressing, when the more obvious tree has thread $t$ add slot $t + s$ into slot $t$ only for even $t$, then multiples of 4, and so on (*interleaved addressing*)? Because in the interleaved version the live threads are scattered across every warp, so every warp runs the `if` with most of its lanes idle, and the scattered slots collide in shared memory's banks (module 6). With sequential addressing, whole warps drop out together and the slots touched are consecutive. On the reference card the two interleaved variants run at 80 and 105 GB/s against sequential addressing's 110–130. The Theory tab derives both penalties.

## Variant 3: finishing inside one warp

Look at the last five rounds of the tree: $s = 16, 8, 4, 2, 1$. Every live thread is in warp 0, and yet each round still pays a block-wide barrier, which makes all eight warps wait for warp 0. There is a better tool for work that lives inside one warp.

A **warp shuffle** lets the 32 threads of a warp read each other's registers directly, with no shared memory and no barrier:

```cuda
v += __shfl_down_sync(0xffffffff, v, offset);   // v of lane (my lane + offset)
```

`__shfl_down_sync(mask, v, offset)` returns the value of `v` held by the lane `offset` places above the caller. The **mask** names the lanes that take part; `0xffffffff` (all 32 bits set) means all of them, and every lane named must execute the call. (The `_sync` suffix exists because since the Volta generation, the lanes of a warp are not guaranteed to be at the same instruction, so the shuffle itself synchronizes the lanes it names.) A lane whose source would be past lane 31 gets its own value back. The shuffle *is* the synchronization, so no `__syncthreads()` is needed.

Five shuffles at offsets 16, 8, 4, 2, 1 sum a warp. Before opening it: after the offset-16 step, what does lane 3 hold? After all five, why does lane 0 hold the whole warp's sum?

> **Answer:** After offset 16, lane $k$ holds $x_k + x_{k+16}$ for $k < 16$, so lane 3 holds $x_3 + x_{19}$, and lanes 0–15 between them hold all 32 values, two each. After offset 8, lanes 0–7 hold four values each ($x_k + x_{k+8} + x_{k+16} + x_{k+24}$), still covering all 32. Each step halves the number of lanes needed to cover everything, exactly like the tree, so after offsets 4, 2 and 1, lane 0 alone covers all 32. The other lanes hold partial sums (and the top lanes have added their own value to themselves), which is why only lane 0's result is used.

That is `warp_reduce_sum`, TODO 3. TODO 4, `block_reduce_sum`, runs the shared-memory tree only while more than 64 values remain (two rounds for a 256-thread block), then lets warp 0 fold the last 64 into 32 registers, `sdata[tid] + sdata[tid + 32]`, and shuffle. The tree's eight per-round barriers become two.

## Variant 4: many elements per thread

Variants 2 and 3 still give each thread a single element, so the whole machinery (the load, the tree, the barriers, the atomic) is paid once per 256 elements. The last step is to make each thread do most of the work alone first. With a grid-stride loop (module 2), each thread walks the array one grid-width at a time and adds everything it visits into a register; only then does the block reduce its 256 register totals and publish one atomic.

How big should the grid be? Just big enough to fill the machine: the SMs times the blocks each can hold. The lab uses `resident_grid()`, $40 \times (1024 / 256) = 160$ blocks on the reference card, so each thread sums about 1,600 elements before it cooperates with anyone. This is TODO 5, `grid_stride_sum`, written once as a C++ template so the same code sums `int` and `float`.

> **Intuition:** Cooperation is overhead. The cheapest addition on a GPU is one a thread does alone in a register, with no barrier, no shuffle and no atomic. A good reduction does nearly all of its additions that way and cooperates only to combine the 40,960 register totals (160 blocks of 256 threads) at the end.

## Integers add exactly; floats do not

The lab checks integer sums **exactly**: integer addition is associative, so every order gives the same answer, and "close" would hide real bugs. Float addition is not associative, because each addition rounds its result to the nearest representable float. In float32, numbers near $10^8$ are spaced 8 apart, so:

$$
(10^8 + 1) - 10^8 = 0, \qquad (10^8 - 10^8) + 1 = 1.
$$

The 1 is lost in the first order because $10^8 + 1$ rounds back to $10^8$. A parallel sum adds in a different order from a serial one, so its last bits differ, and with atomics the order of the per-block additions changes from run to run. On the reference card, 20 runs of the float grid-stride sum over $2^{24}$ values in $[0, 1)$ gave 7 or 8 distinct answers, spread over about 3.5 (the float32 spacing there is 0.5), each within $3.7 \times 10^{-7}$ relative of the exact float64 sum. For comparison, numpy's own float32 `sum`, which adds pairwise in a fixed order, was off by 0.09, and a plain left-to-right float32 loop was off by 323. None of these is "the" answer; all are roundings of it, and a longer chain of sequential additions accumulates more error. The float check therefore compares with a tolerance, derived from the length of the longest chain of additions in your kernel (the Theory tab has the bound).

## What to implement

Seven TODOs. A good order is 1, 6, 7, 2, 3, 4, 5.

1. **`reduce_atomic`**: bounds check, then `atomicAdd(out, x[i])`.
2. **`reduce_tree`**: load with zero padding, the sequential-addressing loop with a barrier per round, one `atomicAdd` per block.
3. **`warp_reduce_sum`**: five `__shfl_down_sync` steps.
4. **`block_reduce_sum`**: the tree down to 64 values, then warp 0 shuffles.
5. **`grid_stride_sum`**: grid-stride accumulation into a register, `block_reduce_sum`, one atomic per block.
6. **`tree_steps(block)`**: rounds of the tree, in integer arithmetic.
7. **`tree_additions(block)`**: additions of the tree.

The starter compiles and runs as it is, printing `False` or "not implemented" everywhere.

**What the checks pin.** The integer sums use signed values in $[-1000, 1000]$ at awkward sizes: $n = 1$ (one live thread in a block of 256), 31 and 33 (either side of a warp), 200 (under one block), 1,000 (a partial last block) and $2^{20} + 7$ (4,097 blocks, the last with 7 live threads). The many-block sizes are where a missing barrier or a non-atomic block combine shows up, since one block alone on the GPU rarely races. Three checks hand a kernel a view of the first 1,000 elements of a longer buffer whose tail holds 7s, so reading past $n$ changes the answer. The warp check sums one warp of distinct values (powers of two, then $1000 + $ lane), so a lane counted twice or skipped is visible. The grid-stride kernel is run with 3 blocks for a million elements and 64 blocks for 1,000, the two ways a grid-stride loop can be wrong. The float check uses a fixed 64-block grid so its tolerance is the same on every GPU.

## Timing it: predict first

stderr times the four variants on 67 million int32 (256 MB), with CuPy's own `cp.sum` and a read-only pass (each element loaded once, nothing else) as the ceiling. Before running, rank the variants and guess each one's bandwidth as a fraction of the read-only pass.

What the reference card printed, across three runs (it is a noisy measurement; compare ratios):

| Variant | GB/s read |
|---|---|
| 1. atomic per element (compiler-merged) | 145–195 |
| 1'. same, no warp merging | 6–7 |
| 2. shared-memory tree | 110–130 |
| 3. tree + warp shuffle | 170–210 |
| 4. grid-stride, 160 blocks | 320–410 |
| `cp.sum` | 310–400 |
| read-only pass | 350–410 |

![Horizontal bars of the measured read bandwidth of ten ways to sum 67 million int32 on the reference card: float atomics 2.5 GB/s and unmerged int atomics 7.4; interleaved trees 80 and 105; the sequential tree 132; compiler-merged int atomics 180; tree plus warp shuffle 209; grid-stride plus shuffle 409; cp.sum 401; and the read-only pass 411, against a dashed line at the 448 GB/s DRAM spec.](/courses/gpu-cuda-fundamentals/08-reduction-variants.svg)

The grid-stride variant reads as fast as a kernel that does nothing but read. The additions, the tree, the shuffles and 160 atomics cost nothing measurable: the reduction has become a memory-bound kernel, which is all a sum ever needed to be. The read-only pass itself sits at or a little above a plain copy (340–390 GB/s on this card, depending on the session); a stream of pure reads never pays the bus turnaround between reading and writing that module 1 listed among the reasons a copy falls short of 448.

Last, stderr runs the float sum 20 times on the same data and counts the distinct answers. Expect more than one.
