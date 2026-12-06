# Debugging Guide

Every symptom below was produced by running that exact bug against this lab on the reference card, twice.

**Every tree check and everything after it is `False`, and stderr says `cudaErrorIllegalAddress`.** Your tree loop is missing `if (tid < s)`, so all 256 threads add `sdata[tid + s]`, and at $s = 128$ thread 255 reads word 383 of a 256-word shared array. The same fault comes from an interleaved loop written as `if (tid % s == 0)` instead of `% (2 * s)`. Out-of-range *shared* memory is reported as an illegal address, just like global memory, and it breaks the CUDA context, so the atomic checks that ran before it are the only ones left passing. Fix the first error on stderr; the rest follow.

**Only `tree sum exact across many blocks` is `False`.** A missing `__syncthreads()`, either inside the loop or between the load and the loop. Both versions fail only here: with one block the race never showed in our runs, and with 4,097 blocks competing for the SMs it showed every time. Removing a barrier is never "probably fine"; it is a race that has not bitten yet.

**`tree sum exact for n under one block` and `tree sum ignores values past n` are `False`; the many-block check passes.** The load has no bounds check: `sdata[tid] = x[i];`. Threads past $n$ add whatever lies after the array, and small $n$ has the most such threads. Load `(i < n) ? x[i] : 0`.

**`tree sum exact across many blocks` and `tree sum ignores values past n` are `False`, and the under-one-block check passes.** Three different bugs give exactly this pair:

- `if (i < n) sdata[tid] = x[i];` with no `else`. Slots past $n$ keep whatever the previous block on that SM left in shared memory, which is a partial sum, not zero. Shared memory is not initialized when a block starts.
- `if (i >= n) return;` before the load. The returned threads never reach the barriers (the Programming Guide calls that undefined; here it did not hang) and never write their slots, so the same stale values get added.
- The block combine is `*out += sdata[0];` or `*out = sdata[0];` instead of `atomicAdd`. That is the race from the top of the task page, one level up: blocks overwrite each other's totals. The under-one-block sizes have one block and nothing to race with.

**The three tree checks are `False` and everything else passes.** The loop runs upward, `for (s = 1; s < blockDim.x; s <<= 1)`, with sequential addressing. At $s = 1$ only thread 0 adds, so almost nothing is combined. Sequential addressing starts at `blockDim.x / 2` and halves.

**`warp shuffle leaves the warp's total in lane 0: False`, and so is every check after it.** The offsets are wrong. Starting at 32 (`offset = 32`) makes every lane's source out of range, so every lane adds itself and lane 0 ends with twice the sum. Starting at 8 sums only lanes 0–15. Stopping at `offset > 1` misses the last step. All three fail the same 7 checks, because `block_reduce_sum` and the grid-stride kernel build on the warp sum.

**You wrote the offsets upward, 1, 2, 4, 8, 16, and everything passes.** That is correct, not luck: lane 0 still ends with the full sum (after offset 1 it holds $x_0 + x_1$, after offset 2 lanes 0–3's sum, and so on). Only the upper lanes' partial values differ, and nothing reads them.

**The tree-plus-shuffle, all three grid-stride checks and the float check are `False` (6 lines), but the plain tree passes.** `block_reduce_sum` is combining its last 64 values wrongly. Three versions do it: calling `warp_reduce_sum(sdata[tid])` without adding `sdata[tid + 32]` (half the values lost); running the shared-memory loop all the way to $s = 1$ and then shuffling anyway (values counted twice); or looping while `s >= 32` instead of `s > 32` (one round too many before the `+ 32` fold, again double counting).

**`tree + shuffle sum exact` and the float check are `False`.** `block_reduce_sum` has no `__syncthreads()` between `sdata[tid] = v` and the first read of `sdata[tid + s]`.

**`tree + shuffle sum exact` and `tree + shuffle sum ignores values past n` are `False`.** The kernel passes `x[i]` to `block_reduce_sum` without the `i < n` guard. (That kernel is provided, so you would only see this if you edited it.)

**All three grid-stride checks and the float check are `False`.** The stride is `blockDim.x` instead of `blockDim.x * gridDim.x`, so the blocks' loops overlap and elements are counted by several blocks. Or every thread does the `atomicAdd` instead of only thread 0: only thread 0's `block_reduce_sum` result is the block total; lanes 1–31 of warp 0 return partial sums, which get added too.

**`grid-stride sum exact with more blocks than needed`, `grid-stride sum ignores values past n` and the float check are `False`, but `with only 3 blocks` passes.** The block combine is `*out += sum` without `atomicAdd`. With 3 blocks each summing a third of a million elements, the blocks finished far enough apart that no update was lost in either run. With 64 or 2 blocks each summing a handful, they finish together and overwrite each other. A test that passes on a race means only that the timing was kind.

**Only the float check is `False`.** Inside the template the accumulator is `int sum = 0;` instead of `T sum = 0;`. For `int` data nothing changes; for floats in $[0, 1)$ each `sum += x[i]` converts back to `int` and truncates, and the result is 0.

**Every check after some point is `False`, with CUDA errors on stderr.** A kernel faulted and broke the context. Only the first error on stderr is real.

# Habits Worth Keeping

- **Pad with the identity, never skip.** Threads without data still take part in every barrier and every shuffle; they contribute 0 to a sum, $-\infty$ to a max, 1 to a product.
- **Barriers go where every thread reaches them.** Never inside `if (tid < s)`, never after an early `return`.
- **Test cooperation at scale.** Races between warps and between blocks rarely show with one small block. Always include a size with thousands of blocks.
- **Check integer versions exactly.** If the int sum is exact, the float version's only error is rounding, and a tolerance is justified. Testing only floats with a loose tolerance hides lost elements.
- **Do the work alone first.** Before reaching for shared memory or atomics, ask how much each thread can do in registers.

# What to Say in an Interview

> "A reduction is O(n) work in O(log n) steps. On a GPU I'd have each thread accumulate many elements with a grid-stride loop, reduce within each warp using shuffles, combine warps through shared memory with one barrier, and combine blocks with one atomic per block, or a second pass if I need a deterministic float result. Done that way it runs at memory bandwidth, like a copy. The things to get right are padding the tail with the identity, making sure every thread reaches every barrier, and remembering that a float sum's last bits depend on the order."

# Further Reading

- Mark Harris, *Optimizing Parallel Reduction in CUDA* (NVIDIA, 2007): the seven-kernel progression, still the clearest account. Read kernels 5–7's warp unrolling with the caveat in the Theory tab.
- Justin Luitjens, "Faster Parallel Reductions on Kepler" (NVIDIA Technical Blog, 2014): the warp-shuffle version.
- Yuan Lin and Vinod Grover, "Using CUDA Warp-Level Primitives" (NVIDIA Technical Blog, 2018): why the `_sync` intrinsics and masks exist, and what broke in warp-synchronous code after Volta.
- NVIDIA, *CUDA C++ Programming Guide*: "Warp Shuffle Functions" and "Atomic Functions".
- Nicholas Higham, *Accuracy and Stability of Numerical Algorithms*, 2nd ed. (SIAM, 2002), chapter 4, "Summation": the error bounds in the Theory tab, done properly.
