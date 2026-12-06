# Debugging Guide

Every symptom below was produced by running that exact bug against this lab on the reference card, twice.

**Only `stable on logits near +1000 and -1000` and `correct on 4096 short rows near -1000` are `False`.** The max is not doing its job, and on ordinary logits you cannot tell, because softmax does not care what constant you subtract as long as nothing overflows or underflows. Three bugs produced exactly this pair:

- No max subtraction at all: `expf(xr[j])` in the sum and the write.
- Each thread's running max starts at `0.0f` instead of $-\infty$. On a row near $-1000$ the "max" comes out as 0, every $e^{x - 0}$ underflows to 0, and $0/0$ is NaN.
- In `block_max`, the lanes past the 8 partials take `0.0f` instead of `NEG_INF`. Same effect: 0 wins every comparison against $-1000$. The identity of max is $-\infty$, not 0.

**Every check except `every row sums to 1` is `False`.** The first barrier in `block_max` is missing, the one between writing `scratch[warp]` and reading the partials, so warps read slots that other warps have not written yet and end up with different values of $m$. The rows still sum to 1 because each thread uses the same wrong $m$ in its share of the sum and in its writes, so the outputs add up to $s/s$; only the individual values are wrong. The same five checks fail, for the same reason, if only warp 0 reduces the partials (`if (warp == 0) ...`): the other warps keep their own warp's max.

**All six checks are `False`.** Several different bugs:

- The second stage of `block_sum` uses `__shfl_down_sync` instead of the butterfly. Only lane 0 of each warp ends with the block total; every other thread divides by a partial sum.
- `warp_max` and `warp_sum` both use `__shfl_down_sync`. Stage one still works (only lane 0's value is stored), but stage two no longer broadcasts, as above.
- The write loop runs `j <= cols`. Each row writes one element past its end, into the first element of the next row, where it races with that row's own write; the last row writes into the guard.
- The row pointer is `x + blockIdx.x * blockDim.x` instead of `* cols`. Blocks read the wrong rows, and for rows longer than 256 they overlap; for large matrices the last blocks run past the end of the buffer and stderr shows `cudaErrorIllegalAddress`.

**Only `reads and writes nothing past the end of the matrix` and `correct on 4096 short rows near -1000` are `False`.** The first sweep assumes the row is at least as long as the block: `float m = xr[threadIdx.x];` and then the loop from `threadIdx.x + blockDim.x`. For short rows, threads past `cols` read the next row's elements into the max, which softmax forgives, but in the last row they read past the end of the matrix, where the bounds check has put $10^{30}$. Start from `NEG_INF` and let the loop condition decide who reads.

**`unfused DRAM bytes per element` prints the wrong number, and every check passes.** Walk through `softmax_unfused` one CuPy operation at a time; `cp.exp(x - m)` is two kernels, the subtraction and the exponential, and each writes a full-size array. Those printed integers are graded too.

**Everything passes, but you deleted the last `__syncthreads()` in `block_max` or `block_sum`.** Not detected, and the only item on this list where that is true. The task page explains the race: without that barrier, a fast warp can overwrite a `scratch` slot during the *next* reduction while a slow warp is still reading it for this one. On the reference card it never happened on its own, in more than 39 million row-blocks, including 65,536-row runs with 1 and with 40 columns repeated 300 times. It happened immediately once warp 0 was made late: with `if (warp == 0) __nanosleep(20000);` after the middle barrier and no final barrier, 5 of the 6 checks failed; with the final barrier and the same delay, all passed. Keep the barrier. Whether a race fires depends on scheduling, which changes with the GPU, the driver, the compiler and whatever else is running.

**You used `__expf` instead of `expf`, and everything passes.** Correct, not lucky: the fast exponential is less accurate for large arguments, but every argument here is $x_j - m \le 0$ and at most a few tens below it, and the result stays inside the $10^{-5}$ tolerance. It is what `-use_fast_math` would have done anyway.

**Every check after some point is `False`, with CUDA errors on stderr.** A kernel faulted and broke the context. Only the first error on stderr is real.

# Habits Worth Keeping

- **Subtract the max, always.** It costs one reduction and removes a whole class of NaN. Every library softmax does it; so should every one you write.
- **Know each reduction's identity.** 0 for a sum, $-\infty$ for a max, and the identity is what threads with no data contribute, not 0 by habit.
- **Broadcast deliberately.** Decide which threads need the result. If all of them do, use a butterfly or a shared-memory broadcast, and check a thread other than 0.
- **Count bytes per kernel before fusing.** The fused speedup is the ratio of those counts only while the fused kernel's working set stays on chip. Measure at several shapes, especially large ones.
- **Barrier before reusing shared memory**, even when no test catches its absence.

# What to Say in an Interview

> "Softmax is memory-bound, so the win is fusion: the unfused version is about five kernels and 32 bytes of DRAM traffic per element, the fused one is one kernel and 8 bytes. I'd give each row to a block, or to a warp for short rows, do a block-wide max, then a block-wide sum of exp(x minus max), then write, with the reductions done by warp shuffles and a small shared-memory stage that broadcasts the result. Subtracting the max is for stability, since exp overflows float32 past about 88. For very long rows I'd use the online recurrence, a running max and a rescaled running sum in one pass, which is the same trick FlashAttention uses to avoid materializing the attention matrix."

# Further Reading

- Maxim Milakov and Natalia Gimelshein, "Online normalizer calculation for softmax" (arXiv:1805.02867, 2018): the one-pass recurrence, in four pages.
- Tri Dao, Daniel Y. Fu, Stefano Ermon, Atri Rudra and Christopher Ré, "FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness" (NeurIPS 2022), and Tri Dao, "FlashAttention-2" (2023).
- Triton documentation, tutorial "Fused Softmax": the same kernel in Triton, with its own benchmark against unfused PyTorch.
- NVIDIA, *CUDA C++ Programming Guide*: "Warp Shuffle Functions", and the appendix on mathematical functions for the accuracy of `expf` and `__expf`.
- In this platform: the model-optimization track, module "Online softmax attention", which builds the online recurrence into tiled attention.
