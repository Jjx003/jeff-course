# A Fused, Stable Softmax

Softmax turns a row of arbitrary real numbers (**logits**) into a probability distribution. It sits at the end of every classifier, and inside every attention layer, where it runs over each row of a score matrix with as many columns as the sequence is long. For a row $x_1, \dots, x_C$ of $C$ columns,

$$
y_j = \frac{e^{x_j}}{\sum_{k=1}^{C} e^{x_k}}.
$$

Per element that is one exponential, a share of one sum, and one division: a handful of operations for the 8 bytes each element must at least move (read 4, write 4), which is far below module 1's ridge point of 20 FLOP per byte. Softmax is memory-bound, so its speed is decided by how many bytes cross the DRAM bus. This module counts those bytes for the obvious implementation and for a **fused** one, predicts the speedup, and then you write the fused kernel and measure it. Along the way the naive formula turns out to produce NaN on perfectly ordinary inputs, and the fix leads straight to the idea behind FlashAttention.

## The version that does not overflow

The largest float32 is about $3.4 \times 10^{38}$, and $e^x$ exceeds it once $x > \ln(3.4 \times 10^{38}) \approx 88.7$. Logits that large are unusual but not rare (an unscaled attention score, a confident classifier late in training), and one is enough. In float32 numpy:

- logits $[1000, 1001, 1002]$: every $e^{x}$ is `inf`, and $\infty / \infty$ is NaN, so the output is `[nan nan nan]`;
- logits $[-1000, -1001, -1002]$: every $e^{x}$ underflows to 0, and $0/0$ is NaN again.

The fix costs one extra pass. Softmax does not change if you subtract the same constant $c$ from every logit in a row.

Before opening it: show that, then say why $c = \max_k x_k$ is the choice that removes both failures.

> **Derivation (shift invariance):** $\dfrac{e^{x_j - c}}{\sum_k e^{x_k - c}} = \dfrac{e^{-c}\, e^{x_j}}{e^{-c} \sum_k e^{x_k}} = \dfrac{e^{x_j}}{\sum_k e^{x_k}}$: the factor $e^{-c}$ cancels. With $c = m = \max_k x_k$, every exponent $x_j - m$ is at most 0, so every term is at most 1 and nothing overflows. And the largest logit contributes $e^{0} = 1$ exactly, so the sum is at least 1: it can never underflow to 0, and the division is always safe. For $[1000, 1001, 1002]$ this gives $[0.090, 0.245, 0.665]$.

So the stable softmax needs the row maximum $m$ before it can compute a single exponential, then the row sum $s = \sum_k e^{x_k - m}$ before it can write a single output. Two reductions per row, in order, then the elementwise write.

## Counting the bytes

Written with CuPy array operations, the stable softmax is three lines:

```python
m = x.max(axis=1, keepdims=True)
e = cp.exp(x - m)
y = e / e.sum(axis=1, keepdims=True)
```

Each array operation is a separate kernel, and a kernel's inputs come from DRAM and its outputs go back to DRAM: nothing stays on chip between launches. The per-row vectors (`m` and the row sums) are one float per row, negligible next to the matrix.

Count the full-size DRAM traffic per matrix element, kernel by kernel, before opening this. (`cp.exp(x - m)` is two kernels.)

> **Answer:** `x.max` reads $x$: 4 bytes. `x - m` reads $x$ and writes a temporary: 8. `cp.exp` reads the temporary and writes $e$: 8. `e.sum` reads $e$: 4. `e / s` reads $e$ and writes $y$: 8. Total $4 + 8 + 8 + 4 + 8 = 32$ bytes per element, eight full-size float trips.

A single kernel can do the same job moving 8 bytes per element: read the row once, write the result once, and keep everything in between on chip. If both versions run at full bandwidth, the fused one should be $32 / 8 = 4$ times faster. That is the whole case for **fusion**: combining a chain of operations into one kernel so the intermediate arrays never touch DRAM. TODOs 4 and 5 ask you to encode the two counts.

![Top: the unfused softmax as five kernels in a row, x.max (read 4 bytes), x minus m (read 4, write 4), exp (read 4, write 4), sum (read 4) and divide (read 4, write 4), each with an arrow down to a DRAM bar, totalling 32 bytes per element. Bottom: the fused kernel softmax_rows, reading 4 bytes per element from DRAM and writing 4 back, 8 bytes per element, with the row staying in cache between its sweeps.](/courses/gpu-cuda-fundamentals/09-softmax-traffic.svg)

## One block per row

The fused kernel gives each row to one block: block `blockIdx.x` owns row `blockIdx.x`, and the grid has one block per row. The row can be shorter or longer than the block's 256 threads, and its length need not be a multiple of anything, so each thread strides along the row:

```cuda
for (int j = threadIdx.x; j < cols; j += blockDim.x) { ... xr[j] ... }
```

where `xr = x + (size_t)blockIdx.x * cols` points at the row. (The `size_t` keeps `rows * cols` from overflowing a 32-bit `int` on large matrices.) Consecutive threads read consecutive elements on every trip, so the loads are coalesced (module 5). A thread whose `threadIdx.x` is already past `cols` never enters the loop, and simply contributes the identity to each reduction.

The kernel makes three sweeps over its row: a running max, then a running sum of $e^{x_j - m}$, then the writes. Sweeps two and three read the row again. The bet is that a row read moments ago is still in on-chip cache (a row of 1,000 floats is 4 KB), so DRAM sees each element read once. Hold on to that assumption: the measurements test it.

## Block reductions that every thread can see

Between the sweeps the block needs two reductions, and module 8's `block_reduce_sum` is not quite enough: it left the total in thread 0 alone, while here *every* thread needs $m$ for its exponentials and $s$ for its divisions. Two changes deliver the answer everywhere.

**A butterfly shuffle.** `__shfl_xor_sync(mask, v, offset)` returns the value of `v` from lane `lane ^ offset` (bitwise exclusive-or of the lane number with the offset). For offset 16 it pairs lane 0 with 16, 1 with 17, and so on; for offset 1 it pairs 0 with 1, 2 with 3. Unlike `__shfl_down_sync`, every lane gets a partner inside the warp.

Before opening it: after the offsets 16, 8, 4, 2, 1, why does *every* lane hold the sum of all 32 values?

> **Answer:** After offset 16, lanes $L$ and $L \oplus 16$ both hold $v_L + v_{L \oplus 16}$: each lane has seen a group of 2 lanes. After offset 8, each lane adds its partner's group, which differs from its own in bit 3, so it has seen a group of 4, and both partners hold the same total. Each step flips one more bit of the lane number and doubles the group, so after five steps every lane has seen all $2^5 = 32$ lanes, and they all hold the same total. (For a max, replace the addition by `fmaxf`: the argument is identical, because max is also associative and commutative.)

**Every warp finishes the job.** The block version runs in four steps:

1. Each warp reduces its own 32 values with butterfly shuffles.
2. Lane 0 of each warp writes the warp's result to `scratch[warp]`, a small `__shared__` array; then `__syncthreads()`.
3. *Every* warp loads the 8 partials into its first 8 lanes (the other 24 lanes take the identity: 0 for a sum, $-\infty$ for a max) and runs the butterfly again. Now every thread of the block holds the block's answer, with no second trip through shared memory to broadcast it.
4. `__syncthreads()` again before returning.

The last barrier looks redundant, and it is the subtle one. The kernel calls `block_max` and then `block_sum` with the *same* `scratch` array. Without the final barrier, a warp that finishes step 3 of the max early can run through its whole sum sweep and write its sum partial into `scratch[warp]` while a slower warp is still reading that slot for the max.

> **Pitfall:** On the reference card, deleting that barrier passed every check, including one built to provoke it, across more than 39 million row-blocks. It is still a bug: nothing in the programming model makes the slow warp read in time. Injecting a 20 µs delay into warp 0 after the middle barrier (a stand-in for a warp that happens to be descheduled) made 5 of the 6 checks fail without the final barrier, and none with it. A test can show a race exists; no test can show it is absent. Reason about barriers, then test.

## How close is close enough?

The checks compare your output with a float64 numpy softmax at relative tolerance $10^{-5}$. The budget: CUDA's `expf` is accurate to 2 units in the last place (the Programming Guide's math-function accuracy table), about $2.4 \times 10^{-7}$ relative. Its argument $x_j - m$ is itself rounded, by up to $2^{-24} |x_j - m|$ in absolute terms, which becomes the same relative error after the exponential: about $2.4 \times 10^{-6}$ for a gap of 40 between an element and its row max. The row sum adds a few more roundings. Everything together stays well under $10^{-5}$, while a real mistake (a lost element, a wrong max in the wrong place, a missing normalization) is far outside it. An absolute floor of $10^{-12}$ keeps the comparison meaningful for tiny probabilities.

## What to implement

Five TODOs in `SRC` and two in Python.

1. **`warp_max`, `warp_sum`** (1a, 1b): five butterfly steps each.
2. **`block_max`, `block_sum`** (2a, 2b): the four steps above, with the right identity, and both barriers.
3. **`softmax_rows`**: declare the `scratch` array, find the row, and make the three sweeps with a block reduction after each of the first two.
4. **`unfused_bytes_per_element()`** and 5. **`fused_bytes_per_element()`**: the two counts.

The starter compiles and runs as it is, printing `False` or "not implemented" everywhere.

**What the checks pin.**

- *Tiny shapes*: $1 \times 1$ (one thread has an element and 255 have none; the answer must be exactly 1), $3 \times 7$ (rows far shorter than a warp), $5 \times 256$ (exactly one element per thread) and $2 \times 300$ (44 threads with two elements, the rest with one).
- *Larger shapes*: $257 \times 1000$ and $64 \times 4097$, rows that are not multiples of 256 and a row count that is not a multiple of anything.
- *Rows sum to 1* within $10^{-5}$.
- *Large logits*: alternate rows shifted by $+1000$ and $-1000$. The naive formula gives NaN on both kinds.
- *Bounds*: the matrix is the front of longer buffers. After the input matrix comes $10^{30}$, so a kernel that reads past the last row takes $10^{30}$ as that row's max and every exponential underflows; after the output matrix comes NaN, which must survive.
- *Short rows near $-1000$*: 4,096 rows of 33 columns, run 20 times. Short rows leave most threads with no element, which is where identity mistakes show, and the very negative values make any stray 0 in the max produce NaN.

## Timing it: predict first

stderr times the unfused CuPy version against your kernel on a 64 MB matrix at four row lengths, reporting "GB/s" as 8 bytes per element divided by the time, so both columns are directly comparable with the plain copy printed above them. You predicted 4 times. Before you run, guess: at which row lengths will the prediction hold, and where might it fail?

What the reference card printed, across four runs:

| rows × cols | unfused | fused | speedup |
|---|---|---|---|
| 131,072 × 128 | 77–91 GB/s | 98–113 GB/s | 1.2–1.3× |
| 16,384 × 1,024 | 76–89 | 250–340 | 3.3–4.0× |
| 4,096 × 4,096 | 83–98 | 200–250 | 2.4–2.6× |
| 1,024 × 16,384 | 85–98 | 130–180 | 1.5–1.9× |

(The plain 64 MB copy varied between 300 and 390 GB/s across these runs, which is why the table shows ranges; within one run the ratios were stable.)

The unfused column is flat, at roughly a quarter of the copy speed, at every shape: five bandwidth-bound kernels moving 32 bytes per element, exactly as counted. The fused column matches the prediction only in the middle. The two ends each break one assumption:

- **Long rows break the cache assumption.** The card keeps 4 blocks of 256 threads resident per SM, so 160 rows are in flight at once. At 16,384 columns that is $160 \times 64$ KB $= 10$ MB of rows, more than the 4 MB L2, so by the time a block starts its second sweep its row has been evicted, and sweeps two and three read it from DRAM again: 16 bytes per element instead of 8, which predicts half the copy speed. That matches the measured 130–180 GB/s. (This is a fitted explanation: the model matches the numbers, but the lab does not measure cache hits directly.)
- **Short rows break the "memory is everything" assumption.** At 128 columns half the block's threads have no element and the other half have one. The block spends its time in two reductions separated by four barriers, not in moving bytes.

![Measured bandwidth of four softmax implementations over row lengths from 128 to 65,536 columns on the reference card, each on a 64 MB matrix. The unfused CuPy version is flat near 90 GB/s. The lab's fused three-sweep kernel rises from about 130 at 128 columns to about 350 at 1,024, near the 382 GB/s plain-copy line, then falls to about 170 for long rows. An online two-sweep kernel is lower for short rows but overtakes the three-sweep kernel from 2,048 columns and holds about 210 to 240 at the longest rows. A one-warp-per-row kernel is near the copy line for 128 to 512 columns and falls below the others for long rows.](/courses/gpu-cuda-fundamentals/09-softmax-measured.svg)

The figure adds two kernels from the course's measurement script. A **warp per row**, with no shared memory and no barriers at all, runs at copy speed for short rows. An **online softmax**, which computes the max and the sum in a *single* sweep and so reads a long row twice instead of three times, wins for long rows. Production softmax kernels pick among strategies like these by row length. The Theory tab derives the online recurrence, which is the heart of FlashAttention.
