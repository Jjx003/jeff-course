# Shared Memory and the Transpose

Transposing a matrix does no arithmetic at all. It reads every element once and writes it once, somewhere else, so its ideal speed is exactly the speed of a copy. It is also everywhere: `x.T.contiguous()` in PyTorch, the head-splitting reshapes around attention, converting between row-major and column-major layouts for a library that wants the other one. And written the obvious way it runs at under half of copy speed, for a reason module 5 already gave you.

This module fixes it with the GPU's one programmer-managed cache, **shared memory**. You will write the naive transpose, then a tiled one that stages data in shared memory so that global memory is touched only in coalesced rows, and learn the two things that make shared memory subtle: the barrier that keeps threads from reading data before it has been written, and the **bank** structure that can make an innocent-looking read 32 times slower.

## Why the naive transpose is stuck

Take `in` as a row-major matrix of `rows` × `cols` floats and `out` as its transpose, a row-major `cols` × `rows` matrix. Element $(r, c)$ of `in` becomes element $(c, r)$ of `out`:

$$
\texttt{out}[c \cdot \texttt{rows} + r] = \texttt{in}[r \cdot \texttt{cols} + c].
$$

Launch one thread per element with module 5's good mapping, `threadIdx.x` → column $c$. A warp is then 32 consecutive columns $c$ of one row $r$. Its reads, `in[r * cols + c]`, are 32 consecutive floats: 4 sectors, coalesced. Its writes, `out[c * rows + r]`, step through $c$ with a stride of `rows` floats: 32 sectors, one per lane.

Swap the mapping so that `threadIdx.x` walks down $r$ instead, and the writes become consecutive while the reads become strided. There is no mapping that makes both sides coalesced, because the thing a warp reads along a row of `in` is a column of `out`. One side of a naive transpose always pays module 5's stride penalty.

## Shared memory

**Shared memory** is fast on-chip memory inside each SM, declared in a kernel with `__shared__`:

```cuda
__shared__ float tile[32][32];      // 4 KB, one copy per block
```

Each block gets its own copy for its lifetime, and every thread of the block can read and write all of it; threads of other blocks cannot see it. It is carved out of the same 96 KB per SM as the L1 cache (module 1): on this card up to 64 KB of it can be shared memory, and a single block may declare up to 48 KB this way. Access costs about as much as an L1 hit, the ~25 ns of module 1's table, against hundreds of nanoseconds for DRAM. Unlike a cache, nothing arrives in it by itself: the kernel copies data in and out explicitly.

What makes it useful here is that it is addressable at any stride. A warp can read a *column* of a tile in shared memory without module 5's sector penalty, because there are no sectors: shared memory serves individual 32-bit words. So the plan is to let global memory see only rows:

1. **Load.** Each block reads one $32 \times 32$ tile of `in`, a warp per row, coalesced, into `tile`.
2. **Write.** Each warp then writes one row of the corresponding tile of `out`. A row of `out`'s tile is a column of `in`'s tile, which the warp reads from `tile` down a column: the transposition happens inside shared memory.

![A 32 by 32 tile of the input matrix, a shared-memory tile, and the transposed tile of the output. Left: warp w of the block reads row w of the input tile, 32 consecutive floats, and stores it in row w of the shared tile. Middle: the shared tile, with row w highlighted as written in phase 1 and column w highlighted as read in phase 2, separated by a barrier. Right: the same warp writes row w of the output tile, 32 consecutive floats, taking its values from column w of the shared tile. Global memory is touched only in whole rows, so both the reads and the writes are coalesced.](/courses/gpu-cuda-fundamentals/06-tiled-transpose.svg)

This lab uses blocks of $32 \times 32$ threads, one thread per tile element, so the block and the tile have the same shape and each warp is one row of both. (1,024 threads is the most a block may have. The Theory tab measures the common alternative, $32 \times 8$ blocks in which each thread handles four elements.)

The only subtle part is the output index. Block $(b_x, b_y)$ loads the tile of `in` whose top-left element is at row $32 b_y$, column $32 b_x$. Transposed, that tile lands in `out` at row $32 b_x$, column $32 b_y$: **the block indices swap roles**. In phase 2 thread $(t_x, t_y)$ writes element

$$
(\text{orow}, \text{oc}) = (32 b_x + t_y,\; 32 b_y + t_x)
$$

of `out`, so that `threadIdx.x` walks along a row of `out` and the warp's writes are consecutive.

Before opening it: which element of `tile` holds the value that thread $(t_x, t_y)$ writes in phase 2?

> **Derivation (the phase-2 read):** `out(orow, oc)` is `in(oc, orow)` $= $ `in`$(32 b_y + t_x,\; 32 b_x + t_y)$. In phase 1, the element of `in` at row $32 b_y + i$, column $32 b_x + j$ was stored at `tile[i][j]`. Here $i = t_x$ and $j = t_y$, so the value is `tile[threadIdx.x][threadIdx.y]`. The thread that loaded it was thread $(t_y, t_x)$, not this one, which is the reason for the next section.

## The barrier: `__syncthreads()`

In phase 2, thread $(t_x, t_y)$ reads `tile[t_x][t_y]`, which thread $(t_y, t_x)$ wrote in phase 1. That is a different thread, almost always in a different warp, and warps run independently: nothing guarantees the writing warp has finished phase 1 when the reading warp starts phase 2. Its global load might still be in flight, 300 ns away. Reading a location that another thread may not yet have written is a **race condition**.

`__syncthreads()` is the fix. It is a **barrier** for one block: no thread continues past it until every thread of the block has reached it, and every shared-memory write made before it is visible to every thread after it. Placed between the phases, it makes the whole tile complete before anyone reads it.

A barrier makes one demand in return: **every thread of the block must reach the same `__syncthreads()`**. The CUDA C++ Programming Guide allows it inside conditional code "only if the conditional evaluates identically across the entire thread block, otherwise the code execution is likely to hang or produce unintended side effects."

> **Pitfall:** It is tempting to put the barrier inside the bounds check, next to the load it protects: `if (r < rows && c < cols) { tile[...] = ...; __syncthreads(); }`. In a tile at the edge of the matrix, some threads fail the check and never reach the barrier. On the reference card that variant did not hang. It silently produced wrong values, on about 11,500 of the 1.5 million elements of a $1000 \times 1500$ transpose, every run, all of them in the edge tiles, while every full tile came out right. Keep barriers outside conditionals, and bounds checks around the memory accesses only.

## Banks: why a column read can cost 32 passes

Shared memory is fast because it is split into **32 banks** that work in parallel. Consecutive 32-bit words go to consecutive banks, wrapping round:

$$
\text{bank} = (\text{word index}) \bmod 32, \qquad \text{word index} = \text{byte address} / 4.
$$

Each bank delivers one 32-bit word per clock (NVIDIA's *CUDA C++ Best Practices Guide*, "Shared Memory and Memory Banks"). A warp's 32 reads that fall in 32 different banks are served in a single pass. If $k$ lanes want **different** words that live in the **same** bank, that bank serves them one after another and the request takes $k$ passes: a **$k$-way bank conflict**. Lanes that want the **same** word do not conflict; the word is read once and delivered to all of them (a broadcast).

For a `float tile[32][32]`, element `tile[i][j]` is word $32i + j$, in bank $(32i + j) \bmod 32 = j$. Its column index is its bank. Now look at the two phases, for the warp with `threadIdx.y` $= t_y$:

- **Phase 1 writes a row**, `tile[t_y][lane]`: banks $0, 1, \dots, 31$, one per lane. Conflict-free.
- **Phase 2 reads a column**, `tile[lane][t_y]`: every lane's word is in bank $t_y$. Thirty-two different words in one bank: a **32-way conflict**, 32 passes for one warp's read.

The fix is to make the rows one word longer than they need to be:

```cuda
__shared__ float tile[32][33];      // one unused float per row
```

Before opening it: with 33 words per row, which bank does `tile[lane][t_y]` land in, and why does that remove the conflict?

> **Derivation (padding):** `tile[i][j]` is now word $33i + j$. Since $33 = 32 + 1$, its bank is $(33i + j) \bmod 32 = (i + j) \bmod 32$. For the column read, $i$ is the lane and $j = t_y$ is fixed, so lane $\ell$ is in bank $(\ell + t_y) \bmod 32$: as $\ell$ runs over $0, \dots, 31$ these are 32 different banks. One pass. The row write is still conflict-free too: $i = t_y$ fixed and $j = \ell$ gives banks $(t_y + \ell) \bmod 32$, again all different. The padding costs 32 unused floats, 128 bytes per block.

The same arithmetic shows why the padding must be exactly one word, or any odd number. Try `tile[32][34]`: which banks does a column read hit?

> **Answer:** Word $34i + j$, bank $(2i + j) \bmod 32$. As $i$ runs over the 32 lanes, $2i \bmod 32$ takes only the 16 even values, each twice ($i$ and $i + 16$ give the same bank, and different words). That is a 2-way conflict. In general a column stride of $p$ words gives a conflict of $\gcd(p, 32)$ ways: stride 32 gives 32, stride 34 gives 2, and any odd stride gives 1.

![Two 32 by 32 grids of shared-memory words, each cell coloured by its bank. Left, float tile[32][32]: every column is a single bank, so the highlighted column read by one warp in phase 2 lies entirely in bank 5, 32 words in one bank, a 32-way conflict. Right, float tile[32][33]: each row is shifted one bank to the right of the row above, so the banks run diagonally and the highlighted column crosses all 32 banks exactly once, conflict-free.](/courses/gpu-cuda-fundamentals/06-banks.svg)

> **Key idea:** Shared memory lets a block reorganize data at any stride, so that global memory is only ever read and written in coalesced rows. Its own rule is different from global memory's: the 32 lanes of a warp should hit **32 different banks** (or the same word). A stride of 32 words is the worst case, and padding each row by one word fixes it.

## What to implement

Four TODOs. A good order is 4, 1, 2, 3:

1. **`transpose_naive`**: one element per thread, `threadIdx.x` → column of `in`, both bounds checked, `out[c * rows + r] = in[r * cols + c]`.
2. **`transpose_tiled`**: phase 1 into `tile[threadIdx.y][threadIdx.x]` with a bounds check, `__syncthreads()`, then phase 2 with the swapped block indices, reading `tile[threadIdx.x][threadIdx.y]` and checking the output coordinates against the output's shape (`cols` rows, `rows` columns).
3. **`transpose_padded`**: the tiled kernel with `tile[TILE][TILE + 1]`.
4. **`bank_conflict_ways(words)`**: given the word index each lane reads, the largest number of *distinct* words that any one bank is asked for.

All three kernels are launched by the harness with $32 \times 32$ blocks on a grid of $(\lceil \texttt{cols}/32 \rceil, \lceil \texttt{rows}/32 \rceil)$, laid over `in`.

**What the checks pin.** The first twelve lines are your `bank_conflict_ways` on the tile patterns above and on strided, repeated and swizzled word patterns. One line, "lanes l and l + 16 share a word, all in bank 0", has 16 distinct words in one bank, each wanted by two lanes: 16 ways, not 32, because a repeated word is served once. Each kernel then gets three checks. A square $64 \times 64$ transpose; a set of awkward shapes, $1000 \times 1500$, $33 \times 65$, $65 \times 33$ and $1 \times 1$, which overhang the tiles on the right, at the bottom or both, and are not square, so that confusing `rows` with `cols` shows; and a guard region after a $33 \times 65$ output. Results are compared exactly (a transpose only moves values), and the output starts as NaN so that an element nobody writes is caught.

One thing no check can catch: forgetting the padding. `transpose_padded` with a `[32][32]` tile is still a correct transpose, only slower. That concept is graded through `bank_conflict_ways` instead, and the timings show its cost.

## Timing it: predict first

Once the checks pass, stderr times the three kernels and a plain copy with the same launch shape on an $8192 \times 8192$ float matrix (256 MB), and runs a shared-memory probe in which every lane reads word `lane * stride` over and over. Predict before you run:

1. The naive transpose as a fraction of the copy.
2. How much the tiled version gains over naive, *before* padding.
3. The probe's time at word strides 2, 32 and 33, relative to stride 1.

On the reference RTX 2070 SUPER, the copy ran at 345–375 GB/s depending on the run, and relative to it:

![Left: bar chart of bandwidth on an 8192 by 8192 float matrix on the reference RTX 2070 SUPER: plain copy with the same launch shape 374 GB/s, naive transpose 150 (40 percent of the copy), tiled transpose 174 (47 percent), padded transpose 302 (81 percent). Right: time per shared-memory read in the probe, relative to stride 1, plotted against the conflict ways predicted by the bank model, for word strides 0, 1, 2, 3, 4, 8, 16, 32, 33 and 34. The points lie on the diagonal: 2-way reads take twice as long, 32-way reads 32 times as long, and strides 3 and 33 are as fast as stride 1.](/courses/gpu-cuda-fundamentals/06-transpose-bandwidth.svg)

- **Naive: about 40% of copy** (136–150 GB/s across runs). Module 5's sector model predicts worse: 4 bytes read plus 32 bytes of sectors written per element gives $8/36 \approx 22\%$. As with module 5's wrong 2D mapping, the other 31 warps of the block write the neighbouring floats of the same sectors moments later, and the L2 cache absorbs part of the waste.
- **Tiled: only about 47%** (155–175 GB/s). Global memory is now perfectly coalesced on both sides, and yet the kernel barely improved. Every phase-2 read is a 32-way bank conflict, so each warp spends 32 shared-memory passes where it should spend one, and shared memory is now the bottleneck.
- **Padded: about 80%** (284–307 GB/s). One unused float per row removes the conflicts and nearly doubles the speed. The likeliest costs in what remains between it and the copy are those of staging itself: the barrier, which idles the block's warps until the slowest one arrives, and the extra shared-memory traffic.
- **The probe follows your function.** Relative times of about 2.0 at stride 2, 4 at stride 4, 8 at 8, 16 at 16 and 32 at 32, and 1.0 at strides 3 and 33 and for the broadcast (stride 0). It is the cleanest measurement in the course: bank conflicts are pure serialization, and the model counts it exactly.
