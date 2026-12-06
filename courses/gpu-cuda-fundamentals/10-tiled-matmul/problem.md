# Tiled Matrix Multiply

Matrix multiplication is where a deep-learning model spends most of its FLOPs: every linear layer, every projection in attention, and $QK^\top$ itself. It is also the one common kernel that *can* reach the arithmetic ceiling instead of the memory one, which makes it the natural place to see whether the ideas of Part II add up. On the reference RTX 2070 SUPER, NVIDIA's library (cuBLAS) multiplies two $4096 \times 4096$ float32 matrices at 6.2 TFLOP/s, about two thirds of the card's 9.1 TFLOP/s peak.

In this lab you write the obvious kernel, derive exactly why it cannot be fast, then apply the one idea that changes the arithmetic: **tiling**, staging small blocks of the inputs in shared memory so that every value fetched from global memory is used many times. You will count the global loads each version makes, exactly, and measure how far that one idea gets you. The answer is "a real step, and still well short of cuBLAS", and module 11 explains the rest of the gap.

## The problem and its memory layout

You compute $C = AB$ in float32, where $A$ is $M \times K$, $B$ is $K \times N$ and $C$ is $M \times N$:

$$
C_{ij} = \sum_{k=0}^{K-1} A_{ik} B_{kj}.
$$

Each output is a dot product of length $K$: $K$ multiplies and $K$ adds, so the whole product is $2MNK$ floating-point operations (FLOPs). All three matrices are stored **row-major**, as numpy and PyTorch store them: row after row in one flat array, so element $(r, c)$ of a matrix with $W$ columns lives at index $r \cdot W + c$. That makes `A[row * K + k]`, `B[k * N + col]` and `C[row * N + col]` the three addresses every kernel below uses. Keep in mind which way is contiguous: moving along a row (increasing the column) steps by one float, moving down a column steps by a whole row.

The lab uses shapes that are deliberately not multiples of anything: $17 \times 9$ times $9 \times 33$, a single-column $B$, $300 \times 257$ times $257 \times 500$. Square powers of two hide exactly the bugs you are most likely to write.

## The naive kernel, and which thread gets which element

The direct translation gives each thread one element of $C$. Launch a 2D grid of 2D blocks, $16 \times 16$ threads each, compute a row and a column from the block and thread indices, loop over $k$, store.

There are two ways to map the thread's coordinates onto the matrix, and exactly one of them is fast. The hardware groups a block's threads into warps with `threadIdx.x` varying fastest: the linear thread number is `threadIdx.y * blockDim.x + threadIdx.x`, and each warp is 32 consecutive linear numbers. With a 16-wide block, one warp is two rows of 16 threads, each row sharing a `threadIdx.y` and running through `threadIdx.x` = 0 to 15. So whatever `threadIdx.x` indexes is what neighbouring threads in a warp spread across.

Before opening it: map `threadIdx.x` to the column of $C$ and trace the addresses 16 neighbouring threads touch at one value of $k$. Then do the same with `threadIdx.x` mapped to the row.

> **Answer:** With `col` from `threadIdx.x`, the 16 threads share `row`, so they all read the *same* `A[row * K + k]` (one address, broadcast to all of them), read `B[k * N + col]` at 16 consecutive columns (64 contiguous bytes, two 32-byte sectors when aligned), and at the end write 16 consecutive floats of $C$. Every access is coalesced. With `row` from `threadIdx.x` instead, the 16 threads read `A[row * K + k]` from 16 different rows, each $4K$ bytes from the last, so one load instruction touches 16 separate sectors to use 4 bytes of each. The writes to $C$ are scattered the same way.

The lab gives you the flipped kernel for comparison. Predict the ratio before you run it. On the reference card the flipped version runs at 125 to 145 GFLOP/s against 680 to 760 for the right mapping, about five times slower, for code that differs in two lines. (Caches soften the blow: consecutive values of $k$ fall in the same sector of $A$, so later loads often hit. Without them the gap would be larger.) This is also why the lab has you write `grid_for(M, N, tile)`: `blockIdx.x` must count blocks across the $N$ columns and `blockIdx.y` blocks down the $M$ rows, and if the kernel and the launch disagree about that, square matrices still come out right while the non-square ones do not.

## Counting the traffic

The naive kernel is correct, so where does it stand against the two ceilings from module 1? Count the global-memory loads.

Before opening it: how many floats does one thread load from global memory, and what is the kernel's arithmetic intensity (FLOPs per byte) if every one of those loads had to come from DRAM?

> **Derivation (naive intensity):** One thread loads $A_{ik}$ and $B_{kj}$ for each of $K$ values of $k$: $2K$ floats, $8K$ bytes. It does $K$ multiply-adds, $2K$ FLOPs. So
>
> $$\text{intensity} = \frac{2K\ \text{FLOP}}{2K \times 4\ \text{bytes}} = 0.25\ \text{FLOP/byte},$$
>
> independent of the matrix size. The card's ridge point is about 20 FLOP/byte, so this is 80 times too little arithmetic per byte to reach the compute ceiling. Across the whole grid, $MN$ threads load $2MNK$ floats.

If DRAM really served every load, the naive kernel could not beat $0.25 \times 340 \approx 85$ GFLOP/s, using the practical 340 GB/s a plain copy achieves. It measures 680 to 760. The difference is the caches. The same row of $A$ is read by every thread computing that row of $C$, and the same column of $B$ by every thread computing that column, so the L1 cache of each SM and the 4 MB L2 shared by all of them catch most of the repeats. The timing output does this arithmetic for you: at 700 GFLOP/s and 0.25 FLOP per byte, the loads amount to 2,800 GB/s, more than eight times what DRAM can supply, so at least seven loads in eight must have been answered by a cache.

That is good news and bad news. Caches rescue the naive kernel from disaster, but they do it by accident: you have no control over what stays resident, and the load instructions themselves, each one fetching a single float for a single FMA, still clog the memory pipeline. The fix is to make the reuse deliberate.

## Tiling: reuse on purpose

Look at which threads need which data. The 256 threads of one $16 \times 16$ block compute a $16 \times 16$ tile of $C$. Between them they need 16 full rows of $A$ (a **row-panel**) and 16 full columns of $B$ (a **column-panel**), and every element of the row-panel is needed by all 16 threads in its row of the tile. In the naive kernel each of those 16 threads loads it separately.

Tiling makes the block load each value once and share it through shared memory. Walk along $K$ in steps of `TILE`. At step $t$:

1. **Load.** Every thread copies one element of the current $A$ tile, `A[row][t*TILE + tx]`, and one of the current $B$ tile, `B[t*TILE + ty][col]`, into two `__shared__ float [TILE][TILE]` arrays. The 256 threads together bring in a whole $16 \times 16$ tile of each, and both copies are coalesced: consecutive `tx` read consecutive floats.
2. **Wait** with `__syncthreads()` until the whole block has finished loading.
3. **Compute.** Each thread accumulates `TILE` products from shared memory: row `ty` of the $A$ tile times column `tx` of the $B$ tile.
4. **Wait** again, then move to step $t+1$.

![A tiling diagram. Matrix A sits to the left of C and matrix B above it. One 16 by 16 tile of C, belonging to one thread block, is highlighted. The matching row-panel of A and column-panel of B are shaded, and within them the tiles of the current step are dark and connected by arrows to two small arrays, As and Bs, in the block's shared memory, from which an arrow labelled TILE multiply-adds per thread leads to the C tile. An arrow along the A panel is labelled step t equals 0, 1, 2 along K. K is four and a half tiles long, so the last tile of each panel sticks out past the matrix edge and is hatched, labelled zero-filled.](/courses/gpu-cuda-fundamentals/10-tiling.svg)

Before opening it: with this scheme, how many floats does each output element cost in global loads, and what is the arithmetic intensity?

> **Derivation (tiled intensity):** One block of $T^2$ threads runs $K/T$ steps (say $K$ is a multiple of $T$ for now), loading $2T^2$ floats per step: $2T^2 \cdot K/T = 2TK$ floats for the block's $T^2$ outputs, which is $2K/T$ per output. The FLOPs are unchanged at $2K$ per output. So
>
> $$\text{intensity} = \frac{2K}{(2K/T) \times 4} = \frac{T}{4}\ \text{FLOP/byte}:$$
>
> 4 FLOP/byte for $T = 16$, 8 for $T = 32$. The tile edge is exactly the reuse factor, because every value that enters shared memory is read by $T$ threads.

Sixteen times less global traffic. At the tiled kernel's measured speed that is about 300 GB/s of loads even if nothing were cached, within reach of DRAM on its own.

> **Key idea:** Tiling does not change the arithmetic; it changes how many times each input crosses from global memory into the SM. The reuse factor is the tile edge, so the intensity grows linearly with it, up to the limits of what a block can hold.

## Edges: why zero-fill works

The lab's matrices are not multiples of 16, so some tiles hang over the edge of $A$ or $B$ (the hatched region in the figure). The rule is simple: a thread whose tile slot falls outside the matrix writes `0.0f` into shared memory instead of loading. That is correct because a zero contributes nothing to a dot product: slots past column $K-1$ of $A$ multiply slots past row $K-1$ of $B$, and $0 \times 0$, or $0$ times anything, adds 0.

Two details follow from it. The number of steps must be $\lceil K / T \rceil$, not $\lfloor K/T \rfloor$, or the partial last tile is never visited. And *every* thread of the block must take part in every load and every `__syncthreads()`, including threads whose own element of $C$ lies outside the matrix: their slots of the tiles are still needed by the threads that are inside. Only the final store is guarded. A tempting `if (row >= M || col >= N) return;` at the top of the kernel breaks exactly the shapes with ragged edges.

## Why there are two barriers

`__syncthreads()` is a barrier: no thread of the block continues past it until every thread of the block has reached it, and shared-memory writes made before it are visible to every thread after it. The tiled loop needs two, and they guard against opposite races.

- **After the loads.** Thread $(ty, tx)$ is about to read `As[ty][k]` for every $k$, slots written by 15 other threads, some in other warps that may not have run yet. Without the barrier it reads whatever was there: the previous step's tile, or garbage.
- **After the compute.** A fast warp that finishes its products loops around and starts writing step $t+1$'s tiles, while a slower warp is still reading step $t$'s. Without this barrier the slow warp multiplies a mixture of two steps.

Both are real, and neither failure is polite. On the reference card, deleting the first barrier corrupts nearly every element of the larger products. Deleting only the second corrupts about 8% of a $1024 \times 1024$ result, and a *different* 8% on each run. That is why the lab runs the large product five times and demands identical answers.

## Counting the loads exactly

The derivation above assumed $K$ was a multiple of the tile. The lab asks for the exact count on any shape, which is `global_loads(M, N, K, tile)`: the number of floats the kernel actually reads from global memory, not counting zero-filled slots, with `tile = 1` meaning the naive kernel. Count per element of $A$ and $B$, not per thread.

Before opening it: which blocks load a given element $A_{ik}$? How many of them are there?

> **Derivation (exact loads):** $A_{ik}$ is loaded by every block whose tile of $C$ lies in block-row $\lfloor i/T \rfloor$, once each, at the step that covers column $k$. There are $\lceil N/T \rceil$ such blocks. Likewise $B_{kj}$ is loaded once by each of the $\lceil M/T \rceil$ blocks in its block-column. So
>
> $$\text{loads} = MK \left\lceil \tfrac{N}{T} \right\rceil + KN \left\lceil \tfrac{M}{T} \right\rceil.$$
>
> With $T = 1$ this is $2MNK$, the naive count. For $300 \times 257$ times $257 \times 500$ with $T = 16$ it is $300 \cdot 257 \cdot 32 + 257 \cdot 500 \cdot 19 = 4{,}908{,}700$.

`arithmetic_intensity` is then $2MNK$ FLOPs over $4 \times$ that many bytes.

## What to implement

1. **`matmul_naive`** (TODO 1): row from the `y` coordinates, column from the `x` ones, bounds check on both, dot product, store.
2. **`matmul_tiled`** (TODO 2): the loop above with `TILE = 16`, zero-fill for out-of-range slots, $\lceil K/T \rceil$ steps, two barriers, guarded store.
3. **`grid_for(M, N, tile)`** (TODO 3): `(blocks along x, blocks along y)` covering $C$, with $x$ across the columns.
4. **`global_loads(M, N, K, tile)`** (TODO 4) and **`arithmetic_intensity(M, N, K, tile)`** (TODO 5).

Why 16 and not 32? The timings rebuild your tiled kernel with `TILE 32` and show both. On the reference card the larger tile is only about 5% faster, although it halves the global traffic again. Something other than global loads is now the limit; the Theory tab finds it, and it is the thread that module 11 pulls on.

## What the checks pin

- The printed grids and load counts are exact integers; they are graded as printed. The `M=300 N=500 K=257` and `M=17 N=33 K=9` lines catch a missing ceiling, and counting the zero-filled slots as loads.
- `matches numpy` compares each kernel against numpy on five products, written $A$ times $B$ as the lines print them: $1 \times 1$ times $1 \times 1$, $17 \times 9$ times $9 \times 33$ (every dimension ragged, $K$ shorter than one tile), $64 \times 64$ times $64 \times 1$ ($N = 1$, so one block column that is mostly out of range), $128 \times 128$ times $128 \times 128$, and $300 \times 257$ times $257 \times 500$ ($K = 257$, one element into its last tile). The tolerance is the standard error bound for a float32 dot product of length $K$, explained on the Theory tab; a missing or stale term is far outside it.
- `writes nothing outside C` places $C$ at the front of a larger buffer and checks the rest is untouched.
- `same answer on 5 runs` runs a $1024 \times 1024$ product five times and requires identical results, the check that catches a missing second barrier.

## Timing it: predict first

Predict each line before you run:

- The naive kernel with the right mapping against the flipped one: about 5 times.
- Tiled against naive: the intensity went from 0.25 to 4 FLOP/byte, sixteen times, yet the speedup on the reference card is only about 1.6 times, 1,100 to 1,220 GFLOP/s against 680 to 760. The caches had already recovered much of the naive kernel's reuse, so tiling makes the reuse deliberate rather than creating it from nothing.
- Both far below cuBLAS: at $n = 1024$, cuBLAS reached 3.5 TFLOP/s on the reference card, about three times the tiled kernel, and 6.2 TFLOP/s at $n = 4096$. (Those were measured with the cuBLAS library installed separately. This lab does not use it: it is a 530 MB download, and the point is to write the kernel yourself.)

![A horizontal bar chart of TFLOP/s measured on the reference RTX 2070 SUPER at n = 2048. The naive kernel with threadIdx.x running down a column of C reaches 0.14; with threadIdx.x along a row, 0.68; the tiled kernel with TILE 16, 1.13; with TILE 32, 1.21. Grey reference bars show cuBLAS SGEMM at 3.5 for n = 1024 and 6.2 for n = 4096, and a dashed line marks the FP32 peak of 9.1.](/courses/gpu-cuda-fundamentals/10-gflops.svg)

The Lab tab plots GFLOP/s against the matrix size $n$ for both kernels. Small matrices cannot fill the card: at $n = 64$ the grid is $4 \times 4 = 16$ blocks for 40 SMs, so most of the chip sits idle and both kernels manage under 200 GFLOP/s. The curves flatten from about $n = 512$, where there are 1,024 blocks, many per SM.
