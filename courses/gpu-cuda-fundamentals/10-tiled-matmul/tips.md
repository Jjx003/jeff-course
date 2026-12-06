# Debugging Guide

Every symptom below was produced by running that exact bug against this lab's checks on the reference card. The *pattern* of which shapes fail is the fastest clue, so read the whole block of `matches numpy` lines before changing anything. None of these bugs crashed the GPU: out-of-range reads landed inside other CuPy allocations and returned whatever was there, which is why the checks compare values rather than wait for an error.

**Only the non-square naive shapes fail (`17x9 times 9x33`, `64x64 times 64x1`, `300x257 times 257x500`), and the square ones pass.** Three different bugs give exactly this pattern, because all three are invisible when $M = N = K$:

- Your kernel takes the row from `x` and the column from `y` while `grid_for` covers the columns with `x` (or the reverse). Swap them in the kernel: the row comes from `blockIdx.y`, `blockDim.y`, `threadIdx.y`.
- `A` is indexed with the wrong row stride, as in `A[row * N + k]`. $A$ has $K$ columns, so it is `A[row * K + k]`.
- `grid_for` returns `(ceil(M), ceil(N))`. You will also see its printed lines change: `(2, 3)` instead of `(3, 2)` for the $17 \times 33$ grid, `(4, 1)` instead of `(1, 4)` for $64 \times 1$. In that case the tiled checks fail on the same three shapes too.

**The naive shapes fail as above and `naive writes nothing outside C` is `False`.** The bounds check tests only `row < M`. Threads with `col >= N` write into the next row of $C$, or past its end on the last row.

**`tiled matches numpy` fails for `1x1`, `17x9 times 9x33` and `300x257 times 257x500`, while `64x1`, `128` and the 5-run check pass.** Exactly the shapes whose $K$ is not a multiple of 16. Two bugs produce this pattern; tell them apart by printing `C` for the $1 \times 1$ case:

- **It is exactly 0.0.** The loop runs `K / TILE` steps, which rounds down: for $K < 16$ that is zero steps, and for $K = 257$ it drops the last element of every dot product. Use `(K + TILE - 1) / TILE`.
- **It is a plausible-looking wrong number or NaN (or, on a lucky run, right), and changes from run to run.** The tile loads are unguarded: slots past the edge of `A` or `B` load whatever memory lies beyond the array. Guard each load and write `0.0f` when out of range.

**Only `300x257 times 257x500` fails among the tiled shapes.** You guard the loads (`if (in range) As[ty][tx] = ...;`) but never write the zero in the `else`. Out-of-range slots then keep the value from the previous step's tile, so the damage appears only when there *is* a previous step and a ragged last tile: $K = 257$ runs 17 steps and its last one is ragged. With $K = 9$ there is only one step, and the untouched slots happened to hold zeros.

**`tiled` fails on `17x9 times 9x33`, `64x64 times 64x1` and `300x257 times 257x500`, and `128` and the 5-run check pass.** The shapes with a ragged $M$ or $N$. Two causes:

- You return early for threads outside $C$ (`if (row >= M || col >= N) return;` at the top). Those threads never load their slots of the tiles, which other threads need. The $64 \times 1$ product shows it most clearly: every thread with `tx > 0` returns, so the $A$ tile has only one column filled. Remove the early return and guard only the final store.
- If `tiled writes nothing outside C` is also `False`, the final store has no bounds check.

**Almost every tiled check fails except `1x1`, including `128x128` and the 5-run check.** Three candidates:

- The first `__syncthreads()` (after the loads) is missing. Threads read tile slots other warps have not written yet. On the reference card this corrupted about 97% of the $300 \times 500$ result and 99% of the $1024 \times 1024$ one. On the small $17 \times 33$ product it corrupted about half the entries on one run and none on the next, so never trust a single passing run of a racy kernel.
- The inner loop reads `Bs[tx][k]` instead of `Bs[k][tx]`: the $B$ tile is indexed `[k-row][column]`, the same way it was stored.
- The $A$ tile is stored transposed (`As[tx][ty] = ...`) but read as `As[ty][k]`.

**Only `300x257 times 257x500` and `same answer on 5 runs` fail.** The second `__syncthreads()` (after the multiply-adds) is missing. Fast warps start overwriting the tiles for step $t+1$ while slow warps are still reading step $t$. On the reference card about 3% of the $300 \times 500$ entries and about 8% of the $1024 \times 1024$ entries came out wrong, a different set on every run. Small products with a single $K$-step pass, because there is no next step to race with.

**The printed load counts are wrong only for the `300x500x257` and `17x33x9` lines.** Both have ragged dimensions, so this is almost always a missing ceiling:

- `2 * M * N * K // tile` gives 4,818,750 and 631 instead of 4,908,700 and 1,053. The derivation assumed the tile divides $N$ and $M$; the exact count uses $\lceil N/T \rceil$ and $\lceil M/T \rceil$.
- Plain floor division, `M * K * (N // tile) + ...`, gives 4,703,100 and 603.
- 5,292,032 and 3,072 means you counted the zero-filled slots as loads, $\lceil M/T \rceil T \cdot \lceil K/T \rceil T \cdots$. A slot that is zero-filled never touches memory.

**The timings say `(not timed until its checks pass)`.** Deliberate: an empty or broken kernel finishes instantly and would report an absurd GFLOP/s. Get the checks green first.

**A CUDA error, then every later check `False`.** An illegal-address fault breaks the CUDA context for the rest of the program. Only the first error on stderr is real. Fix that one and rerun.

# Habits Worth Keeping

- **Count loads per element, not per thread.** "Which blocks read $A_{ik}$?" gave the exact formula in one line, where "what does each thread do?" leads into edge cases.
- **Test with a shape where every dimension is ragged and they all differ.** Square powers of two let three different indexing bugs through.
- **When doubling a resource barely helps, it was not the bottleneck.** The TILE = 32 experiment is the cheapest profiling you will ever do.
- **A barrier guards a specific hazard.** For each `__syncthreads()`, be able to name which write it protects and which read it protects it from. If you cannot, you either do not need it or do not understand the race.

# A Self-Test Before You Move On

1. Why does the naive kernel's arithmetic intensity not depend on the matrix size, while the ideal intensity of the whole product, $2n^3$ FLOPs over $12n^2$ bytes, grows with $n$?
2. With `TILE = 16`, how many global loads does the tiled kernel make for $M = N = K = 2048$? What intensity does that give?
3. Why must a thread whose element of $C$ is outside the matrix still load its tile slots?
4. Which of the two barriers protects a read-after-write hazard, and which a write-after-read hazard?
5. The naive kernel measured about 700 GFLOP/s. Why is that impossible without caches, and what fraction of its loads, at least, must caches have served?

# Further Reading

- NVIDIA, *CUDA C++ Programming Guide*, the "Shared Memory" section: the same tiled multiply as a worked example.
- NVIDIA, *CUDA C++ Best Practices Guide*, "Shared Memory in Matrix Multiplication (C=AB)": the same kernel analyzed for coalescing and bank conflicts.
- Hwu, Kirk and El Hajj, *Programming Massively Parallel Processors*, 4th edition (2022): the chapter on memory and data locality builds this kernel step by step, including the boundary checks.
- Nicholas Higham, *Accuracy and Stability of Numerical Algorithms*, 2nd edition (2002), chapter 3: the dot-product error bound behind the lab's tolerance.
