# Solution Walkthrough

## `bank_conflict_ways`

```python
per_bank = {}
for w in set(words):                      # a repeated word costs nothing extra
    per_bank[w % 32] = per_bank.get(w % 32, 0) + 1
return max(per_bank.values())
```

Three decisions, one per line. `set(words)` implements the broadcast rule: lanes asking for the same word are served by a single read, so only distinct words count. `w % 32` is the bank. And the answer is the *maximum* over banks, because the banks work in parallel and the request is finished when the busiest bank has served its last word.

Checking two of the graded lines by hand. `tile[lane][5]` in a `[32][34]` tile is word $34\ell + 5$, bank $(2\ell + 5) \bmod 32$: lanes $\ell$ and $\ell + 16$ share each odd bank, with different words, so every bank used has 2 words and the answer is 2. "Lanes $\ell$ and $\ell + 16$ share a word, all in bank 0" has words $32 (\ell \bmod 16)$: 16 distinct words, all multiples of 32, all in bank 0, each wanted by two lanes. After `set`, 16 words in one bank: 16 ways.

## `transpose_naive`

```cuda
int c = blockIdx.x * TILE + threadIdx.x;
int r = blockIdx.y * TILE + threadIdx.y;
if (r < rows && c < cols) {
    out[c * rows + r] = in[r * cols + c];
}
```

`blockIdx.x * TILE + threadIdx.x` is module 2's global index with `blockDim.x = TILE`; writing the constant makes it clear that the block and the tile have the same shape. The input is `rows` × `cols`, so its row length is `cols`; the output is `cols` × `rows`, so *its* row length is `rows`. Mixing those two up is the classic transpose bug, and it is invisible on a square matrix.

## `transpose_tiled`

```cuda
__shared__ float tile[TILE][TILE];

int c = blockIdx.x * TILE + threadIdx.x;
int r = blockIdx.y * TILE + threadIdx.y;
if (r < rows && c < cols) {
    tile[threadIdx.y][threadIdx.x] = in[r * cols + c];
}
__syncthreads();

int oc = blockIdx.y * TILE + threadIdx.x;
int orow = blockIdx.x * TILE + threadIdx.y;
if (orow < cols && oc < rows) {
    out[orow * rows + oc] = tile[threadIdx.x][threadIdx.y];
}
```

**Phase 1** is the naive kernel's read, stored into shared memory at the thread's own position. A warp (fixed `threadIdx.y`) reads 32 consecutive floats of one row of `in` and writes one row of `tile`, banks 0 to 31.

**The barrier** sits at the top level of the kernel, reached by every thread whether or not its element is inside the matrix. Moving it inside the `if` is the bug the main article measured.

**Phase 2** swaps the block indices, because the tile at tile-row $b_y$, tile-column $b_x$ of `in` belongs at tile-row $b_x$, tile-column $b_y$ of `out`. Within the tile, `threadIdx.x` again runs along a row, now a row of `out`, which is what makes the store coalesced. The value `out(orow, oc)` is `in(oc, orow)`, which phase 1 stored at `tile[oc - blockIdx.y * TILE][orow - blockIdx.x * TILE]`, which is `tile[threadIdx.x][threadIdx.y]`. The bounds check compares output coordinates with the output's shape: `orow` is a row of `out`, and `out` has `cols` rows.

Both phases have their own bounds check, and they check different things. Leaving out the phase-2 check writes outside `out`, which the guard test catches. Leaving out the phase-1 check only *reads* outside `in`, and the out-of-range values land in tile slots that phase 2 never stores, so no output test can catch it (see the Tips tab). It is still a real out-of-bounds read, so it stays.

## `transpose_padded`

Identical, except for

```cuda
__shared__ float tile[TILE][TILE + 1];
```

No index changes: `tile[i][j]` still means row $i$, column $j$, and the compiler multiplies by the new row length, 33, for you. Only the banks move. Phase 2's column read goes from 32 words in bank `threadIdx.y` to one word in each of the 32 banks.

## What the reference run shows

On the reference RTX 2070 SUPER, $8192 \times 8192$ floats, compared with a copy launched the same way in the same run (345–375 GB/s): the naive transpose ran at about 40% of the copy, the tiled one at about 47%, and the padded one at about 80% (284–307 GB/s). The probe's time per read was within a few percent of your `bank_conflict_ways` at every stride tested, from 1 to 32 ways.

The small step from naive to tiled, and the large one from tiled to padded, is the lesson of the module in two numbers. Coalescing the global side is necessary, but it moved the bottleneck into shared memory rather than removing it; only when the bank conflicts went did the kernel approach the copy.

## Two experiments worth running

1. **Measure the padding directly.** Change `transpose_padded`'s tile to `[TILE][TILE + 2]`, rerun, and compare its speed with the tiled and `+1` versions. Your `bank_conflict_ways` predicts a 2-way conflict; predict the bandwidth before you run it.
2. **Swizzle instead of padding.** Write a fourth kernel with a `[TILE][TILE]` tile that stores element $(i, j)$ at `tile[i][j ^ i]` in phase 1 and reads it back from `tile[threadIdx.x][threadIdx.y ^ threadIdx.x]` in phase 2 (the Theory tab explains why this is conflict-free). Name it `transpose_swizzled` and add `"swizzled"` to the tuple that builds `KERNELS`, and it gets the same three checks and a timing line.
