# Solution Walkthrough

## `grid_for`

```python
return ceil_div(N, tile), ceil_div(M, tile)
```

`x` counts blocks across the $N$ columns of $C$, `y` blocks down its $M$ rows, because the kernels take the column from the `x` coordinates. The order matters only when $M \ne N$, which is why the printed $17 \times 33$ grid is `(3, 2)` and the checks include non-square shapes.

## `matmul_naive`

```cuda
int row = blockIdx.y * blockDim.y + threadIdx.y;
int col = blockIdx.x * blockDim.x + threadIdx.x;
if (row < M && col < N) {
    float acc = 0.0f;
    for (int k = 0; k < K; ++k)
        acc += A[row * K + k] * B[k * N + col];
    C[row * N + col] = acc;
}
```

- `col` from `threadIdx.x`: consecutive threads of a warp get consecutive columns, so they share one broadcast load of `A` per $k$, read contiguous floats of `B`, and write contiguous floats of `C`. The given `matmul_naive_xrow` flips only these two lines and runs about five times slower on the reference card.
- Both halves of the bounds check are needed. The grid is rounded up in both directions, so there are threads past the last column as well as past the last row.
- `acc` lives in a register for the whole loop, and `C` is written once. Accumulating into `C[row * N + col]` directly would add a global read and write per $k$.
- `A` has $K$ columns and `B` and `C` have $N$: the row strides are $K$, $N$, $N$.

## `matmul_tiled`

```cuda
__shared__ float As[TILE][TILE];
__shared__ float Bs[TILE][TILE];
int tx = threadIdx.x, ty = threadIdx.y;
int row = blockIdx.y * TILE + ty;
int col = blockIdx.x * TILE + tx;
float acc = 0.0f;

int tiles = (K + TILE - 1) / TILE;
for (int t = 0; t < tiles; ++t) {
    int a_col = t * TILE + tx;
    int b_row = t * TILE + ty;
    As[ty][tx] = (row < M && a_col < K) ? A[row * K + a_col] : 0.0f;
    Bs[ty][tx] = (b_row < K && col < N) ? B[b_row * N + col] : 0.0f;
    __syncthreads();
    for (int k = 0; k < TILE; ++k)
        acc += As[ty][k] * Bs[k][tx];
    __syncthreads();
}
if (row < M && col < N)
    C[row * N + col] = acc;
```

- **Which element each thread loads.** Thread $(ty, tx)$ loads $A$ at (its own row, column `t*TILE + tx`) and $B$ at (row `t*TILE + ty`, its own column). Both are coalesced, because `tx` indexes the contiguous direction in each, and together the block fills both tiles exactly once.
- **The ternaries are the zero-fill.** One condition per matrix: the $A$ element exists if its row is inside $M$ and its column inside $K$; the $B$ element if its row is inside $K$ and its column inside $N$. The `: 0.0f` branch is not optional: without it, out-of-range slots keep the previous step's values.
- **`tiles` rounds up**, so a $K$ of 257 gets 17 steps, the last one holding a single real column.
- **No early return.** Every thread, in range or not, runs every iteration, loads its two slots and reaches both barriers. Only the final store is guarded.
- **The first barrier** makes the step's tiles complete before anyone reads them. **The second** keeps them intact until everyone has finished reading, because the next iteration's stores overwrite them.
- **The inner loop** is row `ty` of the $A$ tile against column `tx` of the $B$ tile, accumulating in the same order as the naive kernel (the zero-filled products add exactly 0), so the two give the same result: on the reference card they agreed bit for bit on every shape the lab uses. The checks do not rely on that; they use the error bound.

## `global_loads` and `arithmetic_intensity`

```python
return M * K * ceil_div(N, tile) + K * N * ceil_div(M, tile)
```

Each element of $A$ is loaded once by each of the $\lceil N/T \rceil$ blocks in its block-row, and each element of $B$ once by each of the $\lceil M/T \rceil$ blocks in its block-column. Zero-filled slots are never loaded, so they do not appear. At `tile = 1` the formula reduces to $2MNK$, the naive kernel's count, which is why one function serves both.

```python
return 2 * M * N * K / (4 * global_loads(M, N, K, tile))
```

FLOPs over bytes loaded: 0.25 for the naive kernel on any shape, $T/4$ for the tiled one when $T$ divides $M$ and $N$, and a little less when it does not ($3.927$ for $300 \times 500 \times 257$), because the ragged edge blocks load full panels to produce partial tiles.

## Why the reference numbers look the way they do

On the reference card: naive 680 to 760 GFLOP/s, flipped naive 125 to 145, tiled 1,100 to 1,220, the same kernel rebuilt with `TILE 32` 1,130 to 1,290. The range comes from repeated runs on a desktop whose GPU also drives the display. The timing section first keeps the GPU busy for about a third of a second, because an idle GPU drops its clocks: timed straight after a few seconds of idleness, the naive kernel measured anywhere from 80 to 540 GFLOP/s on its first run, against about 740 once warm.

## Two experiments worth running

1. **Rebuild with `#define TILE 8`.** Predict the intensity (2 FLOP/byte) before you run. The global traffic doubles relative to `TILE 16`, and blocks shrink to 64 threads, two warps each.
2. **Replace the second `__syncthreads()` with nothing and run the 5-run check a few times.** Then move the first one above the loads instead of below them. Watching which checks fail, and how inconsistently, is the fastest way to believe that a barrier guards one specific hazard.
