# Solution Walkthrough

The kernel is three sweeps over a row with two block-wide reductions between them. Almost all of the care goes into the reductions: the right identity, the right barriers, and an answer that reaches every thread.

## `warp_max` and `warp_sum`

```cuda
__device__ float warp_max(float v)
{
    for (int offset = 16; offset > 0; offset >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(FULL_MASK, v, offset));
    }
    return v;
}
```

`warp_sum` is the same loop with `+=`. The butterfly (`xor`) pairs every lane with a partner inside the warp at every step, so all 32 lanes finish with the same total, which is the point: the next stage needs it in every lane. `fmaxf` rather than a hand-written comparison, because it is a single instruction and it treats a NaN input predictably (it returns the other operand).

## `block_max` and `block_sum`

```cuda
__device__ float block_max(float v, float* scratch)
{
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    v = warp_max(v);
    if (lane == 0) {
        scratch[warp] = v;
    }
    __syncthreads();
    v = (lane < WARPS) ? scratch[lane] : NEG_INF;
    v = warp_max(v);
    __syncthreads();
    return v;
}
```

- `threadIdx.x & 31` and `>> 5` are the lane and the warp number, `% 32` and `/ 32` for a non-negative index.
- One write per warp, then a barrier so all 8 partials exist before anyone reads them.
- Every warp, not just warp 0, reads the partials into its first 8 lanes and reduces them. That costs 7 extra warp reductions, a few dozen instructions each, and saves a second shared-memory round trip plus a barrier to broadcast a result.
- The lanes past the partials hold the identity: `NEG_INF` for the max (defined as `__int_as_float(0xff800000)`, the bit pattern of $-\infty$, so it needs no header), `0.0f` for the sum.
- The final barrier protects `scratch` from the next call. `softmax_rows` calls `block_max` and then `block_sum` on the same array, and nothing else stops a fast warp's sum partial from overwriting a slot a slow warp has not yet read for the max.

## `softmax_rows`

```cuda
__shared__ float scratch[32];
const float* xr = x + (size_t)blockIdx.x * cols;
float* yr = y + (size_t)blockIdx.x * cols;

float m = NEG_INF;
for (int j = threadIdx.x; j < cols; j += blockDim.x) {
    m = fmaxf(m, xr[j]);
}
m = block_max(m, scratch);

float s = 0.0f;
for (int j = threadIdx.x; j < cols; j += blockDim.x) {
    s += expf(xr[j] - m);
}
s = block_sum(s, scratch);

float inv = 1.0f / s;
for (int j = threadIdx.x; j < cols; j += blockDim.x) {
    yr[j] = expf(xr[j] - m) * inv;
}
```

- `scratch` has 32 slots, enough for the largest possible block (1,024 threads, 32 warps), though a 256-thread block uses 8.
- The `size_t` cast keeps `blockIdx.x * cols` in 64-bit arithmetic; the largest timing matrix has 16 million elements, well inside `int`, but a real attention matrix need not be.
- Each loop is the strided pattern from module 8: correct for rows shorter than the block (some threads skip the loop and contribute the identity) and longer (some loop several times).
- The exponential is computed twice, in sweeps two and three, rather than stored. Storing it would mean writing it to `y` in sweep two and rescaling in sweep three, an extra read and write of `y` per element; recomputing an `expf` is cheaper than moving bytes.
- `inv = 1.0f / s` once, then a multiply per element, instead of a division per element. The two differ by at most a rounding, well inside the tolerance.

## The two counts

```python
def unfused_bytes_per_element():
    # x.max: read x (4) | x - m: read x, write t (8) | exp(t): read t, write e (8)
    # e.sum: read e (4) | e / s: read e, write y (8)
    return 4 + 8 + 8 + 4 + 8          # 32

def fused_bytes_per_element():
    return 4 + 4                      # read the row once, write it once
```

## What the reference run shows

On the reference RTX 2070 SUPER, the unfused version ran at 76–98 GB/s (counting 8 bytes per element), about a quarter of the plain copy at every shape, as 32 bytes against 8 predicts. The fused kernel was 3.3–4.0 times faster at 1,024 columns, 2.4–2.6 at 4,096, 1.5–1.9 at 16,384 and 1.2–1.3 at 128. The middle matches the byte count; long rows no longer stay in the 4 MB L2 between sweeps, and short rows spend their time in reductions and barriers rather than in memory traffic.

## Two experiments worth running

1. **See the NaN.** Replace `expf(xr[j] - m)` with `expf(xr[j])` in both places and rerun: the ordinary checks still pass, and the two large-logit checks fail. Softmax's shift invariance hides the bug until the numbers get large.
2. **One warp per row.** Write a second kernel in which each warp owns a row (row `blockIdx.x * 8 + warp` for 256-thread blocks), strides over it in steps of 32, and reduces with `warp_max` and `warp_sum` alone: no `scratch`, no `__syncthreads()`. Time it against `softmax_rows` at 128 and at 4,096 columns. On the reference card it was about three times faster at 128 columns and about 40% slower at 4,096.
