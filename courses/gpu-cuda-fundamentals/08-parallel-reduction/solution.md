# Solution Walkthrough

The four kernels are one idea refined three times: reduce locally, then publish one value. Here is the reference solution, with the reason for each line.

## `reduce_atomic`

```cuda
int i = blockIdx.x * blockDim.x + threadIdx.x;
if (i < n) {
    atomicAdd(out, x[i]);
}
```

The module 2 shape with `atomicAdd` in place of a store. The return value (the old total) is not needed, so it is ignored. The host zeroes `out` before each launch, since the kernel only ever adds to it. Correct for every $n$; fast only because, for an `int` add to an address the compiler can see is the same for the whole warp, it merges each warp's 32 atomics into one.

## `reduce_tree`

```cuda
__shared__ int sdata[BLOCK];
int tid = threadIdx.x;
int i = blockIdx.x * blockDim.x + tid;

sdata[tid] = (i < n) ? x[i] : 0;       // pad the tail with the identity
__syncthreads();

for (int s = blockDim.x / 2; s > 0; s >>= 1) {
    if (tid < s) {
        sdata[tid] += sdata[tid + s];
    }
    __syncthreads();
}

if (tid == 0) {
    atomicAdd(out, sdata[0]);
}
```

- `BLOCK` is a compile-time 256 because a static `__shared__` array needs a constant size. The harness always launches 256 threads to match.
- The load writes every slot, including those of threads past $n$, which get 0. Every slot is read by the tree, so none may be left holding a previous block's leftovers.
- The first barrier makes all 256 loads visible before any thread reads a neighbour's slot.
- `s` runs 128, 64, …, 1. In each round the live threads $0 \dots s-1$ read slots $s \dots 2s-1$, which no thread writes in that round, so the only hazard is between rounds, and the barrier at the end of each round removes it.
- The barrier is outside the `if`, so all 256 threads reach all 9 barriers.
- One atomic per block: $\lceil n/256 \rceil$ of them, at different moments, so contention is negligible.

## `warp_reduce_sum`

```cuda
for (int offset = 16; offset > 0; offset >>= 1) {
    v += __shfl_down_sync(0xffffffffu, v, offset);
}
return v;
```

The tree again, with registers for slots and a shuffle for each read. The mask names all 32 lanes, so every lane of the warp must call this; `block_reduce_sum` guarantees that by calling it from `if (tid < 32)`, which is exactly warp 0. No barrier is needed, because the shuffle synchronizes the lanes it names. It is a template so the same code serves `int` and `float`.

## `block_reduce_sum`

```cuda
__shared__ T sdata[BLOCK];
int tid = threadIdx.x;
sdata[tid] = v;
__syncthreads();

for (int s = blockDim.x / 2; s > 32; s >>= 1) {
    if (tid < s) {
        sdata[tid] += sdata[tid + s];
    }
    __syncthreads();
}

T total = 0;
if (tid < 32) {
    total = warp_reduce_sum(sdata[tid] + sdata[tid + 32]);
}
return total;
```

For 256 threads the loop runs two rounds, $s = 128$ and $s = 64$, leaving 64 partial sums in `sdata[0..63]`. Warp 0 folds those into 32 registers and shuffles. The last barrier of the loop is what makes `sdata[32..63]` safe for warp 0 to read. Only thread 0's return value is the total; the function says so, and callers use it only there.

The pairing `sdata[tid] + sdata[tid + 32]` is why the loop stops at `s > 32` rather than `s >= 32`: one more round would already have added slots 32–63 into 0–31, and adding them again would count them twice.

## `grid_stride_sum`

```cuda
T sum = 0;
int stride = blockDim.x * gridDim.x;
for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
    sum += x[i];
}
sum = block_reduce_sum(sum);
if (threadIdx.x == 0) {
    atomicAdd(out, sum);
}
```

The loop is module 2's grid-stride loop, with an accumulator where SAXPY had a store. Each trip reads 256 consecutive elements per block, so loads stay coalesced (module 5). A thread whose loop never runs contributes its 0, which keeps the tree correct when the grid is larger than $n$ (the 64-blocks-for-1,000-elements check). The two `extern "C"` wrappers instantiate the template for `int` and `float`, since a template itself has no fixed name for CuPy to find.

## `tree_steps` and `tree_additions`

```python
def tree_steps(block):
    return block.bit_length() - 1      # log2 of a power of two, in integers

def tree_additions(block):
    return block - 1                   # each addition merges two partial sums into one
```

`bit_length()` of $2^k$ is $k + 1$. Integer arithmetic avoids `math.log2` returning 7.999999… for some input and truncating to the wrong answer.

## What the reference run shows

On the reference RTX 2070 SUPER (67 million int32), across three runs: compiler-merged atomics 145–195 GB/s, unmerged atomics 6–7, the shared-memory tree 110–130, tree plus shuffle 170–210, grid-stride 320–410, level with the read-only pass (350–410) and with `cp.sum`. The float sum gave 7 or 8 distinct results in 20 runs, all within $4 \times 10^{-7}$ relative of the float64 answer.

## Two experiments worth running

1. **Watch the race.** Add a kernel with `if (i < n) *out += x[i];`, launch it on `cp.ones(1 << 24, dtype=cp.int32)`, and print the result. The reference card printed between 479 and 485. Run it on 1,000 ones and you get 1.
2. **Make the float sum deterministic.** Change `grid_stride_sum`'s last step to write `partials[blockIdx.x] = sum` from thread 0, then sum `partials` with a second launch of one block (or with `cp.sum`). Run it 20 times: one distinct answer. Then change the grid size and the answer moves, because the tree changed shape. On the reference card, with the stderr test's $2^{24}$ values, 160 blocks gave 8388018.5 on all 20 runs and 320 blocks gave 8388019.5 on all 20.
