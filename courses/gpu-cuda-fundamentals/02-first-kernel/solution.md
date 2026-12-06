# Solution Walkthrough

Every kernel in this lab follows the same three-line shape: compute a global index, guard it, do one element's work. Here is the reference solution, piece by piece, with the reason each line is there.

## `write_index` and `saxpy`

```cuda
extern "C" __global__
void saxpy(int n, float a, const float* x, float* y)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        y[i] = a * x[i] + y[i];
    }
}
```

`blockIdx.x * blockDim.x` is where this block's slice of the array starts, and `threadIdx.x` is this thread's offset within the slice. The guard is `i < n`, not `i <= n`: valid indices run from $0$ to $n - 1$. `write_index` is the same kernel with the body replaced by `out[i] = i`, which makes it the cleanest possible test of the index formula. If the output equals `arange(n)`, every element was claimed by exactly one thread.

A common and equally correct style returns early instead of nesting the body:

```cuda
int i = blockIdx.x * blockDim.x + threadIdx.x;
if (i >= n) return;
y[i] = a * x[i] + y[i];
```

## `saxpy_grid_stride`

```cuda
int stride = blockDim.x * gridDim.x;
for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
    y[i] = a * x[i] + y[i];
}
```

`stride` is the total number of threads in the grid. The loop's starting indices cover $0$ to `stride - 1` exactly once (that is the plain kernel's index), and each later trip shifts the whole grid along by one grid-width, so the union of all trips covers $0$ to $n - 1$ exactly once. The loop condition doubles as the bounds check, which is why this kernel has no separate `if`. With 64 blocks for 1,000 elements, most threads fail the condition immediately and never enter the loop, which is correct.

## `ceil_div`, `saxpy_bytes`, `run_saxpy`

```python
def ceil_div(n, b):
    return (n + b - 1) // b

def saxpy_bytes(n):
    return 12 * n          # read x[i], read y[i], write y[i]: 3 floats x 4 bytes

def run_saxpy(a, x, y):
    n = x.size
    saxpy((ceil_div(n, THREADS),), (THREADS,), (np.int32(n), np.float32(a), x, y))
```

Grid and block are tuples because they may be 2D or 3D. The argument tuple must match the kernel's signature in order *and in width*. `np.int32` and `np.float32` pin the widths that `int` and `float` have in C, and device arrays are passed as they are, since CuPy turns them into pointers.

`saxpy_bytes` counts only DRAM traffic the algorithm cannot avoid. Each element must be read once from `x` and once from `y`, and written once to `y`. The multiply and add happen in registers and cost no memory traffic at all. That count, $12n$, is the numerator of the effective bandwidth on stderr.

## What the reference run shows

On the reference RTX 2070 SUPER, SAXPY over 67 million elements takes about 2.2 ms, which is $12 \times 67{,}108{,}864 / 2.2 \times 10^{-3} \approx 366$ GB/s, level with a plain copy on the same card. The block-size sweep is flat from 64 threads up and drops at 32, and the grid-stride kernel loses about a third of its bandwidth when limited to one 256-thread block per SM. Module 3 picks up both effects with one idea, *occupancy*, and with Little's law applied to a single SM.
