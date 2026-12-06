# Your First Kernel: SAXPY

Module 1 argued that a GPU needs tens of thousands of threads to hide its memory latency. This module shows how you ask for them. The CUDA programming model rests on one idea: **you write the code for a single thread, and then launch it millions of times.** Each copy of the code finds out *which* thread it is and picks its own piece of the data. Everything else in the model follows from that.

You will write three kernels on your own GPU: one that just writes each thread's index (to prove the indexing is right), SAXPY ($y \leftarrow a x + y$, the "hello world" of numerical computing), and a version of SAXPY that works for any launch size. Then you will time them the right way, and see SAXPY run at the speed of a plain memory copy, which is the ceiling module 1 predicted for it.

## The anatomy of a kernel

A **kernel** is a function that runs on the device, once per thread. Here is the whole of SAXPY:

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

Line by line:

- `__global__` marks a function that runs on the device and is launched from the host. Kernels always return `void`; results go out through pointers.
- `extern "C"` turns off C++ name mangling, so the compiled function is called plain `saxpy` and CuPy can find it by that name.
- `x` and `y` are pointers into **device** memory. A kernel cannot touch host memory.
- The body describes **one** thread's work: compute my index `i`, and handle element `i`.

The threads of a launch are organized in two levels. A launch creates a **grid** of **blocks**, and each block is a group of **threads**. The threads of one block run on the same SM and can cooperate through shared memory (module 6). Different blocks are independent and may run in any order. Each thread can read four built-in variables:

| Variable | Meaning |
|---|---|
| `threadIdx.x` | this thread's index within its block, from 0 to `blockDim.x - 1` |
| `blockIdx.x` | this block's index within the grid, from 0 to `gridDim.x - 1` |
| `blockDim.x` | the number of threads per block (the same for every block) |
| `gridDim.x` | the number of blocks in the grid |

(Each also has `.y` and `.z` parts, for 2D and 3D launches. Module 5 uses them for matrices.)

## The global index

The data is one long array, but each thread knows only its position *within its block*. To pick a unique element, it has to work out its position in the whole grid.

![A one-dimensional grid of four blocks, each of eight threads, laid over an array of 32 elements. Block 0 covers elements 0 to 7, block 1 covers 8 to 15, and so on. One thread is highlighted: block 2, thread 5, which lands on element 2 times 8 plus 5, which is 21. Below, the last block is shown running past the end of a 29-element array, with its last three threads marked as idle because they fail the bounds check.](/courses/gpu-cuda-fundamentals/02-indexing.svg)

Block 0 covers elements $0$ to $B-1$, block 1 covers $B$ to $2B-1$, and in general block $b$ starts at element $bB$, where $B$ is `blockDim.x`. Within its block, thread $t$ is $t$ elements past that start. So:

$$
i = \texttt{blockIdx.x} \times \texttt{blockDim.x} + \texttt{threadIdx.x}.
$$

You will write this line in nearly every kernel you ever write.

## How many blocks, and the bounds check

You choose the block size (256 is a sound default; module 3 explains the trade-offs), and then need enough blocks to cover $n$ elements. With $B$ threads per block you need the smallest $g$ with $gB \ge n$, which is $g = \lceil n / B \rceil$. In integer arithmetic this is always written:

$$
g = \left\lfloor \frac{n + B - 1}{B} \right\rfloor.
$$

Before opening it: why does adding $B - 1$ before a floor division give the ceiling?

> **Derivation (ceil-division):** Write $n = qB + r$ with $0 \le r < B$. If $r = 0$, then $n + B - 1 = qB + (B - 1)$, whose floor division by $B$ is $q = n/B$: correct, and no extra block. If $r \ge 1$, then $n + B - 1 = (q+1)B + (r - 1)$ with $0 \le r - 1 < B$, whose floor division is $q + 1$: exactly one more block for the $r$ leftover elements. So the $B - 1$ pushes any nonzero remainder over the next multiple of $B$, and a zero remainder not quite.

Unless $n$ is a multiple of $B$, the last block has threads with $i \ge n$. They must do nothing, and that is what `if (i < n)` is for. Without it they read and write past the end of your arrays. That rarely crashes, because the allocator hands out memory in larger chunks, so it silently corrupts whatever lives next door instead.

> **Pitfall:** The bounds check is not optional and not an optimization. A missing bounds check is the most common bug in CUDA code, and it usually corrupts neighbouring memory *without an error*. Two of this lab's checks exist to catch it: they place a guard region after the array and verify that nothing was written into it.

## Launching from Python

In a `.cu` file you would launch with CUDA's triple-chevron syntax, `saxpy<<<blocks, threads>>>(n, a, x, y)`. In this course CuPy is the host API, and each piece of CUDA's host side has a direct CuPy counterpart:

| CUDA C++ host code | CuPy |
|---|---|
| `cudaMalloc(&d, n * sizeof(float))` | `d = cp.empty(n, dtype=cp.float32)` |
| `cudaMemcpy(d, h, ..., cudaMemcpyHostToDevice)` | `d = cp.asarray(h)` (h a numpy array) |
| `cudaMemcpy(h, d, ..., cudaMemcpyDeviceToHost)` | `h = d.get()` |
| `saxpy<<<blocks, threads>>>(n, a, x, y)` | `saxpy((blocks,), (threads,), (np.int32(n), np.float32(a), x, y))` |
| `cudaDeviceSynchronize()` | `cp.cuda.Device().synchronize()` |

The kernel source is compiled once at the top of the lab with `cp.RawModule(code=SRC)`, and `MOD.get_function("saxpy")` hands back a launchable kernel. A compile error in your CUDA code shows up as a `CompileException` carrying the compiler's message and line number.

> **Pitfall:** Pass every scalar with the exact type the kernel declares: `np.int32(n)` for `int`, `np.float32(a)` for `float`. CuPy passes a plain Python `float` as a 64-bit `double`, and the kernel, expecting 4 bytes, reads only half of it. For `a = 2.5` that half happens to be all zeros, so SAXPY silently computes $0 \cdot x + y$ and returns `y` unchanged.

## A kernel that works for any grid: the grid-stride loop

One thread per element ties the size of the launch to the size of the data. A **grid-stride loop** breaks that tie. Each thread starts at its global index and then jumps ahead by the total number of threads in the grid, `blockDim.x * gridDim.x`, until it runs off the end:

```cuda
for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x)
    y[i] = a * x[i] + y[i];
```

If the grid happens to have at least $n$ threads, every thread runs the loop body at most once and this is the plain kernel again. If the grid is smaller, each thread handles several elements, spaced one grid-width apart. That spacing is deliberate: at every trip round the loop, the threads of the grid are once again touching consecutive elements, which module 5 will show is what memory hardware wants. It lets you launch a grid sized to the *machine* (a few blocks per SM) rather than to the data, and it is how most production elementwise kernels are written.

Try it: with 4 blocks of 256 threads and $n = 1{,}000{,}003$, how many elements does thread 0 of block 0 handle, and which is its last?

> **Answer:** The stride is $4 \times 256 = 1024$, so thread 0 handles $i = 0, 1024, 2048, \dots$ for as long as $i < 1{,}000{,}003$. The largest multiple of 1024 below that is $976 \times 1024 = 999{,}424$, so thread 0 handles $977$ elements (multiples $0$ through $976$), the last being $999{,}424$.

## What to implement

Six TODOs, in the `SRC` string and the Python below it. A good order is 1, 4, 2, 6, 3, 5:

1. **`write_index` kernel**: compute the global index and, if it is in bounds, write `out[i] = i`.
2. **`saxpy` kernel**: the same index and bounds check, then `y[i] = a * x[i] + y[i]`.
3. **`saxpy_grid_stride` kernel**: the loop above.
4. **`ceil_div(n, b)`**: the block count, in integer arithmetic.
5. **`saxpy_bytes(n)`**: the bytes SAXPY moves between DRAM and the SMs for `n` floats. Count reads and writes.
6. **`run_saxpy(a, x, y)`**: launch `saxpy` with enough blocks to cover `x.size` elements, passing correctly typed scalars.

The starter runs as it is and prints a `False` or "not implemented" for everything, which is a good first Run to confirm your setup (the first run downloads about 150 MB of packages).

**What the checks pin.** The four `blocks for n=...` lines test ceil-division at its edges: a single element, exactly one block's worth, one element over, and a large odd `n`. The index kernel must cover all 1,000 elements of a 1,000-element array launched with 4 blocks of 256 (1,024 threads), and must write nothing into a guard region past the end. SAXPY must match numpy at $n = 1$ (a single element, in a block of 256 threads) and at $n = 1{,}000{,}003$, and must also leave a guard region untouched. The grid-stride version must be correct both with far too few blocks (4 blocks for a million elements) and with far too many (64 blocks for 1,000 elements).

## Timing it: predict first

Once the checks pass, stderr prints timings for a 67-million-element SAXPY (256 MB per array). Before you look, commit to three predictions:

1. What bandwidth will SAXPY reach, compared with a plain device-to-device copy on the same card?
2. In a sweep of block sizes from 32 to 1024 threads, which block size is the odd one out?
3. The grid-stride kernel is timed with 1, 4, 16 and 64 blocks per SM. Does the number of blocks matter, if every element is processed either way?

Here is what the reference RTX 2070 SUPER printed, typically. Your card's absolute numbers will differ, so compare the shapes.

- **The wrong stopwatch.** A CPU timer around the launch, with no synchronize, reads a few tens of microseconds. GPU events read about 2,200 µs. Kernel launches are **asynchronous**: the launch call puts the kernel in the GPU's queue and returns at once, so a CPU timer measures only the call itself. `gpu_time` records **events** into the GPU's queue before and after the work, and the GPU timestamps them when it actually reaches them.
- **SAXPY runs at copy speed.** About 365 GB/s, the same as a plain copy on the same card timed in the same run. (Both drift by 5–10% between sessions, since the card's clocks depend on temperature and on whatever else is using it, which is why the lab always times a copy alongside your kernel.) Module 1's arithmetic said SAXPY is 100 times below the ridge point, so memory is the only thing that matters, and SAXPY moves its 12 bytes per element as fast as the card can move bytes. There is nothing left to optimize in this kernel.
- **Block size barely matters, except at 32.** From 64 to 1024 threads per block, SAXPY holds about 355–375 GB/s. At 32 threads per block it drops to about 310. Part of the reason is a hardware limit: an SM can hold at most 16 blocks at once, so with 32-thread blocks it holds at most $16 \times 32 = 512$ threads, half its capacity. Module 3 turns that into a general rule, *occupancy*, and then measures that it is not the whole story.
- **Too few threads starve the memory system.** Grid-stride with one block per SM (256 threads per SM, 10,240 in total) reaches only about 240–245 GB/s, while 64 blocks per SM recovers about 345–355. Every element is processed either way, and the difference is how many bytes are in flight at once. Module 1's Little's law asked for about 134 KB outstanding. On each trip round the loop a thread has two independent 4-byte loads in flight, `x[i]` and `y[i]`, so 10,240 threads keep about $10{,}240 \times 8 \approx 82$ KB outstanding. That is roughly 60% of what Little's law asked for, and the measured bandwidth is roughly two-thirds of copy speed.

That last result is the whole of module 1 in one number: the GPU hides latency with parallelism, and when you take the parallelism away, the latency shows.
