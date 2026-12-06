# Deeper: What Happens Between Your String and the SM

The lab hid a lot behind two calls, `cp.RawModule(code=SRC)` and `kernel(grid, block, args)`. None of it is magic, and several of the most confusing CUDA behaviours (errors reported on the wrong line, timings that make no sense, crashes only on large inputs) are easy to understand once you know what those calls do.

## From source to SASS

CUDA C++ is compiled in two stages. The front end turns your source into **PTX**, NVIDIA's portable virtual instruction set, a kind of assembly for an idealized GPU. PTX is then compiled into **SASS**, the real machine code for one specific architecture: `sm_75` for the reference card's compute capability 7.5. Offline, `nvcc` does both steps and bakes the result into your executable. In the labs, NVRTC (NVIDIA's runtime compiler library, shipped as a pip wheel) does the same job while your Python program runs, and CuPy loads the resulting binary onto the GPU. CuPy caches compiled kernels on disk, keyed by the source text, so a second Run with an unchanged kernel skips compilation.

This matters in two practical ways. First, a compile error in `SRC` surfaces as a `CompileException` when the module is built, before any check runs, and the line number in the message counts from the top of the `SRC` string, not the top of the Python file. Second, the same kernel source runs unchanged in a `.cu` file compiled with `nvcc`. Nothing you write in these labs is CuPy-specific except the launch syntax.

## Launches are asynchronous, and so are errors

When the host launches a kernel, the driver appends it to a queue (a **stream**, module 12) and returns immediately, typically within a few microseconds. The GPU works through the queue on its own schedule. This is why a CPU stopwatch around a launch measures almost nothing, and it has a less obvious consequence: **if a kernel faults** (reads an address that isn't allocated, for instance), the host does not find out at the launch. It finds out at the next call that waits for the GPU, which may be a `.get()` or a synchronize several lines later, or even in a different check. In a traceback, the line that raised is where the error was *noticed*, not where it happened. Worse, a fault breaks the whole CUDA context, so every GPU call after it fails too.

When a lab starts failing everywhere at once, scroll up to the *first* error on stderr. When you need to know which kernel faulted, add `cp.cuda.Device().synchronize()` straight after each suspect launch, so the error is reported there.

## Timing with events

A CUDA **event** is a marker you record into the queue. When the GPU reaches it, it stamps the current time. `cp.cuda.get_elapsed_time(start, stop)` returns the milliseconds between two stamps, at a resolution of about half a microsecond. Because the stamps are taken by the GPU in queue order, they bracket exactly the work between them, however far ahead the CPU has run. `gpu_time` in the lab does three more things that any honest benchmark needs:

- **A warm-up call** before timing. The first launch of a kernel pays one-off costs: loading the compiled module, and in general first-touch effects in memory.
- **Several repetitions** between one pair of events, so launch gaps and timer resolution are averaged away.
- **`stop.synchronize()`** before reading the result, because the stop event is only meaningful once the GPU has actually reached it.

## Effective bandwidth

The lab reports **effective bandwidth**: the bytes your algorithm *must* move, divided by the time taken. For SAXPY that is $12n$ bytes (read `x[i]` and `y[i]`, write `y[i]`). It deliberately ignores what the hardware actually transferred, which can be more (wasted bytes in partly used memory transactions, the subject of module 5) or less (hits in the L2 cache). Effective bandwidth answers the question you care about: how close is this kernel to the fastest any kernel doing this job could be? Comparing it with a plain copy on the same card calibrates the answer, because a copy moves bytes and does nothing else.

## Grids in two and three dimensions, and their limits

A launch's grid and blocks can be 1D, 2D or 3D. CuPy takes tuples: `kernel((gx, gy), (bx, by), args)`. Within the kernel, a 2D global position is two copies of the 1D formula:

```cuda
int col = blockIdx.x * blockDim.x + threadIdx.x;
int row = blockIdx.y * blockDim.y + threadIdx.y;
```

The dimensions are a convenience for indexing, not a different kind of hardware parallelism: a 2D block of $16 \times 16$ threads is 256 threads, exactly like a 1D block of 256. The limits for compute capability 7.5 (from the CUDA C++ Programming Guide) are:

| Limit | Value |
|---|---|
| threads per block (product of all three dimensions) | 1,024 |
| block dimensions $(x, y, z)$ | at most $(1024, 1024, 64)$ |
| grid dimensions $(x, y, z)$ | at most $(2^{31} - 1, 65535, 65535)$ |

## The index can overflow

`blockIdx.x` and `blockDim.x` are 32-bit **unsigned** integers, and their product is computed in 32 bits. A grid can have up to $2^{31} - 1$ blocks, so for an array of more than about 2.1 billion elements (8 GB of floats, and cards with that much memory are common) the product wraps around and `int i` goes silently wrong. Kernels meant for arbitrarily large arrays compute the index in 64 bits:

```cuda
long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
```

A grid-stride loop with a modest grid sidesteps most of the problem, because its starting indices stay small, although `i` itself must still be wide enough to reach `n`.

## `const` and `__restrict__`

SAXPY declares `x` as `const float*`, a promise that the kernel does not write through it. Adding `__restrict__` (`const float* __restrict__ x`) makes a stronger promise: no other pointer argument aliases the same memory. With that guarantee the compiler may reorder loads and stores more freely, and may route read-only data through the SM's read-only data path. For a memory-bound kernel like SAXPY it changes little, but in kernels that do real work per load it can matter, and you will see it in production code everywhere. It is a promise, not a check: if the pointers *do* overlap, the results are undefined.
