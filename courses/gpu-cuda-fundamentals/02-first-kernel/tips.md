# Debugging Guide

Every symptom below was produced by running that exact bug against this lab.

**`index kernel writes nothing past n: False`, and everything else passes.** Your `write_index` has no bounds check, or checks `i <= n`. The grid has 1,024 threads for 1,000 elements, and the last 24 wrote their indices into the guard region. Nothing crashed, which is exactly why the check exists.

**`saxpy writes nothing past n: False`, and the two `saxpy matches numpy` lines pass.** The same missing bounds check, this time in `saxpy`. The comparison checks only look at the first `n` elements, which are correct; the damage is all past the end.

**`blocks for n=257, 256 threads: 1`, plus `index kernel covers every element: False` and `saxpy matches numpy (n=1000003): False`.** `ceil_div` uses plain floor division, `n // b`, which drops the leftover elements' block. The `n=1` line shows `0`, yet the `n=1` SAXPY check still passes. That is a CuPy quirk: asked to launch zero blocks, it launches one, whereas CUDA's own launch call would reject a zero-sized grid with an invalid-configuration error. Use `(n + b - 1) // b`.

**`index kernel covers every element: False` but the guard check passes.** The index ignores the block: `int i = threadIdx.x;`. Every block writes over elements 0–255, so elements from 256 upward are never written.

**Both `saxpy matches numpy` lines are `False`, and the grid-stride lines pass.** Your `run_saxpy` passes `a` as a plain Python `float`. CuPy sends it as an 8-byte `double`; the kernel reads 4 bytes of it, which for `a = 2.5` are all zero bits, so `y` comes back unchanged. Wrap it: `np.float32(a)`. (A plain Python `int` for `n` happens to work, because the kernel reads the low 4 bytes of the 8-byte integer. Pass `np.int32(n)` anyway; correct by coincidence is not correct.) The grid-stride checks pass because the harness launches that kernel itself, with typed scalars.

**Both grid-stride lines are `False`.** The stride is wrong. `i += blockDim.x` or `i += gridDim.x` makes threads in different blocks visit the same elements, so some elements are updated several times. The stride must be the total thread count of the grid, `blockDim.x * gridDim.x`.

**`CompileException: ...(20): error: expected a ";"`.** A syntax error in your CUDA source. The program stops before any check runs, because the module is compiled at the top of the file. The number in parentheses is the line within the `SRC` string, counting its first (empty) line as line 1.

**Everything after some point is `False`, with CUDA errors on stderr.** A kernel faulted, which breaks the CUDA context for every later call. Only the first error on stderr is real. See the Theory tab, "Launches are asynchronous, and so are errors".

# Habits Worth Keeping

- **Write the bounds check before the body.** `int i = ...; if (i >= n) return;` as the first two lines of every one-thread-per-element kernel, before you think about what the kernel does.
- **Type every scalar at the launch.** `np.int32`, `np.float32`. The kernel's signature is the contract, and nothing checks it for you.
- **Never time without synchronizing.** Either events (`gpu_time`) or a `synchronize()` before stopping a CPU timer. A number without one of those is the launch cost, not the kernel.
- **Test sizes that are not multiples of the block size.** 1, a block plus one, and a large odd number. Round numbers hide exactly the bugs that matter.

# Further Reading

- NVIDIA, *CUDA C++ Programming Guide*, "Programming Model" (kernels, thread hierarchy) and "Asynchronous Concurrent Execution".
- Mark Harris, "An Even Easier Introduction to CUDA" (NVIDIA Technical Blog, 2017): the same first kernel written with `nvcc` and unified memory, a useful contrast to this lab's explicit copies.
- Mark Harris, "CUDA Pro Tip: Write Flexible Kernels with Grid-Stride Loops" (NVIDIA Technical Blog, 2013).
- CuPy documentation, "User-Defined Kernels", section on raw kernels: the reference for `RawKernel` and `RawModule`.
