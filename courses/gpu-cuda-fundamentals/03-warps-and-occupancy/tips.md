# A Self-Test Before You Move On

Answer without looking, then check against the reading. Each one is a question the next quiz, or a later lab, will lean on.

1. A block has dimensions $(16, 16)$. Which warp is thread $(x, y) = (5, 9)$ in, and which lane?
2. Why does a branch on `threadIdx.x % 2` cost about twice as much as a branch on `(threadIdx.x / 32) % 2`, when each thread does the same work either way?
3. A warp issues 8 instructions per DRAM load, and the load takes about 480 cycles. How many warps per scheduler would it take to keep the scheduler busy, and can an SM on the reference card provide that?
4. Name the four per-SM limits on compute capability 7.5 and their values. Which one binds for 32-thread blocks?
5. A kernel uses 80 registers per thread with 256-thread blocks. What is its occupancy?
6. How can a kernel at 25% occupancy match a kernel at 100% on a memory-bound copy?

> **Answer:** (1) Linear index $5 + 9 \times 16 = 149$, so warp $\lfloor 149 / 32 \rfloor = 4$, lane $149 - 128 = 21$. (2) Divergence is per warp: the lane-parity branch splits every warp, which then issues both paths; the warp-parity branch splits none. (3) $1 + 480/8 = 61$ warps per scheduler; an SM holds at most 32 warps, 8 per scheduler, so no, and the kernel will be memory-bound. (4) 1,024 threads, 16 blocks, 65,536 registers, 64 KB shared memory; the 16-block limit, which caps 32-thread blocks at 16 warps. (5) A warp needs $80 \times 32 = 2{,}560$ registers, a block $8 \times 2{,}560 = 20{,}480$, and $\lfloor 65{,}536 / 20{,}480 \rfloor = 3$ blocks, so 24 warps, 75%. (The finer per-processing-block rule of the Theory tab gives the same: 6 warps per quarter, 24 per SM.) (6) Little's law counts bytes in flight, not warps: each thread issues several independent loads, so fewer warps keep as many bytes outstanding.

# Habits

**Make block sizes a multiple of 32, and start at 256.** Anything else wastes lanes in the last warp of every block. Below 64 threads per block, the 16-blocks-per-SM limit caps occupancy, and on the reference card 32-thread blocks were measurably slower even when occupancy was not the reason.

**Ask the compiler what it did.** After `MOD.get_function(...)`, print `k.num_regs`, `k.local_size_bytes` and `k.max_threads_per_block`. A nonzero `local_size_bytes` means values spilled out of registers into per-thread memory in DRAM: forcing a 96-accumulator kernel down to 73 registers on the reference card produced 280 bytes of spill per thread. A `max_threads_per_block` below 1,024 means large blocks will fail to launch with `CUDA_ERROR_LAUNCH_OUT_OF_RESOURCES`, which is what a 1,024-thread launch of a 72-register kernel did.

**Compute occupancy before tuning for it.** Take the minimum over threads, blocks, registers and shared memory, or ask `driver.occupancyMaxActiveBlocksPerMultiprocessor`. Then ask whether it matters: a memory-bound kernel needs enough bytes in flight, and a kernel with independent work per thread may need far fewer warps than 32.

**Make branches warp-uniform when they are in a hot loop.** Arrange data so that the condition flips on multiples of 32 threads, or sort work so neighbouring threads take the same path. Do not bother for a bounds check or a one-line `if`; the compiler may predicate it anyway, and it costs at most one warp.

**Predict, then measure.** Every rule on this page has exceptions that only a measurement will show. The 32-thread SAXPY is one: occupancy predicted part of the loss and a timing found the rest.

# Further Reading

- NVIDIA, *CUDA C++ Programming Guide*: "SIMT Architecture" and "Hardware Multithreading" in the Hardware Implementation chapter (warps, active masks, independent thread scheduling, how resident blocks are limited); "Multiprocessor Level" under Performance Guidelines (the 4-cycle arithmetic latency and the warps needed to hide it); the compute-capability table for the limits.
- NVIDIA, *Turing Tuning Guide*: the short list of what changed for compute capability 7.5, including occupancy limits and the unified L1/shared memory.
- NVIDIA, *Turing Architecture Whitepaper* (2018): the SM diagram showing four processing blocks, each with its own warp scheduler and 16,384-register file.
- Vasily Volkov, *Better Performance at Lower Occupancy*, GTC 2010: the talk that made the case for ILP over occupancy: fewer threads, each with more independent work in registers, can beat more threads. His 2016 thesis, cited in module 1, develops the latency-hiding model in full.
- NVIDIA, *Nsight Compute* documentation: the Occupancy section, for theoretical against achieved occupancy on your own kernels.
