# Deeper: Where the Numbers Come From

The main article leaned on a handful of numbers: 300 ns to DRAM, 448 GB/s, 9.1 TFLOP/s, 40,960 resident threads. Numbers you cannot rederive are numbers you will misremember, so this page shows where each one comes from, how the measured ones were measured, and why a real kernel never quite reaches the spec-sheet ones.

## Little's law in three lines

Little's law sounds like an empirical rule of thumb, but it is an accounting identity, and the proof is short enough to carry around.

Watch a system for a long time $T$. Let $N(t)$ be the number of items inside it at time $t$ (bytes requested but not yet delivered), and suppose $A$ items pass through in total.

> **Derivation (Little's law):** Compute the area under $N(t)$ in two ways. Integrating over time gives $\int_0^T N(t)\,dt = \bar N \, T$, where $\bar N$ is the average number in flight. Alternatively, each item contributes 1 to $N(t)$ for exactly as long as it is inside, so the same area is the sum of every item's time inside, $A \bar W$, where $\bar W$ is the average latency. Setting them equal: $\bar N \, T = A \bar W$, so $\bar N = (A/T)\,\bar W$. And $A/T$ is the throughput. Hence $\bar N = \text{throughput} \times \text{latency}$.

Nothing about queues, distributions or scheduling was assumed, which is why the law applies equally to memory systems, instruction pipelines, and module 3's question of how many warps an SM needs.

## Measuring latency with a pointer chase

A GPU is designed to overlap loads, so timing a million loads and dividing by a million measures *throughput*, not latency. To measure latency you must stop the loads from overlapping. The standard trick makes each load's address depend on the previous load's value:

```cuda
unsigned p = start;
for (int s = 0; s < steps; ++s) p = next[p];   // cannot issue load s+1 until load s returns
```

The `next` array holds a random cycle through the buffer, visiting one element per 128-byte line so that no two consecutive loads share a cache line, and in random order so that no hardware prefetcher can guess the next address. One thread runs the loop and the kernel is timed. Varying the buffer size picks which level of the hierarchy answers:

| Buffer size | What serves the loads | Measured per load (reference card) |
|---|---|---|
| 8 KB | L1 | ~25 ns (~40 cycles) |
| 1 MB | L2 (4 MB) | ~140–180 ns (~290 cycles) |
| 256 MB | DRAM | ~270–300 ns (~480 cycles) |

Cycles were read with the kernel-side counter `clock64()` and nanoseconds from GPU events; the two agree at a clock of about 1.6 GHz during the run. The L2 and DRAM figures include address translation (TLB) misses, which a random walk over a large buffer provokes on purpose. Microbenchmark papers that avoid those misses report somewhat lower raw numbers. For Little's law the figure you want is the one a real scattered load pays, so the course uses about 300 ns.

## Where 448 GB/s comes from, and why you get 340–390

Peak DRAM bandwidth is simple arithmetic on the memory interface. The card's GDDR6 has a 256-bit bus, and each pin transfers at 14 Gbit/s:

$$
\frac{256\ \text{bits}}{8\ \text{bits/byte}} \times 14 \times 10^9\ \text{transfers/s} = 448 \times 10^9\ \text{bytes/s}.
$$

A 256 MB device-to-device copy on the reference card measured 340–390 GB/s, 75–87% of that, depending on the session: the card's clocks vary with temperature and with whatever else (here, the desktop) is using it. The gap is normal and has several sources: DRAM must periodically refresh its cells, switching between reads and writes costs bus turnaround time, and opening a new DRAM row has overhead. Treat roughly 80% of peak as "this kernel is at the bandwidth ceiling". When the labs report bandwidth, compare against what a plain copy achieves on *your* card, which is the practical ceiling.

## Where 9.1 TFLOP/s comes from, and why cuBLAS gets 6.2

$$
2560\ \text{lanes} \times 2\ \tfrac{\text{FLOP}}{\text{FMA}} \times 1.77 \times 10^9\ \tfrac{\text{FMA}}{\text{lane}\cdot\text{s}} \approx 9.06 \times 10^{12}\ \text{FLOP/s}.
$$

Counting an FMA as two FLOPs is the universal convention, and it is why peak numbers assume every instruction is an FMA. NVIDIA's own large single-precision matrix multiply (cuBLAS SGEMM, $4096 \times 4096$) reached 6.2 TFLOP/s on the reference card, about 68% of that peak. Part of the gap is that the clock in the formula is the rated *boost* clock, and a GPU running flat out lowers its clock to stay inside its power and temperature limits. The pointer-chase run above saw about 1.6 GHz. Spec-sheet FLOPs are an upper bound that real code approaches, never a promise.

The card also has **tensor cores**, units that multiply small matrix tiles in half precision in a single instruction. The same cuBLAS benchmark in FP16 reached 32 TFLOP/s, five times the FP32 figure. Module 11 comes back to why every modern deep-learning matmul is routed through them.

## Compute capability

Every NVIDIA GPU has a **compute capability**, a version number for its feature set and limits. The RTX 2070 SUPER is **7.5** (the Turing architecture). The CUDA C++ Programming Guide has a table, indexed by compute capability, of exactly the limits this course uses: 32 threads per warp, at most 1,024 threads per block, at most 1,024 threads and 16 blocks resident per SM, 64K registers per SM, and up to 64 KB of shared memory per SM. When a later module says "the SM can hold at most…", that table is the source, and if your card differs, your compute capability tells you where to look it up. CuPy reports it as `cp.cuda.Device().compute_capability`.

## A little history

GPUs were fixed-function graphics pipelines until the early 2000s, when their shading stages became programmable. Researchers soon noticed that a pixel shader is a program run once per pixel, massively in parallel, and began disguising general computations as graphics: matrices stored as textures, results "rendered" into an off-screen image. That was *GPGPU*, and it was miserable to program. NVIDIA introduced CUDA alongside the GeForce 8800 GTX (the G80 chip) in late 2006, and the first public toolkit followed in 2007. CUDA exposed the same parallel hardware as C with a few extensions and dropped the graphics disguise entirely. The programming model you will learn next module (grids of blocks of threads, shared memory, barriers) has been essentially stable since then. The hardware underneath has changed enormously, but the model has held up.
