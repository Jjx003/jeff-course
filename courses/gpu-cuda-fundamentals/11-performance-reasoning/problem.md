# Reasoning About Performance: The Roofline

You have now written six kinds of kernel: SAXPY, a strided gather, a transpose, a reduction, a softmax fused and unfused, and a matrix multiply naive and tiled. Each time the lab printed a number, you had to decide whether it was good. SAXPY at 370 GB/s is excellent; a tiled matmul at 1.2 TFLOP/s is poor; but why, and poor compared with what? And, the question that matters when a real kernel is slow, what should you change?

This module turns those judgements into a single picture, the **roofline**, and a procedure for reading it. Then it uses the picture to explain the biggest gap the course has left open, between your tiled matmul and cuBLAS, and ends with the two profilers that measure what the model predicts.

## Two ceilings, one bound

Module 1 introduced the two rates every kernel is limited by: the card's arithmetic throughput (9.1 TFLOP/s in FP32 on the reference RTX 2070 SUPER) and its DRAM bandwidth (448 GB/s). A kernel performs some number of FLOPs, $F$, and must move some number of bytes, $Q$, between DRAM and the chip. Its **arithmetic intensity** is their ratio, $I = F/Q$, in FLOPs per byte.

Before opening it: using only those two rates, what is the highest FLOP rate a kernel of intensity $I$ can possibly achieve?

> **Derivation (the roofline bound):** The kernel cannot finish its arithmetic faster than the lanes allow, so its time $t \ge F / P$, where $P$ is the peak FLOP rate. It cannot finish its traffic faster than DRAM allows, so $t \ge Q / B$, where $B$ is the bandwidth. Both hold, so $t \ge \max(F/P,\ Q/B)$, and the achieved FLOP rate is
>
> $$\frac{F}{t} \;\le\; \min\!\left(P,\ \frac{F}{Q} B\right) \;=\; \min(P,\ I \cdot B).$$

That is the whole model. Attainable performance is the lower of a flat ceiling at the peak FLOP rate and a slanted one, $I \times B$, that rises with intensity. The two meet at the **ridge point**, $I = P/B = 9.1 \times 10^{12} / 448 \times 10^{9} \approx 20$ FLOP per byte. A kernel to the left of the ridge is **memory-bound**: the best it can do is set by bandwidth. A kernel to its right is **compute-bound**: the arithmetic lanes are the limit.

The picture is drawn on log-log axes, for a practical reason and a pleasant one. Practically, the course's kernels span intensities from 0.16 to 680 FLOP per byte and speeds from under 60 GFLOP/s to 6 TFLOP/s, which no linear axis can show at once. And on log-log axes the slanted ceiling $I \cdot B$ becomes a straight line of slope 1, because $\log(I B) = \log I + \log B$: changing the bandwidth slides it up or down without changing its angle. That shape is where the name comes from.

The bound uses the spec-sheet bandwidth, which no kernel reaches. In the run plotted on this page, a plain device-to-device copy (CuPy's) moved 358 GB/s; across sessions on the reference card it has ranged from about 340 to 390, because the card's clocks and the rest of the desktop vary. That copy speed is the practical slanted ceiling, 75 to 87% of the spec, and the figure draws it dashed just under the real one. (A simple hand-written streaming kernel can match it or edge slightly past it; treat it as "about where the ceiling is", not as a hard limit.)

## Which bytes count

The intensity depends on what you count as $Q$, and there are two sensible answers.

- **Ideal bytes**: what the algorithm must move, at minimum. Every input read once, every output written once. For SAXPY that is 12 bytes per element: read $x$ and $y$, write $y$.
- **Actual bytes**: what the kernel really transfers between DRAM and the chip. It is larger whenever data is fetched more than once, or fetched in 32-byte sectors of which only a few bytes are used.

The strided gather of module 5 is the clean example. At stride 8, the ideal traffic is 8 bytes per element (one read, one write), but each 4-byte read drags in a 32-byte sector nobody else uses, so the actual traffic is several times higher, and the kernel's bandwidth measured against the ideal bytes collapses. Actual traffic can also be *lower* than a naive count, because caches serve repeats; the naive matmul below is the example.

This page plots every kernel at its **ideal** intensity. That puts the dot where the *algorithm* allows it to be, so the distance to the roof measures how much the implementation wastes, whether in extra bytes, idle lanes or anything else. A profiler (last section) measures the actual bytes, which tells you *which* of those wastes it is.

One consequence deserves care: the ideal bytes belong to an implementation's kernels, not to the abstract math. Softmax written as five CuPy operations, as in module 9 (max, subtract, exp, sum, divide, each its own kernel with its own intermediate array), must move 32 bytes per element. Fused into one kernel it moves 8. Same math, different ideal intensity. That is the whole point of fusion.

> **Key idea:** Compute the intensity before you optimize. Count FLOPs and ideal bytes, divide, compare with 20. If the answer is 0.25, no amount of cleverness with the arithmetic will help; if it is 300, bandwidth tricks are beside the point.

## The course's kernels on the roofline

Every kernel below was measured on the reference card by a single script that implements a simple version of each (median of five trials, GPU warmed up first). In an earlier session every number came out 5 to 10% higher, the copy included (385 GB/s), so trust the comparisons (between kernels, and against the copy) more than the absolute rates: those held steady. FLOP counts use the usual convention: a multiply-add is 2, and for softmax each element costs 5 operations (a compare for the max, a subtract, an exp, an add for the sum and a multiply to normalize).

![A log-log roofline plot for the reference RTX 2070 SUPER. The x axis is arithmetic intensity in FLOPs per byte from 0.03 to 3000, the y axis measured GFLOP/s from 20 to 20,000. A solid roof rises along the DRAM bandwidth line of 448 GB/s and flattens at the FP32 peak of 9.1 TFLOP/s at a ridge of about 20 FLOP per byte; a dashed line just below marks a measured copy at 358 GB/s. SAXPY (62 GFLOP/s at 0.17), the unfused softmax (57 GFLOP/s at 0.16), the reduction (84 GFLOP/s at 0.25) and the fused softmax (211 GFLOP/s at 0.63) sit just under the slanted roof, with an arrow from the unfused softmax to the fused one. The naive and tiled matmuls sit far to the right at 341 FLOP per byte but low, at 680 and 1,140 GFLOP/s; hollow twins at 0.25 and 4 FLOP per byte show the same speeds counted at the load instructions, the naive one above the DRAM roof. Grey cuBLAS points sit at 3.5 TFLOP/s for n = 1024 and 6.2 TFLOP/s for n = 4096, the latter close to the flat roof.](/courses/gpu-cuda-fundamentals/11-roofline.svg)

| Kernel (module) | FLOP | Ideal bytes | Intensity | Measured | Roof at that intensity | Fraction of roof |
|---|---|---|---|---|---|---|
| SAXPY (2) | 2 per element | 12 per element | 0.17 | 62 GFLOP/s | 75 GFLOP/s | 83% |
| reduction (8) | 1 per element | 4 per element | 0.25 | 84 GFLOP/s | 112 GFLOP/s | 75% |
| softmax, unfused (9) | 5 per element | 32 per element | 0.16 | 57 GFLOP/s | 70 GFLOP/s | 81% |
| softmax, fused (9) | 5 per element | 8 per element | 0.63 | 211 GFLOP/s | 280 GFLOP/s | 75% |
| matmul, naive (10), $n = 2048$ | $2n^3$ | $12n^2$ | 341 | 0.68 TFLOP/s | 9.1 TFLOP/s | 7.5% |
| matmul, tiled (10), $n = 2048$ | $2n^3$ | $12n^2$ | 341 | 1.14 TFLOP/s | 9.1 TFLOP/s | 12.5% |
| cuBLAS SGEMM, $n = 4096$ | $2n^3$ | $12n^2$ | 683 | 6.2 TFLOP/s | 9.1 TFLOP/s | 68% |

(cuBLAS was measured on the same card with the cuBLAS library installed separately; the course's labs do not download it.)

Before opening it: where does the matmul's ideal intensity of 341 come from, and why does it grow with $n$?

> **Derivation (matmul's ideal intensity):** For $n \times n$ matrices the FLOPs are $2n^3$. The minimum traffic reads $A$ and $B$ once and writes $C$ once: $3n^2$ floats, $12n^2$ bytes. So $I = 2n^3 / 12n^2 = n/6$, which is 341 at $n = 2048$ and 683 at $n = 4096$. Every input element takes part in $n$ multiply-adds, so the reuse available grows with the size: the bigger the matmul, the more compute-bound it can be. Elementwise kernels have no reuse at all, and their intensity is a fixed small constant.

Read the plot in two groups.

**The streaming kernels are done.** SAXPY, the reduction and both softmaxes all sit at 75 to 83% of the slanted roof, which is to say at about the speed of a plain copy (80% of the spec in this run). There is nothing left to gain by tuning them in place. The only way up is to the *right*: move fewer bytes for the same work. That is exactly what fusing the softmax did. It cut the traffic from 32 to 8 bytes per element, 4 times, and it ran 3.7 times faster, while staying at much the same fraction of the roof. Fusion does not make a kernel more efficient at moving bytes; it removes bytes.

**The matmuls are nowhere near either roof.** At 341 FLOP per byte, the ideal matmul is far to the right of the ridge, so DRAM bandwidth is not what limits it: the roofline says 9.1 TFLOP/s is attainable, and cuBLAS gets 68% of it. The naive kernel gets 7.5%. The hollow teal points explain why the naive kernel is still as fast as it is. Counted at its load instructions, which fetch 8 bytes per multiply-add, its intensity is 0.25, and at that intensity DRAM could support only 112 GFLOP/s. Yet it runs at 680. A point above the roof is impossible unless most of the bytes it counts never came from DRAM: the caches are serving them, as module 10 derived.

The kernels that do no arithmetic at all (the copy, the gather, the transpose) have an intensity of zero and cannot appear on a logarithmic axis. Their roofline is just the bandwidth ceiling, so judge them by bandwidth directly.

![A horizontal bar chart of achieved bandwidth on the reference card, counting only ideal traffic, against a dashed spec line at 448 GB/s. CuPy's device copy reaches 358 GB/s; SAXPY 374; the strided gather 383 at stride 1, 78 at stride 8 and 43 at stride 32; the naive transpose 143 and the tiled, padded transpose 342; the reduction 336; the unfused five-operation softmax 364, credited with the 32 bytes per element its five kernels move, and the fused softmax 337, credited with 8.](/courses/gpu-cuda-fundamentals/11-bandwidth.svg)

(The transposes here use $32 \times 8$ blocks on a $4096 \times 4096$ matrix, so they do not reproduce module 6's $8192 \times 8192$ numbers exactly; module 6's Theory tab shows how much block shape and matrix shape move a transpose.)

## What the dot tells you to do

Where a kernel sits relative to the roofs is a diagnosis, and each region has its own remedies.

1. **Under the slanted roof and close to it** (SAXPY, the reduction, the softmaxes). You are memory-bound and moving your bytes efficiently. Move fewer: fuse neighbouring kernels so intermediates never touch DRAM, tile so inputs are reused from shared memory, or use a smaller data type (FP16 or BF16 halves the bytes of every tensor).
2. **Under the slanted roof and far below it.** You are memory-bound in principle but wasting traffic: actual bytes far above the ideal. Look at the access pattern first: uncoalesced accesses (module 5), strided gathers, a transpose without tiling (module 6), data read several times by different kernels.
3. **Near the flat roof** (cuBLAS). You are compute-bound and using the lanes well. Do fewer FLOPs (a better algorithm, skipping known zeros, avoiding recomputation), or use faster FLOPs: tensor cores and lower precision, below.
4. **Far below both** (the matmuls). Neither ceiling is binding, so the limit is something the roofline does not model: too few threads to hide latency, low occupancy, barriers that make warps wait, too many instructions per useful FLOP, or, for tiny kernels, launch overhead (module 12). This is where a profiler earns its keep.

Try it: a LayerNorm-like kernel reads 4 bytes and writes 4 bytes per element and does about 8 FLOPs per element. Suppose it runs at 250 GFLOP/s on the reference card. Which region is it in, and what would you try?

> **Answer:** Intensity $8/8 = 1$ FLOP per byte, so the slanted roof there is $448$ GFLOP/s (about 360 in practice). 250 GFLOP/s is about 250 GB/s of ideal traffic, 70% of a copy: region 2, moderately below the roof. Check the access pattern and whether it reads its input twice (once for the mean and variance, once to normalize). If it does, the actual traffic is 12 bytes per element, not 8, and 250 GB/s of ideal traffic is really 375 GB/s of actual traffic, at the ceiling. The fix is then to keep the row on-chip between the two passes, as the fused softmax does.

## Why cuBLAS beats a shared-memory tile

cuBLAS reached 6.2 TFLOP/s on the reference card, five times the tiled kernel of module 10. None of the reasons is magic, and each is a direct application of an idea from this course. Module 10's Theory tab found the tiled kernel's real limit: its inner loop issues two shared-memory loads for every FMA, and shared memory can feed at most half a warp-wide FMA per clock, which caps that loop at about a quarter of peak. Everything below attacks that ratio or hides a latency.

![A four-level stack. Grid: C is cut into 128 by 128 block tiles, one thread block per tile, with a note that each value loaded from global memory is reused 128 times. Block tile: A and B panels, 128 by 8 and 8 by 128, are staged in shared memory each step, 8 KB. Warp tile: each of 8 warps owns 32 by 64 of the block's outputs. Thread tile, highlighted: each thread holds 8 by 8 outputs in registers, and per step of k its 8 plus 8 shared loads feed 64 FMAs, a reuse of 8 per load against 1 in module 10.](/courses/gpu-cuda-fundamentals/11-register-tiling.svg)

**Register tiling.** Module 10 gave each thread one output. Give it an $8 \times 8$ block of outputs instead, held as 64 accumulators in registers. At each step of $k$ the thread loads 8 values of the $A$ tile and 8 of the $B$ tile from shared memory into registers, then performs all 64 multiply-adds between them.

Before opening it: how many FMAs per shared-memory load is that, compared with module 10?

> **Derivation (register-level reuse):** Per step of $k$: 16 shared loads and $8 \times 8 = 64$ FMAs, so 4 FMAs per load. Module 10's inner loop did 1 FMA per 2 loads, 0.5 per load. That is 8 times less shared-memory traffic per FLOP. In general, a $t \times t$ thread tile does $t^2$ FMAs per $2t$ loads, a ratio of $t/2$ that grows with the tile, exactly as the block tile's reuse of global loads grew with its edge in module 10.

The price is registers: 64 accumulators plus 16 operands and addresses put a thread at around 100 registers or more, so fewer warps fit on each SM. That is the trade module 3 described (following Volkov): fewer resident warps, each with far more independent work in flight, can hide latency just as well.

**Bigger block tiles.** With 256 threads each owning 64 outputs, a block covers a $128 \times 128$ tile of $C$. By module 10's derivation, a tile of edge $T$ has global-load intensity $T/4$: 32 FLOP per byte at $T = 128$, now to the right of the ridge at 20. Module 10's tile of 16 managed 4. Crossing the ridge at the load level needs $T \ge 80$, which the one-output-per-thread scheme could never reach, since a block is capped at 1,024 threads.

**Wide loads.** A `float4` load moves 16 bytes per thread in one instruction instead of four, cutting the instruction count of the copy into shared memory and making each warp's request a full 512 bytes.

**Double buffering (software pipelining).** With two sets of shared-memory tiles, the block loads step $t+1$'s tiles while computing on step $t$'s. The long global-memory latency then overlaps with arithmetic instead of sitting between barriers, and one of the two barriers per step goes away.

**Conflict-free layouts.** The $A$ tile is often stored transposed in shared memory, so that the 8 values a thread needs at each $k$ are contiguous and can be read with wide loads without bank conflicts (module 6).

**Tensor cores** change the flat roof itself. They are separate units that multiply small matrix tiles in a single instruction. Turing's tensor cores (the reference card's generation) work on FP16 inputs with FP16 or FP32 accumulation, plus INT8 and INT4. cuBLAS in FP16 on the reference card reached 32 TFLOP/s at $n = 4096$, five times its FP32 result. Later architectures added formats: TF32 and BF16 arrived with Ampere, so an FP32 matmul in PyTorch can use tensor cores on an Ampere or newer card, but not on this one. Every large training run today routes its matmuls through tensor cores. The ideal intensity of the matmul does not change, but the ridge point moves right: taking the measured 32 TFLOP/s as the flat roof, it sits at about $32{,}000 / 448 \approx 70$ FLOP per byte (and the FP16 inputs are half the bytes). Each level of tiling has to deliver even more reuse to keep tensor cores fed.

None of this is needed to understand GPUs, and this course stops here. If you want to see every step made concrete, Simon Boehm's *How to Optimize a CUDA Matmul Kernel for cuBLAS-like Performance: a Worklog* (2022) takes a naive SGEMM through each of these techniques in turn, measuring as it goes, and NVIDIA's open-source CUTLASS library implements the full hierarchy as reusable templates.

## Profilers: which one answers which question

The roofline tells you what performance to expect; a profiler tells you what actually happened. NVIDIA ships two, and they answer different questions.

**Nsight Systems** (command line `nsys profile python script.py`) records a **timeline** of the whole program: CPU threads, CUDA API calls, every kernel launch, every memory copy, every stream. It answers "what ran when?". Use it first, before looking at any single kernel, because the most common performance problems are not inside kernels at all: the GPU idle between launches while Python prepares the next one, a hidden synchronization (a `.item()` or a `.cpu()`) stalling the pipeline, host-to-device copies that could have overlapped with compute. Module 12 covers those.

**Nsight Compute** (command line `ncu`) puts **one kernel** under the microscope. It replays the kernel many times, reading the GPU's hardware performance counters on each pass, and reports achieved DRAM and cache throughput, the actual bytes moved at each level, achieved occupancy, and why warps were stalled. Start with its "Speed Of Light" section, which reports how close the kernel came to the peak compute throughput and to the peak memory throughput as percentages: this is the roofline diagnosis in numbers. If memory throughput is near its peak, you are in region 1; if both are low, you are in region 4, and the occupancy and stall-reason sections say why. Its memory workload analysis shows the actual bytes at each level of the hierarchy, which turns this page's ideal intensity into a measured one.

Two practical notes. Replay makes Nsight Compute slow, so limit it to the kernel you care about (its `--kernel-name` and `--launch-count` options). And on Windows and Linux, reading hardware counters may require administrator rights or a driver setting that allows it; if `ncu` reports a permissions error, that is the cause.

The order is always the same: Nsight Systems to find *which* kernel or gap matters, the roofline to decide what that kernel *should* achieve, Nsight Compute to find out *why* it does not.
