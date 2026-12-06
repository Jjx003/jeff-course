# Deeper: Rooflines Inside the Chip, and What the Model Leaves Out

The main page drew one roofline, for DRAM. But the argument behind it never used anything specific to DRAM: any level of the memory hierarchy with a bandwidth gives a slanted roof of its own. This page applies the model one level further in, uses sectors to turn ideal bytes into actual ones, and lists what the roofline deliberately ignores, so you know when not to trust it.

## A roofline for every level

The bound $\text{FLOP/s} \le \min(P, I \cdot B)$ holds for any memory with bandwidth $B$, provided $I$ counts the bytes that cross *that* memory's boundary. Module 10's tiled kernel is the case in point: its DRAM-level intensity is high, but its inner loop reads shared memory constantly.

Before opening it: shared memory has 32 banks, each delivering 4 bytes per clock, in each of the 40 SMs. What is its total bandwidth at 1.77 GHz, and what ceiling does it put on module 10's inner loop, which does one multiply-add (2 FLOPs) per two 4-byte shared loads?

> **Derivation (the shared-memory roof):** Bandwidth: $32 \times 4\ \text{B} \times 40 \times 1.77 \times 10^9 \approx 9.1$ TB/s. The inner loop's intensity against shared memory is $2\ \text{FLOP} / 8\ \text{B} = 0.25$ FLOP per byte. The shared-level roof is therefore $0.25 \times 9.1 \approx 2.3$ TFLOP/s, a quarter of the FP32 peak. That is the same ceiling module 10's Theory tab reached by counting instructions per clock, as it must be: it is the same limit seen from a different angle.

Now the register-tiled version from the main page: per step of $k$, a thread with an $8 \times 8$ tile makes 16 shared loads (64 bytes) and 64 FMAs (128 FLOPs), an intensity of 2 FLOP per byte against shared memory. Its shared-level roof is $2 \times 9.1 \approx 18$ TFLOP/s, twice the FP32 peak, so shared memory is no longer the limit. That is the precise sense in which register tiling "removes the shared-memory bottleneck": it moves the kernel to the right of the ridge on the shared-memory roofline, just as block tiling moves it right on the DRAM one.

This is called a **hierarchical roofline**: one slanted roof per level of memory, and a kernel is bound by whichever roof is lowest at its intensity *for that level*. Nsight Compute can draw several of them for a kernel. The L2 level works the same way, but its bandwidth is not a published figure for this card, so this course does not quote one.

## From ideal bytes to actual bytes

The main page plotted every kernel at its ideal intensity and measured bandwidth against ideal bytes. Where a kernel scored low, the actual traffic was higher, and for the strided gather of module 5 you can estimate how much higher from sectors alone.

Before opening it: at stride 8, each thread reads one 4-byte float from its own 32-byte sector and writes 4 bytes contiguously with its neighbours. How many bytes actually move per element, and what bandwidth, measured against the ideal 8 bytes, does that predict if the kernel moves its *actual* bytes at copy speed (358 GB/s in the plotted run)?

> **Derivation (strided gather, stride 8):** Each read brings in a whole 32-byte sector that no other thread uses; the write is coalesced, 4 bytes. Actual traffic: $32 + 4 = 36$ bytes per element against an ideal 8. At copy speed that is $358 \times 8 / 36 \approx 80$ GB/s of ideal traffic. The measured figure was 78.

At stride 32 (and at 16, in module 5's sweep) the measured bandwidth drops again, to 43 GB/s in the plotted run, although the sector count per element does not change. That fits a DRAM that fetches 64 bytes at a time on these misses: $358 \times 8 / 68 \approx 42$. Treat that as a fitted explanation that matches the numbers, not a documented specification.

The general lesson is the one the roofline is built on: bandwidth measured against ideal bytes, divided by copy speed, is the fraction of your traffic that was *useful*. A kernel at 22% of copy speed, like the stride-8 gather, is moving about four and a half bytes for every one it needs.

## What the roofline leaves out

The bound is honest, but it is only a bound, and several things keep real kernels below it without showing up in the picture.

- **Latency.** The slanted roof assumes the memory system is kept busy. By Little's law (module 1) that needs about 134 KB in flight on this card; a kernel with too few threads, or threads that each wait for one load before issuing the next, sits below the roof for reasons the roof does not show. The naive matmul at small $n$ in module 10's Lab tab is an example: 16 blocks cannot fill 40 SMs.
- **Overlap.** The derivation took the larger of the compute time and the memory time. A kernel that alternates, loading then computing with nothing in between, pays closer to their sum. Double buffering exists to restore the overlap the model assumes.
- **Instruction mix.** The 9.1 TFLOP/s peak assumes every instruction is an FMA worth 2 FLOPs. A kernel of plain additions peaks at half of that, because an add counts as 1 FLOP but occupies the same issue slot. Transcendental functions such as `exp` run on separate special-function units with a quarter of the FMA throughput per SM on this architecture (the CUDA C++ Programming Guide's throughput table lists the rate per compute capability). Index arithmetic and address calculations are real instructions that count as no FLOPs at all.
- **Clocks.** The peak uses the rated boost clock. Under sustained load the card adjusts its clock to stay within power and thermal limits, and between sessions the whole machine can shift by several percent, as the measurements behind the main page did.
- **Launch overhead.** A kernel that runs for a few microseconds is dominated by the cost of launching it (about 2.7 µs per launch on the reference card), which appears nowhere in FLOPs or bytes. Module 12 is about this.

None of these make the roofline wrong. They are the reasons a kernel can sit in region 4 of the main page, "far below both roofs", and they are what a profiler's stall reasons and occupancy numbers are for.

## Counting honestly

Both axes depend on conventions, and a roofline is only comparable across kernels if the conventions are stated.

- **FLOPs.** A multiply-add is 2. A comparison, an `exp` or a division is usually counted as 1, although they cost different amounts. The softmax figures on the main page count 5 per element; a different convention would slide both softmax dots sideways and vertically by the same factor, leaving their relationship unchanged.
- **Ideal bytes** count each kernel launch's own inputs and outputs once. That is why the unfused softmax has 32 bytes per element: each intermediate array is an output of one kernel and an input of the next. Across a whole model, the ideal bytes of a sequence of kernels are larger than those of the fused computation by exactly the intermediates, which is the quantity fusion eliminates.
- **Matmul** conventionally counts $2MNK$ FLOPs and the three matrices once: reading $A$ and $B$ and writing $C$. Some tools count $C$ twice for $C \leftarrow \alpha AB + \beta C$, which reads it as well. At $n = 2048$ the difference is irrelevant; the point sits far to the right of the ridge either way.

## Where this page's numbers came from

The script `tools/course-figures/gpu_data/measure_11.py` (in the course repository) implements simple versions of every kernel, independently of the labs: SAXPY, the strided gather, a naive and a tiled-and-padded transpose ($4096 \times 4096$), a shuffle-based reduction with one atomic per block, a fused softmax over $8192$ rows of $4096$ and module 9's unfused version (five CuPy operations) on the same matrix, and the naive and tiled matmuls at $n = 2048$. It checks the transpose, reduction and softmax results, warms the GPU up for about half a second (an idle GPU runs at lower clocks for a while, and the first kernel timed would otherwise be shortchanged), and records the median of five timing trials per kernel. The cuBLAS points were measured the same way in a separate environment that had the 530 MB cuBLAS package installed, which the labs deliberately avoid.

Your own labs will produce somewhat different figures, because they implement the kernels differently and because the card itself varies between sessions by 5 to 10%. The positions relative to the roofs are what carry over.

## A little history

The roofline model was introduced by Samuel Williams, Andrew Waterman and David Patterson in *Roofline: An Insightful Visual Performance Model for Multicore Architectures* (Communications of the ACM, 2009). It was aimed at the multicore CPUs of the time, where the same tension between arithmetic and memory bandwidth was becoming the central fact of performance, and its selling point was that a single picture, drawn from two numbers from the spec sheet, could tell a programmer which optimizations were worth attempting. The idea transferred directly to GPUs, where the gap between the two ceilings is even wider, and NVIDIA's Nsight Compute now draws roofline charts for individual kernels.
