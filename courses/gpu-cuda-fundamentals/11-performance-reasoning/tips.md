# A Self-Test Before You Move On

Work each one out on paper with the reference card's numbers (9.1 TFLOP/s, 448 GB/s, ridge about 20 FLOP per byte), then open the answer.

1\. A kernel adds three float32 vectors, `d[i] = a[i] + b[i] + c[i]`. What is its intensity, what is the best FLOP rate the roofline allows, and how long must it take for $10^8$ elements?

> **Answer:** 2 FLOPs (two adds) per 16 bytes (three reads, one write): $0.125$ FLOP per byte. Roof: $0.125 \times 448 = 56$ GFLOP/s. Time is set by the bytes: $1.6 \times 10^9\ \text{B} / 448 \times 10^9\ \text{B/s} \approx 3.6$ ms at the spec, about 4.3 ms at a practical 370 GB/s.

2\. You fuse it with the next kernel, `e[i] = d[i] * s`, which used to read `d` and write `e`. How much faster can the pair get?

> **Answer:** Separately: 16 bytes for the first kernel plus 8 for the second, 24 per element. Fused: read $a, b, c$, write $e$, 16 bytes, and `d` never exists. $24/16 = 1.5$ times faster, if both kernels were already at the bandwidth roof. The FLOP count did not change; the dot moved right from 0.125 to 0.19.

3\. A matmul kernel for $n = 4096$ runs at 2 TFLOP/s. Is it memory-bound?

> **Answer:** Not at the DRAM level: its ideal intensity is $n/6 \approx 683$ FLOP per byte, far right of the ridge, where the roof is the 9.1 TFLOP/s peak. At 22% of the roof it is in the "far below both" region: look at how it uses shared memory and registers (how many FMAs per shared load), occupancy, and barrier stalls. Its *load-level* intensity, if it is tiled like module 10 with $T = 16$, is only 4, and at 2 TFLOP/s its loads would need 500 GB/s from DRAM. Caches would have to be helping, and a bigger tile would help more.

4\. Why does a point above the slanted roof not break the model?

> **Answer:** Because the point was placed using a byte count that is not the DRAM traffic. The model bounds FLOP/s by *DRAM* bytes. If you count bytes at the load instructions, as for module 10's naive matmul, and some of those loads are served by caches, the true DRAM intensity is higher than the one you plotted, and the real point lies further right, under the roof.

5\. You profile a kernel. Nsight Compute reports memory throughput at 85% of peak and compute throughput at 10%. What do you do next?

> **Answer:** It is memory-bound and already moving bytes efficiently (region 1). Stop tuning its access pattern. The only gains left come from moving fewer bytes: fuse it with a neighbour, reuse data through shared memory, or use a smaller data type.

6\. Tensor cores raise the flat roof roughly fivefold for FP16 matmuls on this card. What happens to the ridge point, and why does that matter for a kernel that was comfortably compute-bound in FP32?

> **Answer:** The ridge moves right in proportion, from about 20 to about 70 FLOP per byte using the measured FP16 rate. A kernel that sat at 30 FLOP per byte of *load-level* intensity was compute-bound in FP32 and becomes memory-bound with tensor cores. Faster arithmetic makes every level of reuse more important, which is why fast tensor-core kernels use large tiles and pipelined loads.

# Habits

- **Compute the intensity before you optimize.** FLOPs and ideal bytes, divided, compared with 20. It takes a minute and it tells you which half of your ideas are pointless.
- **Measure against a copy, not against the spec.** The practical slanted roof on your card is whatever a plain device copy achieves; a kernel at 90% of that is done.
- **Know which bytes you are counting.** Ideal bytes place the kernel where the algorithm allows; actual bytes, from a profiler, show where it really is. The gap between them is the waste.
- **Timeline first, microscope second.** Nsight Systems tells you which kernel or which gap matters; there is no point perfecting a kernel that takes 2% of the run.
- **When a dot is far below both roofs, the answer is not in the roofline.** Go to occupancy, stall reasons, and launch overhead.

# Further Reading

- Samuel Williams, Andrew Waterman and David Patterson, *Roofline: An Insightful Visual Performance Model for Multicore Architectures*, Communications of the ACM 52(4), 2009. The original paper, short and very readable.
- Simon Boehm, *How to Optimize a CUDA Matmul Kernel for cuBLAS-like Performance: a Worklog* (2022). A naive SGEMM taken step by step through coalescing, shared-memory tiling, register tiling, vectorized loads and warp tiling, measured at every step. The natural next thing to read after modules 10 and 11.
- NVIDIA, CUTLASS (open source, on GitHub): the tiling hierarchy of this module as C++ templates, including tensor-core paths. Its documentation's description of the GEMM hierarchy is a good map even if you never use the library.
- NVIDIA, *Nsight Compute* and *Nsight Systems* documentation: the "Kernel Profiling Guide" explains every metric in the Speed Of Light, memory workload and warp state sections, and how the roofline charts are computed.
- Vasily Volkov, *Better Performance at Lower Occupancy* (GTC 2010): why register-heavy kernels with few warps can beat high-occupancy ones, the principle behind register tiling.
