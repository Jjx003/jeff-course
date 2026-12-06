# Figure attribution

Every image in this directory is an **original figure** generated for this
course by `tools/course-figures/gpu_fundamentals_figures.py` and the per-module
`gpu_figures_<NN>.py` files beside it. None is a reproduction, trace, or redraw
of a figure from any paper, book, or vendor document.

Figures that plot GPU measurements read JSON written by the measurement scripts
in `tools/course-figures/gpu_data/`, run on the course's reference machine (an
NVIDIA GeForce RTX 2070 SUPER). Hardware facts in the diagrams come from NVIDIA's
public documentation (CUDA C++ Programming Guide, Turing whitepaper) or from
those measurements.

| File | Module | What it shows | Source |
|---|---|---|---|
| `01-cpu-vs-gpu.svg` | 1 | Schematic: a few big CPU cores against 40 GPU SMs | original diagram |
| `01-hierarchy.svg` | 1 | Compute hierarchy (GPU, SM, processing block, warp, thread) beside the memory hierarchy with measured latencies | original diagram; measured latencies |
| `02-indexing.svg` | 2 | The global-index formula over a 4-block grid, and the bounds check on a 29-element array | original diagram |
| `03-divergence.svg` | 3 | A lane-parity branch runs both paths with lanes masked; a warp-parity branch does not | original diagram |
| `03-latency-hiding.svg` | 3 | Four warps on one scheduler: issue and stall timeline, with the scheduler busy every cycle | original diagram |
| `03-occupancy-vs-ilp.svg` | 3 | Measured copy bandwidth against resident warps for 1, 2 and 4 loads per thread, and against bytes in flight with a Little's-law fit | original; measured |
| `05-warp-sectors.svg` | 5 | One warp's 32 float loads at stride 1, 2 and 8 drawn over the 32-byte sectors they touch | original diagram |
| `05-stride-sweep.svg` | 5 | Measured strided-gather bandwidth against stride, with the sector model and a fitted 64-byte model | original; measured |
| `06-tiled-transpose.svg` | 6 | Tiled transpose: coalesced row read into shared memory, barrier, column read and coalesced row write | original diagram |
| `06-banks.svg` | 6 | Bank map of `tile[32][32]` against `tile[32][33]`, with the column read outlined | original diagram |
| `06-transpose-bandwidth.svg` | 6 | Measured naive, tiled and padded transpose bandwidth against a copy, and bank-probe time against predicted conflict ways | original; measured |
| `08-reduction-tree.svg` | 8 | Sequential-addressing reduction tree over 8 slots, three rounds | original diagram |
| `08-reduction-variants.svg` | 8 | Measured bandwidth of ten reduction variants | original; measured |
| `09-softmax-traffic.svg` | 9 | Five unfused kernels (32 bytes per element) against one fused kernel (8 bytes per element) | original diagram |
| `09-softmax-measured.svg` | 9 | Measured bandwidth against row length: unfused, fused, online, warp-per-row, and a copy | original; measured |
| `10-tiling.svg` | 10 | A row-panel of A and a column-panel of B producing one tile of C through shared memory, with zero-filled edges | original diagram |
| `10-gflops.svg` | 10 | Measured throughput of the naive and tiled matmul kernels against reference cuBLAS and the FP32 peak | original; measured |
| `11-roofline.svg` | 11 | Measured log-log roofline of the reference card with every FLOP-doing course kernel and a cuBLAS reference | original; measured |
| `11-bandwidth.svg` | 11 | Achieved bandwidth of every memory-bound course kernel against the 448 GB/s spec | original; measured |
| `11-register-tiling.svg` | 11 | Grid, block tile, warp tile and register thread tile of a fast SGEMM | original diagram |
| `12-transfer-sweep.svg` | 12 | Measured copy bandwidth against transfer size, pageable and pinned, both directions, with a fitted latency-plus-bandwidth model | original; measured |
| `12-stream-pipeline.svg` | 12 | Serial against three-stream copy/compute pipeline, drawn from measured stage times | original; measured |
| `12-launch-costs.svg` | 12 | Measured launch, synchronize and read-back costs, and ten launches against a CUDA graph and a fused kernel | original; measured |
