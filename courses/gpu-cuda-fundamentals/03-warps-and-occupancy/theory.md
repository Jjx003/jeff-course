# Deeper: Warps, Registers and What the Profiler Calls Occupancy

The main article used a simplified occupancy table and a simplified picture of a warp. Both are right to first order, and both have details that decide real cases: a kernel whose occupancy is one block lower than your arithmetic said, a 1,024-thread launch that refuses to start, a profiler reporting an occupancy you did not predict. This page fills those in, and every rule on it was checked against the driver's own occupancy calculator on the reference card.

## How 2D and 3D blocks become warps

Warps are cut from a single ordering of a block's threads, so for a multi-dimensional block you first need that ordering. The CUDA C++ Programming Guide defines a thread's linear index within a block of dimensions $(D_x, D_y, D_z)$ as

$$
\text{tid} = x + y\,D_x + z\,D_x D_y,
$$

where $(x, y, z)$ is `threadIdx`. This is row-major order with `x` varying fastest, exactly how a C array `t[z][y][x]` is laid out. Warp $w$ is then the threads with $\text{tid}$ from $32w$ to $32w + 31$. Warps never span two blocks, so the grid's shape plays no part.

Before opening it: in a block of dimensions $(8, 8, 4)$, which threads form warp 5?

> **Answer:** Warp 5 holds $\text{tid} = 160$ to $191$. One $z$-slice is $8 \times 8 = 64$ threads, so $160 = 2 \times 64 + 32$: slice $z = 2$, and within it linear positions $32$ to $63$. With 8 threads per row, those are rows $y = 4$ to $7$, all eight columns. Warp 5 is the bottom half of slice 2.

The shape of a warp across your data follows from the block shape. A $32 \times 8$ block puts each warp along one row of 32 elements. An $8 \times 32$ block puts each warp across four rows of 8. For a row-major matrix those two layouts touch memory very differently, which is the subject of module 5.

## Inside a warp: masks, predication and `__syncwarp`

**The active mask.** Every warp carries a 32-bit mask of which lanes are executing the current instruction. At a divergent branch the hardware narrows the mask to the lanes taking one side, runs that side, then switches to the other lanes, and the mask widens again where the paths rejoin. Lanes outside the mask do not write registers or memory. Their issue slots are still spent, which is the whole cost of divergence.

**Predication instead of branching.** For a short `if` body, the compiler often emits no branch at all. Each instruction of the body carries a per-lane *predicate*, a condition bit computed earlier, and lanes whose predicate is false do nothing. A predicated body is issued by every warp, even one whose lanes all agree, but it saves the cost of branching. For a long body the compiler emits a real branch, and a warp whose lanes all agree jumps over the side it does not need. The divergence measurement shows that it was a real branch: the warp-uniform kernel ran in the time of one path (0.278 ms), not two, so each warp skipped the other path entirely. Either way, the lanes of a *divergent* warp pay for both sides.

**Warp-level primitives.** CUDA provides intrinsics that operate on a warp as a unit, each taking a mask of the lanes that participate: `__activemask()` returns the current active mask, `__ballot_sync(mask, p)` returns a 32-bit word with bit $\ell$ set when lane $\ell$'s predicate `p` is true, and `__shfl_down_sync(mask, v, d)` reads `v` from the lane $d$ positions higher, register to register. Module 8 builds a reduction on the last one.

**Why the `_sync`.** Before Volta, the lanes of a warp moved in lockstep, and a generation of CUDA code relied on it: lanes exchanged values through shared memory with no barrier, on the assumption that a warp's write was complete before any of its lanes read. With independent thread scheduling (compute capability 7.0 and later), each lane has its own program counter, and the Programming Guide warns that code which assumes lockstep is incorrect. The `_sync` intrinsics make the participating lanes meet before exchanging, and `__syncwarp(mask)` is a barrier for the lanes of one warp, the per-warp counterpart of `__syncthreads()`.

## The occupancy calculation, with the real granularities

The main article's register row divided 65,536 by the registers per block. The hardware allocates less finely than that, in two ways. Both are part of NVIDIA's occupancy calculator for compute capability 7.5, and both were confirmed on the reference card by asking the driver (`occupancyMaxActiveBlocksPerMultiprocessor`, as shown in the main article) about kernels compiled to exact register counts.

1. **Registers are allocated per warp, in units of 256.** A warp needs $32r$ registers for $r$ per thread, rounded up to a multiple of 256. Equivalently, $r$ is rounded up to a multiple of 8.
2. **The register file is split four ways.** Each of the SM's four processing blocks has its own register file of 16,384 registers (the Turing whitepaper's SM diagram), and each warp's registers come from one of them. So the SM holds $4 \times \lfloor 16{,}384 / \text{registers per warp} \rfloor$ warps as far as registers are concerned, then whole blocks of those.
3. **Shared memory is allocated per block in units of 256 bytes.** Checked at the boundary: 21,760 bytes per block (exactly 85 units) allows 3 blocks per SM, and 21,761 bytes (rounded up to 86 units, 22,016 bytes) allows only 2.

A fully worked example. A kernel uses 73 registers per thread and 12 KB of shared memory per block, launched with 128-thread blocks (4 warps). Work out each limit, then the occupancy.

> **Derivation (occupancy with granularities):** *Threads:* $1024 / 128 = 8$ blocks. *Blocks:* 16. *Registers:* 73 rounds up to 80 per thread, so a warp takes $80 \times 32 = 2{,}560$ registers. One processing block's file holds $\lfloor 16{,}384 / 2{,}560 \rfloor = 6$ such warps, the SM $4 \times 6 = 24$, which is $24 / 4 = 6$ blocks. *Shared memory:* $12{,}288$ bytes is already a multiple of 256, and $\lfloor 65{,}536 / 12{,}288 \rfloor = 5$ blocks. The minimum is **5 blocks**, 20 warps, occupancy $20 / 32 = 62.5\%$, with shared memory binding. The driver says 5.
>
> Without the shared memory, registers bind at 6 blocks (the driver agrees). The coarse calculation, $\lfloor 65{,}536 / (73 \times 128) \rfloor = 7$, would have promised a block that does not fit.

The same rules explain a launch failure that surprises people. At 72 registers per thread a warp needs 2,304 registers, a processing block holds $\lfloor 16{,}384 / 2{,}304 \rfloor = 7$ warps, and the SM 28 warps, which is 896 threads. A block of 1,024 threads can never be resident, and launching one fails with `CUDA_ERROR_LAUNCH_OUT_OF_RESOURCES: too many resources requested for launch` (observed on the reference card). CuPy's `k.max_threads_per_block` reported exactly 896 for that kernel, so check it before choosing a large block. At 64 registers per thread, $64 \times 1{,}024 = 65{,}536$ fills the register file exactly, which is why 64 is the magic number for full occupancy on this card.

One more resource is shared with something else. The SM's 96 KB of on-chip memory is split between L1 cache and shared memory, with at most 64 KB as shared memory on compute capability 7.5, and the driver chooses the split to suit the kernel being launched. The occupancy calculation assumes the kernel gets as much shared memory as it can use, up to that 64 KB.

## Waves: the grid's share of the story

Occupancy says how many blocks an SM holds at once. The grid says how many blocks there are in total, and together they decide how many rounds, or **waves**, the launch takes. With $S$ SMs holding $r$ blocks each, a grid of $B$ blocks runs in $\lceil B / (S r) \rceil$ waves.

Before opening it: 256-thread blocks at 4 per SM on 40 SMs, and a grid of 170 blocks. How many waves, and what fraction of the machine's block slots does the launch use?

> **Answer:** One wave is $40 \times 4 = 160$ blocks, so 170 blocks take $\lceil 170 / 160 \rceil = 2$ waves. The second wave has only 10 blocks, so over the two waves the launch fills $170 / (2 \times 160) \approx 53\%$ of the slots, and if every block takes the same time, the kernel takes about as long as a 320-block grid would. With thousands of blocks, the partial last wave (the **tail**) is a few percent and stops mattering, which is one reason one-thread-per-element launches with large grids behave so predictably.

## Theoretical and achieved occupancy

Everything computed so far is **theoretical occupancy**: the most warps the limits allow. NVIDIA's kernel profiler, Nsight Compute, reports it in its Occupancy section alongside the limit from each resource (registers, shared memory, warps, blocks), which tells you at a glance which one binds. Its **achieved occupancy** is different: the average number of warps actually resident per SM over the cycles the SM was active, measured by hardware counters during the run.

Achieved falls below theoretical whenever warps are missing for part of the run: during a partial last wave, when some blocks finish long before others, and when blocks are so short that a noticeable fraction of each slot's life is spent retiring one block and starting the next. The 32-thread SAXPY of the main article is plausibly that last case: its theoretical occupancy is the same 50% as a 64-thread version held to 16 warps, and it ran 15–25% slower. When the two numbers differ a lot, the gap is the thing to fix, not the theoretical limit. Module 11 shows where Nsight Compute fits in a profiling workflow.

## How the measurements were made

All measured numbers in this module come from `tools/course-figures/gpu_data/measure_03.py`, which runs on the lab plumbing.

- **Divergence.** Path A iterates `x = fmaf(x, 0.999f, 0.001f)` and path B `x = fmaf(x, x, -0.25f)`, each 2,048 times, with the trip count passed at run time. The two paths are deliberately different computations, so the compiler cannot merge them into one loop with lane-dependent constants, which would have made the "divergent" kernel cost one path. 2,560 blocks of 256 threads keep every SM at full occupancy.
- **Occupancy.** A kernel with 96 live accumulators was compiled with `--maxrregcount` set to each register count in turn, and the driver's calculator was asked how many blocks fit. Capping registers below what a kernel wants makes the compiler spill (`local_size_bytes` rose from 0 to several hundred bytes), which is fine for asking the calculator and bad for a real kernel.
- **32-thread blocks.** Run with the argument `block32`, the script times module 2's SAXPY with 32-thread blocks, with 64-thread blocks held to the same 16 warps per SM by 8 KB of unused shared memory each, and with unrestricted 64- and 256-thread blocks, three times each.
- **ILP against occupancy.** Resident warps were capped with *dynamic* shared memory that the kernel declares but never touches: a launch reserves it regardless, so 48, 32 and 16 KB per 128-thread block allow 1, 2 and 4 blocks per SM, and the script asserts the driver agrees before timing. The 1,024-thread limit gives 8 blocks with none reserved. Each kernel copies 256 MB, and each point is the best of five timings, because anything else using the GPU can only make a run slower.
