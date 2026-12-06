# Warps, Divergence and Occupancy

Module 2 ended with two results that the programming model alone cannot explain. SAXPY is the same code whatever block size you launch it with, yet on the reference RTX 2070 SUPER it ran at about 355–375 GB/s with any block size from 64 to 1,024 threads, and dropped to about 310 GB/s with blocks of 32. And the grid-stride version, which processes every element whatever the grid size, reached only about 240–245 GB/s with one block per SM, against 345–355 with 64 blocks per SM.

Both results come from the level of the machine that the CUDA programming model hides: the hardware does not run your threads one at a time, it runs them 32 at a time, and an SM can only hold so many of those groups at once. This module is about that level. By the end you should be able to predict what an `if` costs, compute how many threads an SM can hold for a given kernel, and explain why "as many as possible" is the wrong target.

## Warps: the unit the hardware actually runs

You write a kernel as the code of one thread. The SM does not execute it that way. It groups the threads of each block into **warps** of 32, and each of its warp schedulers (one per processing block, four per SM on this card, as module 1 described) repeatedly picks one warp and issues that warp's next instruction. One instruction is fetched and decoded, and it executes for all 32 threads, each on its own registers and so on its own data. NVIDIA calls this **SIMT**, single instruction, multiple threads. Each thread's position within its warp is its **lane**, numbered 0 to 31.

How a block is cut into warps is fixed and documented: warps take threads in order of their thread index, 32 at a time, starting from thread 0. For the 1D blocks of module 2 that means

$$
\text{warp} = \lfloor \texttt{threadIdx.x} / 32 \rfloor, \qquad \text{lane} = \texttt{threadIdx.x} \bmod 32,
$$

so a block of 256 threads is 8 warps: threads 0–31, 32–63, and so on. For a 2D or 3D block, the threads are first put in a single order with `x` varying fastest, then `y`, then `z`, and that order is cut into 32s. In a $16 \times 16$ block the linear index is `threadIdx.x + 16 * threadIdx.y`.

Before opening it: in a $16 \times 16$ block, which threads make up warp 3?

> **Answer:** Warp 3 holds linear indices $3 \times 32 = 96$ to $127$. With $16$ threads per row, index $96$ is row $96 / 16 = 6$, column $0$, and index $127$ is row $7$, column $15$. So warp 3 is rows 6 and 7 of the block, all 16 columns of each: two rows of the tile, not a column. Module 5 will care a great deal about which way a warp lies across your data.

Two consequences follow immediately. First, block sizes should be multiples of 32. A block of 48 threads is still two warps; the second has 16 lanes with no thread in them, and those lanes are idle for the life of the block. Second, anything the hardware does "per instruction" it does per warp, so the warp, not the thread, is the unit of both execution and efficiency.

> **Key idea:** Since the Volta generation (compute capability 7.0 and later, which includes this Turing card), each thread has its own program counter, so threads of one warp are allowed to be at different places in the program. A lane can, for example, spin waiting on a lock held by another lane of its own warp, a pattern that could hang older GPUs. That changes what is *legal*, not what is *fast*: the hardware still executes a warp's instruction for all of the lanes that are at that instruction together, and lanes at different instructions take turns. Keep thinking in warps.

## Divergence: when the lanes disagree

A warp issues one instruction at a time for all its lanes. So what happens at an `if` whose condition is true for some lanes and false for others?

```cuda
if (threadIdx.x % 2 == 0) path_a();   // even lanes
else                      path_b();   // odd lanes
```

The warp cannot be at both branches at once. It runs one path with the lanes that did not take it switched off (the hardware keeps a per-warp **active mask**, one bit per lane, and inactive lanes neither compute nor write), then runs the other path with the mask inverted, and the lanes rejoin afterwards. This is **divergence**.

![Two timelines. Top: four lanes of one warp under a branch on lane parity. Lanes 0 and 2 run path A while lanes 1 and 3 are masked off, then lanes 1 and 3 run path B while lanes 0 and 2 are masked off; a brace marks the warp's total time as time of A plus time of B. Bottom: a branch on warp parity. Warp 0 runs path A with all lanes and warp 1 runs path B with all lanes; a brace marks each warp's time as time of A or time of B, never both.](/courses/gpu-cuda-fundamentals/03-divergence.svg)

The cost follows directly. If path A takes $t_A$ of the warp's issue time and path B takes $t_B$, a warp whose lanes all agree pays one of them, and a warp whose lanes disagree pays

$$
t_{\text{divergent}} \approx t_A + t_B
$$

rather than $\max(t_A, t_B)$, which is what 32 independent threads would pay. Each lane does useful work only while its own path runs, so with two equal paths every lane is idle half the time.

The crucial word is *within*. Divergence is a property of one warp. Different warps are scheduled independently, so if every lane of a warp takes the same side, nothing is serialized, however differently the next warp chooses. A condition on `threadIdx.x / 32` (the warp index) is free; a condition on `threadIdx.x % 2` costs double.

Before reading on: predict the ratio between those two kernels when each path is a long chain of arithmetic.

> **Answer:** The measurement, with `tools/course-figures/gpu_data/measure_03.py` on the reference card: every thread runs 2,048 dependent fused multiply-adds, on path A or path B, in 655,360 threads. All lanes on path A: 0.277 ms. All on path B: 0.277 ms. Branch on warp parity: 0.278 ms, the same as no branch at all. Branch on lane parity: 0.552 ms, a ratio of **1.99**, and equal to $t_A + t_B$ to within half a percent. Across runs at different clock speeds the ratio stayed at 1.99.

Divergence costs in proportion to how much work is inside the divergent region. The bounds check `if (i < n)` from module 2 diverges in at most one warp of the whole grid (the one straddling $n$), and its body is one line, so it costs nothing measurable. Loops diverge too: a warp keeps executing a loop until its *last* lane is finished.

Try it: each thread runs `for (int j = 0; j < threadIdx.x % 32; ++j) work();`. How many iterations does each warp execute, and what fraction of lane-iterations do useful work?

> **Answer:** Lane $\ell$ needs $\ell$ iterations, so the warp runs until lane 31 finishes: 31 iterations. Over those 31 iterations there are $32 \times 31 = 992$ lane-iteration slots, and the useful ones number $0 + 1 + \dots + 31 = 496$. Exactly half the slots do useful work, so the loop costs twice what the average thread needs.

And one more: in a block of 256 threads, which warps diverge at `if (threadIdx.x < 48)`?

> **Answer:** Only warp 1. Warp 0 (threads 0–31) is entirely below 48 and warps 2–7 (threads 64–255) are entirely above it. Warp 1 holds threads 32–63, of which 32–47 take the branch and 48–63 do not. When you choose where a condition flips, flipping it on a multiple of 32 makes it free.

## Hiding latency with warps

Module 1 established that a load from DRAM takes about 300 ns, roughly 480 cycles, and that the GPU's answer is not to wait faster but to have other work ready. Warps are that other work. When a warp's next instruction needs a value that has not arrived yet, the warp is **stalled**, and its scheduler simply issues from some other warp that is ready. The switch costs nothing, because there is nothing to save: every resident warp's registers stay in the SM's register file for the warp's whole life. (On a CPU, switching threads means saving one thread's registers to memory and loading another's.) A warp that has been placed on an SM, with its registers allocated, is called **resident**.

How many resident warps does a scheduler need to issue on every cycle? Model each warp as alternating between issuing $m$ instructions (one per cycle, the last of them a load) and then waiting $L$ cycles for that load before it can go on.

![A timeline for one warp scheduler with four resident warps. Each warp issues for 6 cycles, ending with a load, then waits 18 cycles for its data before issuing again. The warps are staggered, so while one issues the other three wait. A bottom row shows the scheduler issuing on every cycle, cycling through warps 0, 1, 2, 3 and back.](/courses/gpu-cuda-fundamentals/03-latency-hiding.svg)

Before opening it: how many warps $W$ keep the scheduler issuing on every cycle?

> **Derivation (warps to hide latency):** One warp's round takes $m + L$ cycles and supplies $m$ cycles of instructions. For the scheduler never to be idle, the $W$ warps together must supply at least one instruction per cycle: $W m \ge m + L$, so
>
> $$W \ge 1 + \frac{L}{m}.$$
>
> This is Little's law again: the scheduler's throughput (one instruction per cycle) times the time each warp is away ($m + L$ cycles per round) gives the work that must be in progress, $m + L$ instruction slots, and each warp covers $m$ of them.

Two cases show the range. For arithmetic, the CUDA C++ Programming Guide gives a typical latency of 4 cycles on compute capability 7.x: an instruction that needs the result of the previous one waits 3 more cycles. With $m = 1$ and $L = 3$, $W = 4$ warps per scheduler, which is **16 warps per SM** just to keep dependent arithmetic flowing. That is the Guide's own figure.

For memory, $L \approx 480$. Suppose each warp does 15 arithmetic instructions for every load, so $m = 16$: then $W \ge 1 + 480/16 = 31$ warps per scheduler, which is 124 per SM. The SM holds at most 32 warps, eight per scheduler. With eight, the scheduler is busy $8 \times 16 / (16 + 480) \approx 26\%$ of the time. There is no configuration that hides that latency with warps alone; the kernel is memory-bound, and the question becomes whether enough *bytes* are in flight to keep DRAM busy, not whether the scheduler is busy.

Try it: how many instructions per load would let a scheduler with 5 warps stay busy?

> **Answer:** Solve $5 \ge 1 + 480/m$: $m \ge 120$. A warp that issues about 120 instructions per DRAM load needs only 5 warps per scheduler, 20 per SM. Kernels with that much arithmetic per load are compute-bound (a well-tuned matrix multiply is one, as module 11 shows), and they are exactly the kernels that can afford fewer warps.

The memory-side version of the question uses module 1's Little's law on bytes, divided among the SMs. The card needs about 134 KB in flight to stream at 448 GB/s, which is $134{,}400 / 40 \approx 3{,}360$ bytes per SM. If each thread has one 4-byte load outstanding, that is 840 threads, about **26 warps per SM**. SAXPY, with two independent loads per thread (`x[i]` and `y[i]`), needs half as many.

## Occupancy and the four limits

The number of warps resident on an SM, as a fraction of the most it could hold, is the kernel's **occupancy**:

$$
\text{occupancy} = \frac{\text{resident warps per SM}}{\text{maximum resident warps per SM}} = \frac{\text{resident warps}}{32} \quad \text{on the reference card.}
$$

Blocks are placed on an SM whole: all of a block's warps become resident together, and the block's resources are held until its last warp finishes. How many blocks fit is set by whichever of four per-SM resources runs out first. For compute capability 7.5 (the CUDA C++ Programming Guide's compute-capability table, confirmed on the card by its device query):

| Resource per SM | Limit | Blocks it allows, for a block of $T$ threads |
|---|---|---|
| threads | 1,024 (32 warps) | $\lfloor 1024 / T \rfloor$ |
| blocks | 16 | 16 |
| registers | 65,536 | $\lfloor 65{,}536 / (\text{registers per thread} \times T) \rfloor$, before rounding (see the Theory tab) |
| shared memory | 64 KB | $\lfloor 65{,}536 / \text{shared bytes per block} \rfloor$ |

The resident blocks are the minimum of the four; resident warps are that times the warps per block. Three worked examples, each with the question first.

**(a) The 32-thread blocks of module 2.** A SAXPY with 32-thread blocks uses few registers and no shared memory. What is its occupancy?

> **Answer:** Threads allow $1024 / 32 = 32$ blocks, but the block limit allows only 16, and registers and shared memory are nowhere near binding. So 16 blocks of 1 warp: 16 warps, **50% occupancy**. With 64-thread blocks, the same 16 blocks hold 32 warps and occupancy is 100%. This is the limit module 2 pointed to. The driver's own occupancy calculator, asked on the reference card, agrees: 16 blocks of 32 threads, and 16 blocks of 64.

That is a real limit, but it turns out to be only part of module 2's result. The previous section derived that SAXPY needs about 13 warps per SM to keep DRAM busy, and 16 is more than that. So this module's measurement script repeated the experiment with 64-thread blocks, forced down to the *same* 16 warps per SM by reserving shared memory they never use (8 KB per block, so only 8 blocks fit). Across six runs on the reference card, those launches ran within about 5% of unrestricted launches in the same run (in the cleanest run, 383–390 GB/s against 396), while 32-thread blocks, at the same occupancy, were 15–25% slower (331 GB/s in that run). The card's absolute bandwidth drifted between runs, so compare within a run. Fifty percent occupancy costs SAXPY almost nothing. What costs it is that each 32-thread block does very little work, one warp touching 32 elements, and the SM must retire it and start a replacement before that slot has loads in flight again; the most likely culprit is that fixed per-block cost, paid two million times. The measured part is the useful lesson: occupancy is a ceiling on warps in flight, not a prediction of speed.

**(b) A register-heavy kernel.** A kernel is compiled to use 96 registers per thread and launched with 256-thread blocks. What is its occupancy, and how many registers per thread could it use and still reach 100%?

> **Answer:** One block needs $96 \times 256 = 24{,}576$ registers, and $65{,}536 / 24{,}576 = 2.67$, so 2 blocks fit: 16 warps, **50% occupancy**, although threads would allow 4 blocks. For 100% occupancy the SM must hold 1,024 threads, so each can have at most $65{,}536 / 1{,}024 = 64$ registers. Measured with the driver's calculator on the reference card: 64 registers per thread gives 4 blocks of 256 (32 warps), 72 gives 3 (24 warps), 96 gives 2.

**(c) A shared-memory-heavy kernel.** Each 256-thread block uses 48 KB of shared memory, a common size for a tile. What is its occupancy?

> **Answer:** $65{,}536 / 49{,}152 = 1.33$, so 1 block per SM: 8 warps, **25% occupancy**, and a second block cannot start on that SM until the first finishes. The calculator agrees: 1 block, 8 warps.

**Where to get the numbers.** The register count is decided by the compiler, not by you, and CuPy reports it. Every kernel object from `get_function` carries the compiled attributes:

```python
k = MOD.get_function("saxpy")
k.num_regs              # registers per thread
k.shared_size_bytes     # static __shared__ bytes per block
k.local_size_bytes      # bytes per thread spilled to local memory (want 0)
k.max_threads_per_block # the largest block this kernel can be launched with
```

and the driver's occupancy calculator is exposed, a little out of the way, as

```python
from cupy_backends.cuda.api import driver
driver.occupancyMaxActiveBlocksPerMultiprocessor(k.kernel.ptr, 256, 0)  # block size, dynamic shared bytes
```

which returns resident blocks per SM. (Both verified with CuPy 14.2. The copy kernels measured below use 8 to 20 registers per thread; kernels in this course rarely come near 64.) If a kernel's register count is what limits it, you can cap it: `__launch_bounds__(256, 4)` in front of the kernel tells the compiler it will be launched with at most 256 threads per block and should leave room for 4 blocks per SM, and the NVRTC option `--maxrregcount=N` (passed as `cp.RawModule(code=SRC, options=("--maxrregcount=64",))`) caps it directly. Both can force the compiler to **spill**: values that no longer fit in registers go to *local memory*, which despite its name is per-thread space in DRAM, cached in L1 and L2. A nonzero `local_size_bytes` is the sign.

## Why maximum occupancy is not the goal

Everything so far points one way: more resident warps, more latency hidden. But warps are only one way to have work in flight. A single thread can also have several independent loads outstanding at once, if nothing in its code makes the second wait for the first:

```cuda
float a = in[i], b = in[i + s], c = in[i + 2 * s], d = in[i + 3 * s];  // four loads issued back to back
out[i] = a; out[i + s] = b; out[i + 2 * s] = c; out[i + 3 * s] = d;
```

This is **instruction-level parallelism** (ILP): independent instructions from the same thread overlapping in the pipeline. Little's law only counts bytes in flight; it does not care whether they come from many warps with one load each or from fewer warps with several each.

The measurement copies 256 MB with three kernels, in which each thread issues 1, 2 or 4 independent loads before its first store, and caps occupancy at 4, 8, 16 and 32 warps per SM by reserving shared memory the kernel never touches.

Before looking: at 8 warps per SM (25% occupancy), how many loads per thread should reach full copy speed, if the latency under load is about 240 ns? (The figure below shows where that latency comes from.)

> **Answer:** Full copy speed in these runs was about 385 GB/s (the top of module 1's 340–390 range; the card's bandwidth drifts between sessions), which is $385 / 40 \approx 9.6$ GB/s per SM. Little's law with 240 ns: $9.6 \times 10^9 \times 240 \times 10^{-9} \approx 2{,}300$ bytes in flight per SM. Eight warps are 256 threads, so each needs $2{,}300 / 256 \approx 9$ bytes outstanding: three 4-byte loads, so four comfortably.

![Two panels from the reference RTX 2070 SUPER. Left: copy bandwidth against resident warps per SM, 4, 8, 16 and 32, for kernels issuing 1, 2 and 4 independent loads per thread. With one load per thread, bandwidth climbs from about 90 GB/s at 4 warps to about 385 at 32. With four loads per thread it is about 285 at 4 warps and already at the plain-copy ceiling of about 385 at 8 warps. Right: the same points plotted against load bytes in flight per SM; the three series fall on a single curve that rises in proportion until about 2 KB per SM and then flattens at the ceiling, matching Little's law with a latency of about 240 ns.](/courses/gpu-cuda-fundamentals/03-occupancy-vs-ilp.svg)

The numbers, best of five repeats, consistent across four runs:

| Resident warps per SM | 1 load per thread | 2 loads | 4 loads |
|---|---|---|---|
| 4 (12.5%) | ~90 GB/s | ~165 | ~280 |
| 8 (25%) | ~170 | ~300 | ~380 |
| 16 (50%) | ~305 | ~380 | ~380 |
| 32 (100%) | ~385 | ~380 | ~375 |

Read down a column and it is the occupancy story: with one load per thread, bandwidth tracks warps. Read along a diagonal and it is Little's law: 8 warps with 2 loads matches 16 warps with 1, and 8 warps with 4 loads matches the full-occupancy copy. The right-hand panel makes it explicit. As a function of bytes in flight per SM, all twelve points lie on one curve, and its rising part fits a latency of about 240 ns (at 4 warps with one load: $40 \times 128 \times 4 = 20{,}480$ bytes in flight chip-wide, divided by 90 GB/s, is 228 ns). That is a little lower than module 1's 300 ns pointer chase, which provoked address-translation misses on purpose.

This also settles module 2's other puzzle. Grid-stride SAXPY with one 256-thread block per SM runs 8 warps per SM, 25% occupancy, and each thread has two 4-byte loads in flight: $256 \times 8 = 2{,}048$ bytes per SM. That is just short of the roughly 2,300 bytes the answer above asked for, on the rising part of the curve, so it cannot reach copy speed. With 64 blocks per SM in the grid, four of them are resident on each SM at a time, 32 warps, four times the bytes in flight, and it can.

> **Key idea:** Occupancy is a means, not the goal. What the memory system needs is bytes in flight; what the arithmetic units need is independent instructions ready to issue. Warps are one source of both, and ILP is another. Vasily Volkov's GTC 2010 talk *Better Performance at Lower Occupancy* made this point with kernels that got more throughput at lower occupancy, because each thread did more independent work in registers. The fastest matrix multiplies are built this way (module 11).

So the practical rules, which the rest of the course follows:

- Pick block sizes that are multiples of 32, and start at 128 or 256. Below 64 threads per block, the 16-block limit caps occupancy; very large blocks make the SM's resources coarse-grained, because a block's registers and shared memory are held until its last warp finishes.
- Check `num_regs` and `local_size_bytes` when a kernel is slower than you expect, and compute its occupancy. Low occupancy is a reason to look, not a verdict.
- Keep branches warp-uniform where you can, and put the cost of divergence in proportion: it matters inside hot loops, not at a bounds check.
- When occupancy is limited by the registers or shared memory a kernel genuinely needs, give each thread more independent work instead of fighting for more warps.

The next module is a short quiz on the execution model. Then Part II turns to memory, where the question becomes not how many bytes are in flight, but how many of the bytes moved were actually wanted.
