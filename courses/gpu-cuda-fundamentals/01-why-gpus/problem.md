# Why a GPU Is Built the Way It Is

You have used GPUs for years without needing to think about them. You move a tensor with `.cuda()`, a matmul runs fifty times faster, and the details stay hidden. Then one day a kernel is slow and nothing about it makes sense: the profiler says the GPU is "busy" but doing almost no arithmetic, or a tiny change to an indexing expression makes a kernel four times slower. Those moments need a mental model of the machine, and that is what this course rebuilds, from the hardware up, with every principle measured on your own card.

This first module is the model in outline. By the end you should be able to say, with numbers, why a GPU needs tens of thousands of threads to go fast, what the pieces of the chip are called and how big each one is, and why most kernels are limited by memory rather than by arithmetic.

## Two ways to spend a transistor budget

A processor's job is to finish work. There are two very different things "fast" can mean:

- **Latency**: how long one piece of work takes from start to finish. A web server answering one request, a compiler parsing one file.
- **Throughput**: how much work finishes per second when there is a lot of it. Adding two vectors of a hundred million floats, where no single addition matters but the total does.

A CPU is a **latency machine**. Each core spends most of its transistors on machinery whose only purpose is to make *one* thread's next instruction arrive sooner: large caches so data is usually close, branch predictors that guess which way an `if` will go before it is evaluated, and out-of-order execution windows that keep a few hundred instructions in flight so that a stalled one can be stepped around. A desktop CPU has somewhere around eight to sixteen such cores.

A GPU is a **throughput machine**. It spends its transistors on arithmetic lanes instead, thousands of them, each simple, with small caches per lane and no attempt to make any single thread fast. Your reference card for this course, an RTX 2070 SUPER, has 2,560 single-precision arithmetic lanes (NVIDIA's marketing calls each one a "CUDA core"; it is a lane, not a core in the CPU sense).

![Two schematic chips side by side. Left, the CPU: four large cores, each labelled with big caches and branch prediction, above a large shared cache. Right, the GPU: forty small SM tiles in a five-by-eight grid, 2,560 arithmetic lanes in total, above a small 4 MB L2. The caption notes that the CPU spends its area making one thread fast, while the GPU spends it on lanes and hides latency by keeping tens of thousands of threads resident.](/courses/gpu-cuda-fundamentals/01-cpu-vs-gpu.svg)

The obvious question is what the GPU does about latency, since it gave up the machinery that fights it. Memory is still hundreds of nanoseconds away. The answer is the single most important idea in GPU programming.

## The latency problem, quantified

On the reference card, a load from DRAM that misses every cache takes about **300 ns** (270–300 ns across runs), roughly 480 clock cycles. (That was measured on the card itself with a "pointer chase", in which each load's address comes from the previous load, so they cannot overlap. The Theory tab shows the method.) In 300 ns, one arithmetic lane could have done about 500 additions. If each thread issued a load and then waited for it, the lanes would sit idle almost the whole time.

The GPU's answer is not to wait *faster* but to wait *in parallel*: keep so many independent loads in flight that the memory system is always busy. How many is enough? This is a question about queues, and it has a clean answer.

**Little's law** says that in any steady-state system, the average number of items inside it equals their arrival rate times the time each one spends inside:

$$
\text{items in flight} = \text{throughput} \times \text{latency}.
$$

It holds for customers in a shop, cars on a bridge, and bytes in a memory system. Apply it to your GPU. The card's DRAM can deliver 448 GB/s, and each request takes 300 ns to come back. So to keep the memory system saturated, the GPU must at every instant have 448 GB/s × 300 ns worth of bytes requested but not yet delivered.

Before opening it: estimate the bytes in flight, then how many threads that is if each thread has one 4-byte `float` load outstanding.

> **Derivation (bytes in flight):** Multiply throughput by latency, being careful with units:
>
> $$448 \times 10^{9}\ \tfrac{\text{bytes}}{\text{s}} \;\times\; 300 \times 10^{-9}\ \text{s} \;=\; 134{,}400\ \text{bytes} \approx 134\ \text{KB}.$$
>
> If each thread has one 4-byte load outstanding, that is $134{,}400 / 4 \approx 33{,}600$ threads, all waiting on memory at the same moment, just to keep the memory bus busy.

Now look at what the hardware actually provides. The card has 40 **streaming multiprocessors** (SMs, the GPU's equivalent of cores, defined properly below), and each SM can keep up to 1,024 threads resident at once. That is $40 \times 1{,}024 = 40{,}960$ threads, the same order as the 33,600 that Little's law demanded. That is not a coincidence. The chip is sized so that, if you give it enough threads, it can have enough memory traffic in flight to cover its own latency.

> **Key idea:** A GPU hides latency with parallelism, not with caches. While one group of threads waits on memory, the hardware switches to another group that is ready, at no cost. That only works if you *launch enough threads*. A kernel that uses a few hundred threads leaves the card mostly idle, however clever each thread is.

This is why GPU code looks the way it does: one thread per output element, millions of threads per launch. It is not wasteful; it is the only way to fill the queue.

## The machine, level by level

GPU work and GPU hardware are both organized as a hierarchy, and the two hierarchies line up. Here is the hardware side, with the reference card's numbers.

![Two stacked hierarchies. The compute side, left: the GPU contains 40 SMs; each SM contains 4 processing blocks, each with its own warp scheduler and 16 FP32 lanes; each scheduler issues instructions for warps of 32 threads. The memory side, right, from fastest and smallest to slowest and largest: registers, 256 KB per SM, private to each thread; shared memory and L1, 96 KB per SM, shared by the threads of a block, about 25 ns; L2, 4 MB for the whole chip, about 150 ns; DRAM, 8 GB at 448 GB per second, about 300 ns. A dashed PCIe link at the bottom connects DRAM to the host CPU's memory at about 12 GB per second.](/courses/gpu-cuda-fundamentals/01-hierarchy.svg)

**Compute.**

- A **thread** is one sequential stream of instructions with its own registers, the thing your kernel code describes.
- Threads are executed in groups of 32 called **warps**. A warp's 32 threads are issued together: the hardware fetches one instruction and runs it for all 32 at once, each on its own data. Module 3 is devoted to what that means, including what happens when the 32 disagree about an `if`.
- A **streaming multiprocessor (SM)** is the unit that runs warps. Each SM on this card has four processing blocks, each with its own **warp scheduler** that picks a ready warp every cycle and issues its next instruction. The SM holds the registers and shared memory of every thread resident on it, which is what makes switching between warps free: nothing needs saving or restoring.
- The **GPU** is 40 SMs plus the memory system they share.

**Memory**, from fastest and smallest to slowest and largest:

| Level | Size on the reference card | Who can see it | Rough latency |
|---|---|---|---|
| Registers | 64K 32-bit registers per SM (256 KB) | one thread | read as part of the instruction |
| Shared memory / L1 | 96 KB per SM, up to 64 KB of it as shared | the threads of one block | ~25 ns |
| L2 cache | 4 MB for the whole chip | every SM | ~140–180 ns |
| Global memory (DRAM) | 8 GB | every SM, and the host via copies | ~270–300 ns |

The latencies in the last column were measured on the card with the same pointer chase. They include the time to translate addresses, so treat them as "what a dependent load costs in practice" rather than as datasheet figures.

Notice the register file: 256 KB *per SM*, over 10 MB across the chip, more than twice the L2. On a GPU the largest fast memory is the register file, because it has to hold the private state of forty thousand resident threads at once.

## Host and device

The GPU is a separate computer with its own memory. CUDA calls the CPU and its RAM the **host** and the GPU and its DRAM the **device**. A kernel can only read device memory, so data must be copied across before the GPU can touch it, and the link between them is narrow. On the reference machine the card sits on a PCIe 3.0 ×16 link, which measured about 12 GB/s for a large copy from host to device. The card's own memory runs at 448 GB/s, nearly forty times faster.

> **Pitfall:** Copying data to the GPU, doing a little work, and copying it back is often *slower* than just doing the work on the CPU. The first rule of GPU performance is to move data to the device once and keep it there across as many operations as possible. Module 12 measures this and shows how to overlap copies with compute when you cannot avoid them.

## Two ceilings

Every kernel is limited by at least one of two rates:

- **Arithmetic throughput.** 2,560 lanes, each able to complete one fused multiply-add (FMA, $a \times b + c$, which counts as 2 floating-point operations) per cycle, at a boost clock of about 1.77 GHz: $2560 \times 2 \times 1.77 \times 10^9 \approx 9.1$ TFLOP/s in FP32.
- **Memory bandwidth.** 448 GB/s from DRAM.

Their ratio says how much arithmetic a kernel must do per byte it moves before the arithmetic, rather than the memory, becomes the limit:

$$
\frac{9.1 \times 10^{12}\ \text{FLOP/s}}{448 \times 10^{9}\ \text{byte/s}} \approx 20\ \text{FLOP per byte}.
$$

That number, the **ridge point**, is brutal. Take adding two float32 vectors, `c[i] = a[i] + b[i]`. Each element reads 8 bytes, writes 4, and does 1 FLOP: $1/12 \approx 0.08$ FLOP per byte, about 240 times below the ridge. The adder lanes are idle more than 99% of the time, and nothing you do to the arithmetic will make that kernel faster. Only moving fewer bytes, or moving them more efficiently, will.

Try one yourself: `y[i] = a * x[i] + y[i]` (called SAXPY, and the first kernel you will write). How many FLOPs per byte?

> **Answer:** One multiply and one add, so 2 FLOPs. It reads `x[i]` and `y[i]` (8 bytes) and writes `y[i]` (4 bytes): 12 bytes. That is $2/12 \approx 0.17$ FLOP per byte, still more than 100 times below the ridge. SAXPY is memory-bound, and its speed is set entirely by how close it gets to 448 GB/s.

Most of the kernels in deep learning that are not matrix multiplies (elementwise ops, normalizations, softmax, most of attention's bookkeeping) sit far to the left of that ridge. That is why Part II of this course is entirely about memory, and why the lesson of the matmul module in Part III is that tiling is a way to *raise* a kernel's FLOPs per byte until it can reach the other ceiling. Module 11 draws both ceilings as a single picture, the **roofline**, and places every kernel you wrote on it.

## How this course works

The course has four parts: **the machine** (this module, your first kernel, warps and occupancy), **memory** (coalescing, shared memory, bank conflicts), **parallel patterns** (reduction, a fused softmax, a tiled matmul, then how to reason about performance), and **beyond one kernel** (transfers, streams, launch overhead, and where PyTorch and Triton fit). Within each part the loop is the same: read, then write the kernel yourself on your GPU. Part I ends with a quiz, Part II with a timed arithmetic drill, and the course with a final test.

The labs are real CUDA C++. You write kernels exactly as you would in a `.cu` file, but they live in a Python string and are compiled at runtime by NVIDIA's runtime compiler (NVRTC) through the **CuPy** library, which also plays the role of the CUDA host API: allocating device memory, copying, launching. That means there is no CUDA toolkit to install, only an NVIDIA driver. The first lab you run downloads about 150 MB of Python packages, and later runs reuse them.

Each lab's output is split in two:

- **stdout** is graded, and contains only lines that are identical on any NVIDIA GPU: `check name: True` for each correctness check, plus exact integers from any analytic function you write.
- **stderr** is the show: your device's name, kernel timings, achieved bandwidth and FLOP rate, compared with the reference RTX 2070 SUPER. Your card will produce different absolute numbers. Compare the *ratios*: coalesced versus strided, naive versus tiled.

Reading, quiz, drill and test modules work on any device, including a tablet. The labs need an NVIDIA GPU; without one you can still read their pages, and every number they quote was measured on the reference card.
